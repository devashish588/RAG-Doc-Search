import json
import logging
import re
import socket
import threading
import time
from functools import lru_cache
from urllib import error, request

from backend.circuit_breaker import get_circuit_breaker
from backend.schemas import SearchResult
from backend.settings import GROQ_TPM_LIMIT, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_PROVIDER

log = logging.getLogger(__name__)
_diag = logging.getLogger("rag.llm.diag")

# Cloudflare blocks requests with no User-Agent or default Python-urllib signature.
# ponytail: minimal User-Agent to pass Cloudflare bot detection.
_USER_AGENT = "RAGDocSearch/1.0"


class _TokenBucket:
    """Paces calls against a tokens-per-minute budget proactively, so the app
    stays under a provider's rate limit instead of discovering it via 429s."""

    def __init__(self, capacity_per_minute: float):
        self._rate = capacity_per_minute / 60.0
        self._tokens = capacity_per_minute
        self._capacity = capacity_per_minute
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, estimated_tokens: float) -> float:
        """Blocks until estimated_tokens of budget is available. Returns the
        seconds actually waited (0 if the budget already covered it)."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self._capacity, self._tokens + (now - self._last) * self._rate)
                self._last = now
                if self._tokens >= estimated_tokens:
                    self._tokens -= estimated_tokens
                    return waited
                sleep_for = (estimated_tokens - self._tokens) / self._rate
            time.sleep(sleep_for)
            waited += sleep_for


@lru_cache(maxsize=1)
def _rate_limiter() -> _TokenBucket:
    return _TokenBucket(GROQ_TPM_LIMIT)


def _estimate_request_tokens(payload: dict) -> int:
    """Rough prompt-token estimate (4 chars/token) plus a representative
    completion size. Observed completions with reasoning_effort="low" run
    well under max_tokens (tens to low hundreds), so using the configured
    max_tokens here would pace far more conservatively than actually needed."""
    prompt_chars = sum(len(m.get("content", "")) for m in payload.get("messages", []))
    return max(1, prompt_chars // 4) + 150


def llm_available() -> bool:
    return bool(LLM_API_KEY)


def _classify_http_error(code: int) -> str:
    if code == 400:
        return "invalid_request"
    if code == 401:
        return "invalid_api_key"
    if code == 402:
        return "payment_required"
    if code == 403:
        return "network_restriction_or_banned"
    if code == 404:
        return "model_not_found"
    if code == 429:
        return "rate_limited"
    if 500 <= code < 600:
        return "provider_error"
    return "http_error"


def _classify_url_error(exc) -> str:
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout"
    return "connection_error"


def _parse_retry_after(exc: error.HTTPError, body_snippet: str) -> float:
    """Seconds to wait before retrying a 429, capped to stay responsive."""
    header_value = exc.headers.get("Retry-After") if exc.headers else None
    if header_value:
        try:
            return min(float(header_value), 20.0)
        except ValueError:
            pass
    match = re.search(r"try again in ([\d.]+)s", body_snippet)
    if match:
        try:
            return min(float(match.group(1)), 20.0)
        except ValueError:
            pass
    return 3.0


def _retry_once(payload: dict, url: str) -> str | None:
    """Single retry after a rate-limit wait. Does not touch the breaker:
    a repeated 429 here is still a transient condition, not an outage."""
    retry_req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    try:
        with request.urlopen(retry_req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        get_circuit_breaker().record_success()
        return content
    except Exception as exc:
        _diag.warning("llm_rate_limited_retry_failed: provider=%s exception=%s", LLM_PROVIDER, type(exc).__name__)
        return None


def _messages(query: str, results: list[SearchResult]) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{i + 1}] {r.source}" + (f" (page {r.page})" if r.page else "") + f":\n{r.text}"
        for i, r in enumerate(results)
    )
    system = (
        "You are a factual QA assistant. Answer the user's question clearly and concisely "
        "using ONLY the provided Context.\n\n"
        "FORMATTING RULES:\n"
        "1. Do NOT use bullet points starting with asterisks (*) or hyphens (-).\n"
        "2. Use bold titles for headings and major key points (e.g., **1. Section Title:**).\n"
        "3. Keep descriptions in numbered lists or clear paragraphs under bold headers.\n"
        "4. Always cite sources as [1], [2], etc."
    )
    user = f"Context:\n{context}\n\nQuestion:\n{query}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def generate_answer(query: str, results: list[SearchResult], *, system_prompt: str | None = None) -> str | None:
    if not llm_available():
        _diag.warning(
            "llm_skip: provider=%s reason=no_api_key",
            LLM_PROVIDER,
        )
        return None

    breaker = get_circuit_breaker()
    if not breaker.allow_request():
        _diag.warning(
            "llm_skip: provider=%s circuit_breaker=open",
            LLM_PROVIDER,
        )
        log.warning("Circuit breaker OPEN — skipping LLM call, using fallback")
        return None

    context_chars = sum(len(r.text) for r in results)
    _diag.info(
        "llm_request_start: provider=%s base_url=%s model=%s query_len=%d context_chunks=%d context_chars=%d",
        LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, len(query), len(results), context_chars,
    )

    # Log a warning if the model looks like an OpenRouter-style name —
    # could be a copy-paste mistake, but Groq also uses 'provider/model'
    # format (e.g. openai/gpt-oss-20b), so only warn, don't replace.
    if LLM_PROVIDER == "groq" and "/" in LLM_MODEL:
        _diag.info(
            "llm_model_info: provider=groq model=%s contains '/'; "
            "this is valid for Groq models like openai/gpt-oss-20b.",
            LLM_MODEL,
        )

    payload = {
        "model": LLM_MODEL,
        "messages": ([{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]
                     if system_prompt is not None else _messages(query, results)),
        "max_tokens": 768,
        "temperature": 0.0,
        # Groq's gpt-oss reasoning models spend a large, variable chunk of
        # the completion budget on internal reasoning before the visible
        # answer. "low" cuts that overhead (~65% fewer completion tokens
        # in testing, same answer quality) which directly raises how many
        # requests fit under the provider's tokens-per-minute limit.
        **({"reasoning_effort": "low"} if LLM_PROVIDER == "groq" else {}),
    }
    if LLM_PROVIDER == "groq":
        waited = _rate_limiter().acquire(_estimate_request_tokens(payload))
        if waited:
            _diag.info("llm_rate_limit_paced: provider=groq waited_seconds=%.2f", waited)
    req = request.Request(
        f"{LLM_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        content = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        _diag.info(
            "llm_request_ok: provider=%s base_url=%s model=%s http=200 latency_ms=%d "
            "response_chars=%d prompt_tokens=%s completion_tokens=%s",
            LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, elapsed_ms, len(content),
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
        )
        breaker.record_success()
        return content
    except error.HTTPError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        body_snippet = ""
        try:
            body_snippet = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass

        reason = _classify_http_error(exc.code)
        _diag.error(
            "llm_request_error: provider=%s base_url=%s model=%s http=%d reason=%s category=%s latency_ms=%d "
            "exception=%s body=%s",
            LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, exc.code, reason, reason, elapsed_ms,
            type(exc).__name__, body_snippet,
        )
        if exc.code == 429:
            # A transient rate limit is not a provider outage: honor the
            # provider's own Retry-After and give it one retry instead of
            # tripping the breaker, which would otherwise silently degrade
            # every other in-flight question to the extractive fallback.
            retry_after = _parse_retry_after(exc, body_snippet)
            _diag.info(
                "llm_rate_limited_retry: provider=%s wait_seconds=%.2f", LLM_PROVIDER, retry_after,
            )
            time.sleep(retry_after)
            return _retry_once(payload, req.full_url)
        breaker.record_failure()
        return None
    except error.URLError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        reason = _classify_url_error(exc)
        _diag.error(
            "llm_request_error: provider=%s base_url=%s model=%s reason=%s category=connection_or_timeout latency_ms=%d "
            "exception=%s message=%s",
            LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, reason, elapsed_ms,
            type(exc).__name__, str(exc.reason)[:200],
        )
        breaker.record_failure()
        return None
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        _diag.error(
            "llm_request_error: provider=%s model=%s reason=malformed_response latency_ms=%d "
            "exception=%s message=%s",
            LLM_PROVIDER, LLM_MODEL, elapsed_ms,
            type(exc).__name__, str(exc)[:200],
        )
        breaker.record_failure()
        return None


def diagnostic_groq_ping() -> dict:
    """Minimal provider reachability check. Returns status dict, never raises."""
    if not llm_available():
        return {"ok": False, "reason": "no_api_key", "provider": LLM_PROVIDER}
    breaker = get_circuit_breaker()
    if not breaker.allow_request():
        return {"ok": False, "reason": "circuit_breaker_open", "provider": LLM_PROVIDER}

    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly: GROQ_OK"}],
        "max_tokens": 32,
        "temperature": 0.0,
        **({"reasoning_effort": "low"} if LLM_PROVIDER == "groq" else {}),
    }
    req = request.Request(
        f"{LLM_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            ok = "GROQ_OK" in content
            return {
                "ok": ok,
                "reason": "ok" if ok else "unexpected_response",
                "http": 200,
                "provider": LLM_PROVIDER,
                "model": LLM_MODEL,
                "response_snippet": content[:50],
            }
    except error.HTTPError as exc:
        return {"ok": False, "reason": _classify_http_error(exc.code), "http": exc.code, "provider": LLM_PROVIDER, "model": LLM_MODEL}
    except error.URLError as exc:
        return {"ok": False, "reason": _classify_url_error(exc), "provider": LLM_PROVIDER, "model": LLM_MODEL}
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__, "provider": LLM_PROVIDER, "model": LLM_MODEL}
