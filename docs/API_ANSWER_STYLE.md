# Readable API answers

Interactive launcher: `.venv/Scripts/python.exe -m evals.serve_local_assistant`.
It retains the four-book Phase Eight runtime and excludes the 116-page mathematics book.
The frozen evaluation launcher keeps composition disabled by default.

Set a valid GROQ_API_KEY in the local .env file. Restart the interactive server after changing credentials.
Never put a key in chat, frontend JavaScript, or committed documentation.

Document-supported text answers can be rewritten by the configured API LLM using only selected verified quotations. A second API model judgement checks support and completeness; this is fallible model checking, not independent proof. Original checked excerpts and provenance remain available, including original page images. Calculated and visual answers retain their existing checked form. Unchecked or malformed rewrites fall back to the original answer.

When retrieval returns insufficient context, only the question is sent for general knowledge. The answer explicitly states that the information is not available in the uploaded documents. It has no PDF citations, proof claims or reference images. Inference/grounding runtime failures do not trigger this fallback. If the API fails, the app retains the refusal and reports API unavailability.

The user explicitly approved sending selected PDF excerpts to the configured API provider for rewriting. API_DOCUMENT_REWRITE_ENABLED is a separate opt-in flag; the interactive launcher enables it. API_ANSWER_COMPOSITION_ENABLED controls the complete layer. Provider credentials remain on the backend.

Live verification found that the currently configured Groq key returns HTTP 401 (Invalid API Key). Live generation is blocked until that local credential is replaced. No API-generation success is claimed from mocked tests. Historical Phase Eight accuracy results describe the frozen version, not this new layer.
