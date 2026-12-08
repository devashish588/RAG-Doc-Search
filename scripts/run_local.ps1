param(
    [string]$DataDir = '',
    [int]$Port = 9831,
    [int]$GpuLayers = 37,
    [int]$BatchSize = 16
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create .venv and install requirements.txt before starting the app.'
}
if (-not $DataDir) { $DataDir = Join-Path $projectRoot 'data\local_debug\showcase' }
$env:DATA_DIR = [System.IO.Path]::GetFullPath($DataDir)
$env:FASTEMBED_CACHE_DIR = Join-Path $projectRoot 'data\fastembed_cache'
$env:LOCAL_INFERENCE_ENABLED = 'true'
$env:LOCAL_GROUNDING_ENABLED = 'true'
$env:LOCAL_INFERENCE_URL = 'http://127.0.0.1:11435'
$env:LOCAL_INFERENCE_MODEL = 'qwen3-vl:4b-instruct'
$env:LOCAL_INFERENCE_GPU_LAYERS = [string]$GpuLayers
$env:LOCAL_INFERENCE_BATCH_SIZE = [string]$BatchSize
$env:ANONYMIZED_TELEMETRY = 'False'
$env:PYTHON_DOTENV_DISABLED = '1'
$env:LLM_API_KEY = ''; $env:GROQ_API_KEY = ''; $env:OPENROUTER_API_KEY = ''
try {
    $modelList = Invoke-RestMethod -Uri "$env:LOCAL_INFERENCE_URL/api/tags" -TimeoutSec 10
} catch { throw 'Start Ollama on 127.0.0.1:11435 first. See docs/PHASE5_SHOWCASE_GUIDE.md.' }
if (-not ($modelList.models | Where-Object { $_.name -eq $env:LOCAL_INFERENCE_MODEL })) {
    throw 'Install qwen3-vl:4b-instruct in the loopback Ollama runtime first.'
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Local app exited with code $LASTEXITCODE" }
} finally { Pop-Location }
