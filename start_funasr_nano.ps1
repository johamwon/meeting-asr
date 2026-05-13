$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$env:ASR_ENGINE = "funasr-nano"
$env:ASR_MODEL_PATH = Join-Path $root "models\Fun-ASR-Nano-2512"
$env:ASR_REMOTE_CODE = Join-Path $root "vendor\Fun-ASR\model.py"
$env:ASR_DEVICE = "cpu"
$env:ASR_CHUNK_SECONDS = "20"
$env:PYTHONIOENCODING = "utf-8"

.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
