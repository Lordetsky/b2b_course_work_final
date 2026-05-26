
param(
    [switch]$Backend,
    [switch]$Frontend
)

$env:PYTHONPATH = "src"

if ($Backend) {
    Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    python -m uvicorn app_backend:app --reload --host 127.0.0.1 --port 8000
}
elseif ($Frontend) {
    Write-Host "Starting Streamlit dashboard (backend expected at $($env:B2B_BACKEND_URL))..." -ForegroundColor Cyan
    python -m streamlit run app_unified.py
}
else {
    Write-Host "Starting FastAPI backend in background ..." -ForegroundColor Cyan
    $backendProcess = Start-Process -PassThru python `
        -ArgumentList "-m", "uvicorn", "app_backend:app", "--host", "127.0.0.1", "--port", "8000"

    $deadline = (Get-Date).AddSeconds(15)
    do {
        Start-Sleep -Milliseconds 500
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 1
            if ($resp.StatusCode -eq 200) { break }
        } catch { }
    } while ((Get-Date) -lt $deadline)

    Write-Host "Starting Streamlit on http://localhost:8501 ..." -ForegroundColor Cyan
    try {
        python -m streamlit run app_unified.py
    } finally {
        if ($backendProcess -and (-not $backendProcess.HasExited)) {
            Stop-Process -Id $backendProcess.Id -Force
        }
    }
}
