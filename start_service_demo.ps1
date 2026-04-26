
param(
    [switch]$Backend,
    [switch]$Frontend
)

$env:PYTHONPATH = "src"

if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
        $parts = $_ -split '=', 2
        if ($parts.Count -eq 2) {
            [System.Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), "Process")
        }
    }
}

$backendHost = if ($env:B2B_BACKEND_HOST) { $env:B2B_BACKEND_HOST } else { "127.0.0.1" }
$backendPort = if ($env:B2B_BACKEND_PORT) { $env:B2B_BACKEND_PORT } else { "8000" }
$frontendHost = if ($env:B2B_FRONTEND_HOST) { $env:B2B_FRONTEND_HOST } else { "127.0.0.1" }
$frontendPort = if ($env:B2B_FRONTEND_PORT) { $env:B2B_FRONTEND_PORT } else { "8501" }
$env:B2B_BACKEND_URL = if ($env:B2B_LOCAL_BACKEND_URL) { $env:B2B_LOCAL_BACKEND_URL } else { "http://$backendHost`:$backendPort" }

function Test-BindablePort {
    param(
        [string]$Host,
        [int]$Port,
        [string]$Label
    )

    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse($Host), $Port)
        $listener.Start()
        $listener.Stop()
    }
    catch {
        if ($listener) {
            try { $listener.Stop() } catch { }
        }
        throw "❌ $Label не может открыть $Host`:$Port. Освободи порт, измени B2B_BACKEND_PORT / B2B_FRONTEND_PORT или запусти проект вне ограниченной среды."
    }
}

if ($Backend) {
    Test-BindablePort -Host $backendHost -Port ([int]$backendPort) -Label "Backend"
    Write-Host "Starting FastAPI backend on http://$backendHost`:$backendPort ..." -ForegroundColor Cyan
    python -m uvicorn app_backend:app --reload --host $backendHost --port $backendPort
}
elseif ($Frontend) {
    Test-BindablePort -Host $frontendHost -Port ([int]$frontendPort) -Label "Frontend"
    Write-Host "Starting Streamlit dashboard on http://$frontendHost`:$frontendPort (backend: $($env:B2B_BACKEND_URL))..." -ForegroundColor Cyan
    python -m streamlit run app_unified.py --server.address $frontendHost --server.port $frontendPort
}
else {
    Test-BindablePort -Host $backendHost -Port ([int]$backendPort) -Label "Backend"
    Test-BindablePort -Host $frontendHost -Port ([int]$frontendPort) -Label "Frontend"
    Write-Host "Starting FastAPI backend in background ..." -ForegroundColor Cyan
    $backendProcess = Start-Process -PassThru python `
        -ArgumentList "-m", "uvicorn", "app_backend:app", "--host", $backendHost, "--port", $backendPort

    $deadline = (Get-Date).AddSeconds(15)
    do {
        Start-Sleep -Milliseconds 500
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -Uri "$($env:B2B_BACKEND_URL)/api/health" -TimeoutSec 1
            if ($resp.StatusCode -eq 200) { break }
        } catch { }
    } while ((Get-Date) -lt $deadline)

    Write-Host "Starting Streamlit on http://$frontendHost`:$frontendPort ..." -ForegroundColor Cyan
    try {
        python -m streamlit run app_unified.py --server.address $frontendHost --server.port $frontendPort
    } finally {
        if ($backendProcess -and (-not $backendProcess.HasExited)) {
            Stop-Process -Id $backendProcess.Id -Force
        }
    }
}
