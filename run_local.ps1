param(
    [switch]$Headless,
    [switch]$EnableAgentApi,
    [ValidateRange(1, 65535)]
    [int]$Port = 8501
)

$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$ollamaPath = Join-Path $projectRoot '.tools\ollama\ollama.exe'
$modelPath = Join-Path $projectRoot 'data\models'
$modelName = 'qwen2.5:3b-instruct'

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Project virtual environment is missing. Create .venv and install requirements.txt first.'
}
if (-not (Test-Path -LiteralPath $ollamaPath)) {
    throw 'Project-local Ollama runtime is missing. Reinstall it under .tools\ollama.'
}

$null = New-Item -ItemType Directory -Force -Path $modelPath
$env:OLLAMA_MODELS = $modelPath
$env:OLLAMA_CONTEXT_LENGTH = '4096'
$env:OLLAMA_NO_CLOUD = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:FQ_OLLAMA_MODEL = $modelName

$ollamaServer = $null
$serverPort = 11435
$portAvailable = $false
while ($serverPort -lt 11500) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $serverPort)
    $listenerStarted = $false
    try {
        $listener.Start()
        $listenerStarted = $true
        $portAvailable = $true
        break
    }
    catch {
        $serverPort++
    }
    finally {
        if ($listenerStarted) {
            $listener.Stop()
        }
    }
}
if (-not $portAvailable) {
    throw 'Could not find an available local port for Ollama.'
}
$env:OLLAMA_HOST = "127.0.0.1:$serverPort"
$env:FQ_OLLAMA_HOST = "http://127.0.0.1:$serverPort"

try {
    $ollamaServer = Start-Process -FilePath $ollamaPath -ArgumentList 'serve' -WindowStyle Hidden -PassThru
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $null = Invoke-RestMethod -Uri "$($env:FQ_OLLAMA_HOST)/api/tags" -TimeoutSec 2
            $ready = $true
            break
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        throw "Ollama did not start at $($env:FQ_OLLAMA_HOST)."
    }

    $installedModels = & $ollamaPath list
    if ($LASTEXITCODE -ne 0) {
        throw 'Ollama could not list the models in the project-local model store.'
    }
    if (-not ($installedModels | Select-String -SimpleMatch $modelName -Quiet)) {
        Write-Host "Pulling $modelName into data\models for this project..."
        & $ollamaPath pull $modelName
        if ($LASTEXITCODE -ne 0) {
            throw "Could not download $modelName. Check internet access, then run this launcher again."
        }
    }

    Push-Location $projectRoot
    try {
        $streamlitArgs = @(
            'run', 'app\streamlit_app.py',
            '--server.address=127.0.0.1',
            "--server.port=$Port"
        )
        if ($Headless) { $streamlitArgs += '--server.headless=true' }
        if ($EnableAgentApi) { $streamlitArgs += '--server.enableAgentApi=true' }
        & $pythonPath -m streamlit @streamlitArgs
    }
    finally {
        Pop-Location
    }
}
finally {
    if ($ollamaServer -and -not $ollamaServer.HasExited) {
        Stop-Process -Id $ollamaServer.Id -Force -ErrorAction SilentlyContinue
    }
}
