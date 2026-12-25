param(
    [ValidateSet('Setup','Doctor','Test','Web','BaselineDemo','OptimizedDemo','BaselineOffline','OptimizedOffline','Compare')]
    [string]$Action = 'Doctor',
    [string]$Query = '',
    [int]$TopK = 5,
    [string]$Environment = 'literature-agent'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$condaCommand = 'conda'
if (-not $env:HF_HOME) {
    $env:HF_HOME = Join-Path $projectRoot 'data\huggingface_cache'
}

if (-not (Get-Command $condaCommand -ErrorAction SilentlyContinue)) {
    $fallbackConda = 'D:\Anaconda3\_conda.exe'
    if (Test-Path -LiteralPath $fallbackConda) {
        $condaCommand = $fallbackConda
    }
    else {
        throw 'Conda was not found. Open Anaconda PowerShell Prompt or run conda init powershell.'
    }
}

if ($Action -eq 'Setup') {
    $setupArgs = @(
        'env', 'update', '--name', $Environment,
        '--file', (Join-Path $projectRoot 'environment.yml'), '--prune'
    )
    Push-Location $projectRoot
    try {
        & $condaCommand @setupArgs
        $commandExitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    exit $commandExitCode
}

$pythonArgs = @('run','--no-capture-output','--name',$Environment,'python','-B')
$actionArgs = @()

switch ($Action) {
    'Doctor' {
        $actionArgs = @((Join-Path $projectRoot 'scripts\verify_environment.py'),'--profile','demo')
    }
    'Test' {
        $actionArgs = @('-m','pytest','-q')
    }
    'Web' {
        $actionArgs = @((Join-Path $projectRoot 'scripts\web_server.py'))
    }
    'Compare' {
        $actionArgs = @((Join-Path $projectRoot 'scripts\launch.py'),'--task','compare')
    }
    'BaselineOffline' {
        $actionArgs = @((Join-Path $projectRoot 'scripts\launch.py'),'--mode','baseline','--task','offline')
    }
    'OptimizedOffline' {
        $actionArgs = @((Join-Path $projectRoot 'scripts\launch.py'),'--mode','optimized','--task','offline')
    }
    'BaselineDemo' {
        if (-not $Query.Trim()) {
            throw 'BaselineDemo requires a research question passed with -Query.'
        }
        $actionArgs = @(
            (Join-Path $projectRoot 'scripts\launch.py'),
            '--mode','baseline','--task','online','--query',$Query,'--top-k',[string]$TopK
        )
    }
    'OptimizedDemo' {
        if (-not $Query.Trim()) {
            throw 'OptimizedDemo requires a research question passed with -Query.'
        }
        $actionArgs = @(
            (Join-Path $projectRoot 'scripts\launch.py'),
            '--mode','optimized','--task','online','--query',$Query,'--top-k',[string]$TopK
        )
    }
}

$allArgs = $pythonArgs + $actionArgs
& $condaCommand @allArgs
exit $LASTEXITCODE
