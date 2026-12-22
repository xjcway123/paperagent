param([switch]$Demo, [switch]$Check)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$cfg = Join-Path $PSScriptRoot '.venv\pyvenv.cfg'
$deps = Join-Path $PSScriptRoot '.venv\Lib\site-packages'
if (!(Test-Path -LiteralPath $cfg) -or !(Test-Path -LiteralPath $deps)) { throw 'Run setup.cmd to install dependencies.' }
$meta = Get-Content -LiteralPath $cfg
$homeLine = ($meta | Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1) -replace '^home\s*=\s*',''
if (!$homeLine -or !(Test-Path -LiteralPath (Join-Path $homeLine 'python.exe')) -or !(Test-Path -LiteralPath $taskPython)) {
    $taskPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    if (!(Test-Path -LiteralPath $taskPython)) { throw 'Run setup.cmd to repair the virtual environment.' }
    $version = & $taskPython -B -c "import sys;print('%d.%d' % sys.version_info[:2])"
    if (!($meta -match ("^version\s*=\s*" + [regex]::Escape($version) + "\."))) { throw 'Python version changed. Run setup.cmd.' }
    $env:PYTHONPATH = "$deps;$env:PYTHONPATH"
}
if (!(Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend\dist\index.html'))) { throw 'Run setup.cmd to build the frontend.' }
if ($Demo -or $Check) {
    $env:PAPERAGENT_DEMO_ONLY = '1'
    $env:PYTHON_DOTENV_DISABLED = '1'
    $env:DEEPSEEK_API_KEY = ''
    $env:PAPERAGENT_MILVUS_RANK_URL = ''
    $env:PAPERAGENT_PORT = '17867'
    $env:PAPERAGENT_DATA = Join-Path $PSScriptRoot 'data\offline-demo'
}
if ($Check) {
    & $taskPython -B -c "import sys;sys.path.insert(0,'backend');import fastapi,uvicorn,langgraph,deepagents,pypdf,paperagent.advanced_review;print('PaperAgent dependencies OK', sys.version.split()[0])"
    exit $LASTEXITCODE
}
if ($Demo) { Write-Host 'Offline demo only - http://127.0.0.1:17867' }
else { Write-Host 'PaperAgent - http://127.0.0.1:17865 (default port)' }
Write-Host 'Press Ctrl+C to stop the local service.'
& $taskPython -B (Join-Path $PSScriptRoot 'run.py')
exit $LASTEXITCODE

