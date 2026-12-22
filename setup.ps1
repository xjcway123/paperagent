$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython=Get-Command python -ErrorAction SilentlyContinue
$taskPythonPath=Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
if(-not(Test-Path -LiteralPath $taskPythonPath) -and $taskPython){$taskPythonPath=$taskPython.Source}
if(-not(Test-Path -LiteralPath $taskPythonPath)){throw '需要Python 3.11+；请安装后加入PATH。'}
$repair = -not (Test-Path -LiteralPath '.venv\Scripts\python.exe')
if(-not $repair){
  $base = (Get-Content -LiteralPath '.venv\pyvenv.cfg' | Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1) -replace '^home\s*=\s*',''
  $repair = !$base -or !(Test-Path -LiteralPath (Join-Path $base 'python.exe'))
}
if($repair){& $taskPythonPath -m venv .venv;if($LASTEXITCODE){throw '创建虚拟环境失败'}}
& .\.venv\Scripts\python.exe -m pip install -r backend\requirements.lock.txt
if($LASTEXITCODE){throw '后端依赖安装失败'}
Push-Location frontend
try{& npm.cmd ci;if($LASTEXITCODE){throw '前端依赖安装失败'};& npm.cmd run build;if($LASTEXITCODE){throw '前端构建失败'}}finally{Pop-Location}
if(-not(Test-Path -LiteralPath '.env')){Copy-Item -LiteralPath '.env.example' -Destination '.env'}
Write-Host '安装完成。可在.env中配置DeepSeek密钥，然后双击start.cmd。'
