# Start the Audio Enhancer UI in your browser (http://localhost:8501).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") -m streamlit run app.py --server.port 8501 @args
