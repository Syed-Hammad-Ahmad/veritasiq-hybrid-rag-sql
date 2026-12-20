# Windows PowerShell One-Time Setup Script for VeritasIQ
Write-Host "=== VeritasIQ Windows Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..."
    python -m venv .venv
}

Write-Host "Activating .venv and upgrading pip..."
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "`nCreated .env from .env.example — paste your GEMINI_API_KEY in .env before running!" -ForegroundColor Yellow
}

Write-Host "`nRunning automated security & integration test suite..." -ForegroundColor Cyan
pytest -v

Write-Host "`nSetup complete! Next steps:" -ForegroundColor Green
Write-Host "1. Put your GEMINI_API_KEY inside .env"
Write-Host "2. Unzip Olist CSVs into data\raw\olist\ and run: python scripts/load_olist_data.py --backend sqlite"
Write-Host "3. Drop UNCTAD/10-K PDFs into data\pdfs\ and run: python scripts/ingest_pdfs.py"
Write-Host "4. Launch VeritasIQ: .\run_local.ps1"
