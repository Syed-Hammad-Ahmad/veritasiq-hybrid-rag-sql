# Launch VeritasIQ FastAPI Backend + Live High-Craft Web UI on Windows
.\.venv\Scripts\Activate.ps1
Write-Host "Starting VeritasIQ at http://127.0.0.1:8000 (Swagger API Docs at http://127.0.0.1:8000/docs)" -ForegroundColor Green
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
