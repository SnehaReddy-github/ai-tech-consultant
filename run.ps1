Write-Host "Starting AI Tech Consultant (All 3 Services)..." -ForegroundColor Cyan

$root = $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\task1-knowledge-brain'; .\.venv\Scripts\Activate.ps1; uvicorn app.main:app --host 0.0.0.0 --port 8001"
Start-Sleep -Seconds 2

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\task2-inbox-agent'; npm start"
Start-Sleep -Seconds 1

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\task3-meeting-to-scope'; .\.venv\Scripts\Activate.ps1; uvicorn app.main:app --host 0.0.0.0 --port 8003"

Write-Host ""
Write-Host "All services launched!" -ForegroundColor Green
Write-Host "  Task 1 (Knowledge Brain) : http://localhost:8001  (Docs: http://localhost:8001/docs)"
Write-Host "  Task 2 (Inbox Agent)     : http://localhost:8002"
Write-Host "  Task 3 (Meeting to Scope): http://localhost:8003  (Docs: http://localhost:8003/docs)"
