@echo off
cd /d "%~dp0"
if not exist "frontend\dist\index.html" (
  echo Building the React dashboard once - needs Node.js from https://nodejs.org
  pushd frontend
  call npm install
  call npm run build
  popd
)
echo Starting the live system: MQTT broker, ingestion service, sensor gateway, and the API with the React dashboard.
echo Close the four windows to stop it.
start "MQTT broker" cmd /k python broker.py
timeout /t 3 /nobreak >nul
start "Ingestion service" cmd /k python ingest_service.py
timeout /t 8 /nobreak >nul
start "Sensor gateway" cmd /k python sensor_publisher.py --interval 1
start "API + dashboard - http://127.0.0.1:8765" cmd /k python -m uvicorn api:app --port 8765
echo.
echo Dashboard: http://127.0.0.1:8765   (choose "Live: MQTT sensors + database" in the sidebar)
echo REST API:  http://127.0.0.1:8765/docs
pause
