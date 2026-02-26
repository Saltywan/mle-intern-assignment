@echo off
REM Run performance test with Locust (Windows)
REM Tests 30 RPS for 60 seconds

echo Performance Test - Restaurant Recommendation API
echo ==================================================
echo.
echo Target: 30 RPS for 60 seconds
echo Requirement: p95 latency ^< 100ms
echo.

REM Check if API is running
echo Checking API health...
curl -f http://localhost:8000/health >nul 2>&1
if errorlevel 1 (
    echo Error: API is not running!
    echo Please start services first: start_services.bat
    exit /b 1
)
echo * API is healthy
echo.

echo Starting load test...
echo.

REM Run Locust in headless mode
locust -f locustfile.py --host http://localhost:8000 --users 30 --spawn-rate 10 --run-time 60s --headless --html report.html --csv results

echo.
echo ==================================================
echo Test complete! Results saved:
echo   - HTML report: report.html
echo   - CSV data: results_stats.csv
echo ==================================================
