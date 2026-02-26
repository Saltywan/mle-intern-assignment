@echo off
REM Startup script for the recommendation service (Windows)

echo Starting Restaurant Recommendation Service...
echo ==============================================

REM Check if data directory exists
if not exist "data" (
    echo Error: data/ directory not found!
    echo Please run generate_dataset.py first
    exit /b 1
)

REM Check if model exists
if not exist "model\model2.pt" (
    echo Error: model2.pt not found in model/ directory!
    echo Please train the model first using train_model.py
    exit /b 1
)

echo.
echo Step 1: Starting Docker services...
docker-compose up -d

echo.
echo Step 2: Waiting for services to be healthy...
timeout /t 10 /nobreak >nul

REM Wait for Redis
echo Checking Redis...
:wait_redis
docker exec recommender-redis redis-cli ping >nul 2>&1
if errorlevel 1 (
    echo   Waiting for Redis...
    timeout /t 2 /nobreak >nul
    goto wait_redis
)
echo   * Redis is ready

REM Wait for API
echo Checking API server...
:wait_api
curl -f http://localhost:8000/health >nul 2>&1
if errorlevel 1 (
    echo   Waiting for API server...
    timeout /t 2 /nobreak >nul
    goto wait_api
)
echo   * API server is ready

echo.
echo Step 3: Loading data into Redis...
docker exec -e REDIS_HOST=redis recommender-api python load_redis.py /app/data

echo.
echo Step 4: Building H3 Spatial Index...
curl -X POST http://localhost:8000/refresh_index
echo.

echo ==============================================
echo * Service is ready!
echo API endpoint: http://localhost:8000
echo ==============================================
echo.
echo To run performance test:
echo   cd perf_test
echo   run_load_test.bat                    # Automated Locust test
echo   locust -f locustfile.py --host http://localhost:8000  # Web UI
echo.
echo To stop services:
echo   docker-compose down
