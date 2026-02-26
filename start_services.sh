#!/bin/bash

# Startup script for the recommendation service

echo "Starting Restaurant Recommendation Service..."
echo "=============================================="

# Check if data directory exists
if [ ! -d "data" ]; then
    echo "Error: data/ directory not found!"
    echo "Please run generate_dataset.py first"
    exit 1
fi

# Check if model exists
if [ ! -f "model/model2.pt" ]; then
    echo "Error: model2.pt not found in model/ directory!"
    echo "Please train the model first using train_model.py"
    exit 1
fi

echo ""
echo "Step 1: Starting Docker services..."
docker-compose up -d

echo ""
echo "Step 2: Waiting for services to be healthy..."
sleep 10

# Wait for Redis
echo "Checking Redis..."
until docker exec recommender-redis redis-cli ping > /dev/null 2>&1; do
    echo "  Waiting for Redis..."
    sleep 2
done
echo "  ✓ Redis is ready"

# Wait for API
echo "Checking API server..."
until curl -f http://localhost:8000/health > /dev/null 2>&1; do
    echo "  Waiting for API server..."
    sleep 2
done
echo "  ✓ API server is ready"

echo ""
echo "Step 3: Loading data into Redis..."
docker exec -e REDIS_HOST=redis recommender-api python load_redis.py /app/data

echo ""
echo "Step 4: Building H3 Spatial Index..."
curl -X POST http://localhost:8000/refresh_index

echo ""
echo "=============================================="
echo "✓ Service is ready!"
echo "API endpoint: http://localhost:8000"
echo "=============================================="
echo ""
echo "To run performance test:"
echo "  cd perf_test"
echo "  ./run_load_test.sh                   # Automated Locust test"
echo "  locust -f locustfile.py --host http://localhost:8000  # Web UI"
echo ""
echo "To stop services:"
echo "  docker-compose down"
