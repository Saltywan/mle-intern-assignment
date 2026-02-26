# Restaurant Recommendation API

High-performance HTTP API for restaurant recommendations with Redis-backed feature storage.

## Architecture

- **API Server**: FastAPI with batch inference and H3-based geospatial filtering
- **Database**: Redis for sub-millisecond feature lookups
- **Model**: TorchScript-optimized PyTorch model
- **Performance**: 30+ RPS with p95 latency < 100ms

## Prerequisites

1. **Docker & Docker Compose** installed
2. **Python 3.11** (for performance testing)
3. **Data files** generated (run `python generate_dataset.py`)
4. **Trained model** (`model/model2.pt`)

### 📦 Setup for Performance Tests

```bash
cd perf_test
pip install -r requirements.txt
```

### Training the Model

You have two options for training the model:

1.  **Recommended (Cloud/Modern CPU):** `python train_model.py`
    *   Uses **BF16 Mixed Precision** (requires AVX512_BF16 support, e.g., AMD Threadripper, newer Intel/AMD server CPUs).
    *   Achieves <60s per epoch.

2.  **Fallback (Older/Local Consumer Hardware):** `python train_model_fp32.py`
    *   Uses standard **FP32** precision.
    *   Compatible with all CPUs but will be slower (~95-150s per epoch on typical hardware).
    *   Use this if the main script crashes.

## Quick Start

### 1. Start the Services

**Linux/Mac:**
```bash
chmod +x start_services.sh
./start_services.sh
```

**Windows:**
```cmd
start_services.bat
```

**Or manually:**
```bash
docker-compose up -d
# Wait for services to be healthy
docker exec recommender-api python load_redis.py /app/data
curl -X POST http://localhost:8000/refresh_index
```

### 2. Verify the Service

```bash
curl http://localhost:8000/health
```

### 3. Test a Recommendation Request

```bash
curl -X POST "http://localhost:8000/recommend/0" \
  -H "Content-Type: application/json" \
  -d '{
    "candidate_restaurant_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "latitude": 13.8971,
    "longitude": 100.6151,
    "size": 5,
    "max_dist": 80000,
    "sort_dist": false
  }'
```

## Performance Testing

### Load Test with Locust (30 RPS for 60 seconds)

**Automated:** (Recommended)
```bash
# Linux/Mac
chmod +x perf_test/run_load_test.sh
./perf_test/run_load_test.sh

# Windows
cd perf_test
run_load_test.bat
```

**Manual with Web UI:**
```bash
cd perf_test
locust -f locustfile.py --host http://localhost:8000
# Open http://localhost:8089
# Set: Users=30, Spawn rate=10, Duration=60s
```

**Headless mode:**
```bash
locust -f locustfile.py \
    --host http://localhost:8000 \
    --users 30 --spawn-rate 10 --run-time 60s \
    --headless --html report.html
```

This generates:
- `report.html` - Visual performance report with charts
- `results_stats.csv` - Detailed statistics including p95/p99 latencies

## API Specification

### Endpoint: `POST /recommend/{user_id}`

**Request Body:**
```json
{
  "candidate_restaurant_ids": [1, 2, 3],
  "latitude": 13.7563,
  "longitude": 100.5018,
  "size": 20,
  "max_dist": 5000,
  "sort_dist": false
}
```

**Response:**
```json
{
  "restaurants": [
    {
      "id": 2,
      "score": 0.852,
      "displacement": 12005.5
    },
    {
      "id": 8,
      "score": 0.721,
      "displacement": 2450.3
    }
  ]
}
```

**Parameters:**
- `candidate_restaurant_ids`: List of restaurant IDs to rank
- `latitude`: User's current latitude
- `longitude`: User's current longitude
- `size`: Number of recommendations to return (default: 20)
- `max_dist`: Maximum distance in meters (default: 5000)
- `sort_dist`: Sort by distance if true, score if false (default: false)

## System Architecture

### Data Flow
```
Request → FastAPI → Redis (features) → Model Inference → Response
                 ↓
            H3 Geospatial Filter
```

### Performance Optimizations

1. **Redis Feature Storage**
   - User features: 30 float32 values per user
   - Restaurant features: 10 float32 + lat/lon per restaurant
   - Binary format for minimal latency

2. **Batch Inference**
   - All candidates processed in single model forward pass
   - Avoids repeated model calls

3. **H3 Geospatial Indexing**
   - Fast spatial filtering before distance calculation
   - Reduces expensive geodesic computations

4. **TorchScript Model**
   - Pre-compiled model for faster inference
   - CPU-optimized with thread count tuning

5. **Uvicorn Multi-worker**
   - 2 workers for parallel request handling
   - Efficient resource utilization

### Resource Allocation
- **Redis**: 2 CPU cores, 2GB RAM
- **API**: 2 CPU cores, 2GB RAM
- **Total**: 4 cores, 4GB RAM

## Project Structure

```
recommender/
├── api_server.py           # FastAPI application
├── load_redis.py           # Data loader for Redis
├── requirements.txt        # Python dependencies
├── Dockerfile              # API container image
├── docker-compose.yml      # Service orchestration
├── start_services.sh       # Linux/Mac startup script
├── start_services.bat      # Windows startup script
├── README.md              # This file
└── perf_test/
    ├── locustfile.py      # Locust load test definition
    ├── run_load_test.sh   # Automated test runner (Linux/Mac)
    ├── run_load_test.bat  # Automated test runner (Windows)
    └── load_test.py       # Quick functional test script
```

## Stopping the Services

```bash
docker-compose down
```

## Performance Benchmarks

Expected performance on 4-core, 4GB system:

| Metric | Target | Typical |
|--------|--------|---------|
| RPS | 30 | 35-40 |
| p50 latency | - | 40-60ms |
| p95 latency | <100ms | 70-90ms |
| p99 latency | - | 95-110ms |