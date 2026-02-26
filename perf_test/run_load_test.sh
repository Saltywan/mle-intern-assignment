#!/bin/bash
# Run performance test with Locust
# Tests 30 RPS for 60 seconds

echo "Performance Test - Restaurant Recommendation API"
echo "=================================================="
echo ""
echo "Target: 30 RPS for 60 seconds"
echo "Requirement: p95 latency < 100ms"
echo ""

# Check if API is running
echo "Checking API health..."
if ! curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "❌ API is not running!"
    echo "Please start services first: ./start_services.sh"
    exit 1
fi
echo "✓ API is healthy"
echo ""

# Run Locust in headless mode
# -u 30 = 30 users (for 30 RPS with no wait time)
# -r 10 = spawn rate 10 users/second
# -t 60s = run for 60 seconds
# --html = generate HTML report

echo "Starting load test..."
echo ""

locust -f locustfile.py \
    --host http://localhost:8000 \
    --users 30 \
    --spawn-rate 10 \
    --run-time 60s \
    --headless \
    --html report.html \
    --csv results

echo ""
echo "=================================================="
echo "Test complete! Results saved:"
echo "  - HTML report: report.html"
echo "  - CSV data: results_stats.csv"
echo "=================================================="
