"""
Locust load testing for restaurant recommendation API
Run: locust -f locustfile.py --host http://localhost:8000
"""
from pathlib import Path
import pandas as pd
from locust import HttpUser, task, between, events
import random


# Load test requests at startup
test_requests = None


@events.init.add_listener
def on_locust_init(environment, **kwargs):
    """Load test requests when Locust starts"""
    global test_requests
    data_dir = Path("../../data")
    if not data_dir.exists():
        data_dir = Path("../data")
    
    print(f"Loading test requests from {data_dir}...")
    test_requests = pd.read_parquet(data_dir / "requests.parquet").to_dict('records')
    print(f"✓ Loaded {len(test_requests)} test requests")


class RecommendationUser(HttpUser):
    """Simulates a user making recommendation requests"""
    
    # Wait 0-1 seconds between requests (to allow ramping up to target RPS)
    wait_time = between(0.1, 1.0)
    
    @task
    def get_recommendations(self):
        """Make a recommendation request"""
        # Pick a random request from test data
        request_data = random.choice(test_requests)
        
        user_id = str(request_data["user_id"])  # Convert to string
        
        # Convert numpy arrays to lists for JSON serialization
        candidate_ids = request_data["candidate_restaurant_ids"]
        if hasattr(candidate_ids, 'tolist'):
            candidate_ids = candidate_ids.tolist()
        
        payload = {
            "candidate_restaurant_ids": candidate_ids,
            "latitude": float(request_data["latitude"]),
            "longitude": float(request_data["longitude"]),
            "size": int(request_data["size"]),
            "max_dist": int(request_data["max_dist"]),
            "sort_dist": bool(request_data["sort_dist"])
        }
        
        with self.client.post(
            f"/recommend/{user_id}",
            json=payload,
            catch_response=True,
            name="/recommend"
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status {response.status_code}")
