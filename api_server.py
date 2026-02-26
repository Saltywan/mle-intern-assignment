"""
FastAPI server for restaurant recommendation
Optimized for 30 RPS with p95 < 100ms
"""
import os
import json
import time
import logging
from typing import List, Optional
from pathlib import Path

import numpy as np
import torch
import redis
import h3
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendRequest(BaseModel):
    candidate_restaurant_ids: List[int]
    latitude: float
    longitude: float
    size: int = 20
    max_dist: int = 5000
    sort_dist: bool = False


class Restaurant(BaseModel):
    id: int
    score: float
    displacement: float


class RecommendResponse(BaseModel):
    restaurants: List[Restaurant]


# Initialize FastAPI
app = FastAPI(title="Restaurant Recommendation API")

# Global variables
model = None
redis_client = None
h3_index = None  # Spatial index: {h3_cell: set(restaurant_ids)}
restaurant_locations = None  # {restaurant_id: (lat, lon)}
INPUT_DIM = 40  # 30 user features + 10 restaurant features
H3_RESOLUTION = 7  # 1.41km edge length, proven optimal in load testing


def load_model():
    """Load the TorchScript model"""
    model_path = Path(os.getenv("MODEL_PATH", "/app/model/model2.pt"))
    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    # Optimize for inference
    torch.set_num_threads(2)  # Limit threads per worker to reduce contention
    torch.jit.optimize_for_inference(model)  # Additional optimization
    return model


def init_redis():
    """Initialize Redis connection"""
    host = os.getenv("REDIS_HOST", "redis")
    port = int(os.getenv("REDIS_PORT", 6379))
    return redis.Redis(host=host, port=port, decode_responses=False, max_connections=50)


def build_h3_index(redis_client):
    """
    Build H3 spatial index for all restaurants at startup
    Returns: (h3_index, restaurant_locations)
    """
    logger.info("Building H3 spatial index...")
    
    # Get all restaurant keys
    restaurant_keys = redis_client.keys("restaurant:*")
    logger.info(f"Found {len(restaurant_keys)} restaurants")
    
    h3_index = {}
    restaurant_locations = {}
    
    # Fetch all restaurant data
    pipe = redis_client.pipeline()
    for key in restaurant_keys:
        pipe.get(key)
    
    results = pipe.execute()
    
    for key, data in zip(restaurant_keys, results):
        if data is None:
            continue
        
        # Extract restaurant ID and location
        rid = int(key.decode().split(":")[1])
        arr = np.frombuffer(data, dtype=np.float32)
        lat = float(arr[10])
        lon = float(arr[11])
        
        # Store location
        restaurant_locations[rid] = (lat, lon)
        
        # Compute H3 cell
        h3_cell = h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
        
        # Add to index
        if h3_cell not in h3_index:
            h3_index[h3_cell] = set()
        h3_index[h3_cell].add(rid)
    
    logger.info(f"Built H3 index with {len(h3_index)} cells covering {len(restaurant_locations)} restaurants")
    return h3_index, restaurant_locations


@app.on_event("startup")
async def startup_event():
    """Load model, connect to Redis, and build H3 index on startup"""
    global model, redis_client, h3_index, restaurant_locations
    model = load_model()
    redis_client = init_redis()
    # Try to build index, but it might be empty if data isn't loaded yet
    h3_index, restaurant_locations = build_h3_index(redis_client)
    print("Model loaded, Redis connected, and H3 index built")


@app.post("/refresh_index")
async def refresh_index():
    """Force rebuild of H3 index (call after loading data)"""
    global h3_index, restaurant_locations
    t0 = time.time()
    h3_index, restaurant_locations = build_h3_index(redis_client)
    duration = time.time() - t0
    return {
        "status": "indexed", 
        "restaurants": len(restaurant_locations), 
        "cells": len(h3_index),
        "duration_seconds": duration
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}


def get_user_features(user_id: str) -> np.ndarray:
    """Retrieve user features from Redis"""
    key = f"user:{user_id}"
    data = redis_client.get(key)
    if data is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    return np.frombuffer(data, dtype=np.float32)


def get_restaurant_features_batch(restaurant_ids: List[int]) -> dict:
    """Retrieve restaurant features for multiple restaurants using pipeline"""
    pipe = redis_client.pipeline()
    for rid in restaurant_ids:
        pipe.get(f"restaurant:{rid}")
    
    results = pipe.execute()
    
    restaurant_data = {}
    for rid, data in zip(restaurant_ids, results):
        if data is None:
            continue
        # Data format: [f00-f09 (10 floats), latitude (1 float), longitude (1 float)]
        arr = np.frombuffer(data, dtype=np.float32)
        restaurant_data[rid] = {
            "features": arr[:10],  # First 10 are the features
            "latitude": float(arr[10]),
            "longitude": float(arr[11])
        }
    
    return restaurant_data


def calculate_k_ring(max_dist_meters: float) -> int:
    """
    Calculate optimal k_ring for H3 filtering based on max distance
    Resolution 7 hexagons have ~1.41km edge length
    """
    # Each k_ring adds ~1.41km radius coverage
    return max(1, int(np.ceil(max_dist_meters / 1410)))


def filter_candidates_by_h3(user_lat: float, user_lon: float, candidate_ids: List[int], max_dist_meters: float) -> List[int]:
    """
    Filter candidate restaurants by H3 proximity
    Only returns candidates that are in nearby H3 cells
    k_ring is calculated dynamically based on max_dist for optimal filtering
    """
    # Calculate optimal k_ring based on max distance
    k_ring = calculate_k_ring(max_dist_meters)
    
    # Get user's H3 cell and nearby cells
    user_h3 = h3.latlng_to_cell(user_lat, user_lon, H3_RESOLUTION)
    nearby_cells = h3.grid_disk(user_h3, k_ring)
    
    # Get all restaurant IDs in nearby cells
    nearby_restaurants = set()
    for cell in nearby_cells:
        if cell in h3_index:
            nearby_restaurants.update(h3_index[cell])
    
    # Efficient set intersection instead of list comprehension
    candidate_set = set(candidate_ids)
    filtered = list(nearby_restaurants & candidate_set)
    
    return filtered


def haversine_vectorized(user_lat, user_lon, rest_lats, rest_lons):
    """
    Vectorized haversine distance calculation in meters
    Processes all restaurants at once using NumPy
    """
    # Convert to radians
    user_lat_rad = np.radians(user_lat)
    user_lon_rad = np.radians(user_lon)
    rest_lats_rad = np.radians(rest_lats)
    rest_lons_rad = np.radians(rest_lons)
    
    # Haversine formula vectorized
    dlat = rest_lats_rad - user_lat_rad
    dlon = rest_lons_rad - user_lon_rad
    
    a = np.sin(dlat/2)**2 + np.cos(user_lat_rad) * np.cos(rest_lats_rad) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return c * 6371000  # Earth radius in meters


def filter_by_distance(
    user_lat: float,
    user_lon: float,
    restaurant_data: dict,
    max_dist: int
) -> dict:
    """
    Filter restaurants by distance using vectorized haversine.
    Returns dict of {restaurant_id: displacement_in_meters}
    """
    if not restaurant_data:
        return {}
    
    # Extract arrays for vectorized computation
    rids = list(restaurant_data.keys())
    lats = np.array([restaurant_data[rid]["latitude"] for rid in rids], dtype=np.float32)
    lons = np.array([restaurant_data[rid]["longitude"] for rid in rids], dtype=np.float32)
    
    # Vectorized distance calculation
    distances = haversine_vectorized(user_lat, user_lon, lats, lons)
    
    # Filter and build result dict
    filtered = {}
    for rid, dist in zip(rids, distances):
        if dist <= max_dist:
            filtered[rid] = float(dist)
    
    return filtered


@app.post("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: str, request: RecommendRequest, response: Response):
    """
    Generate restaurant recommendations
    
    - Retrieves user and restaurant features from Redis
    - Filters restaurants by maximum distance
    - Runs batch inference for click probability
    - Returns sorted recommendations
    """
    timings = {}
    total_start = time.perf_counter()
    
    try:
        # 1. Filter candidates by H3 spatial proximity (dynamic k_ring based on max_dist)
        t0 = time.perf_counter()
        h3_filtered_ids = filter_candidates_by_h3(
            request.latitude,
            request.longitude,
            request.candidate_restaurant_ids,
            request.max_dist
        )
        timings['h3_filter'] = (time.perf_counter() - t0) * 1000
        
        if not h3_filtered_ids:
            return RecommendResponse(restaurants=[])
        
        # 2. Get user features
        t0 = time.perf_counter()
        user_features = get_user_features(user_id)
        timings['user_features'] = (time.perf_counter() - t0) * 1000
        
        # 3. Get restaurant features in batch (only for H3-filtered candidates)
        t0 = time.perf_counter()
        restaurant_data = get_restaurant_features_batch(h3_filtered_ids)
        timings['restaurant_features'] = (time.perf_counter() - t0) * 1000
        
        if not restaurant_data:
            return RecommendResponse(restaurants=[])
        
        # 4. Filter by exact distance
        t0 = time.perf_counter()
        filtered_restaurants = filter_by_distance(
            request.latitude,
            request.longitude,
            restaurant_data,
            request.max_dist
        )
        timings['distance_filter'] = (time.perf_counter() - t0) * 1000
        
        if not filtered_restaurants:
            return RecommendResponse(restaurants=[])
        
        # 5. Prepare features for batch inference
        t0 = time.perf_counter()
        restaurant_ids = list(filtered_restaurants.keys())
        n_restaurants = len(restaurant_ids)
        
        # Stack features: [user_features (30) + restaurant_features (10)] per restaurant
        user_features_tiled = np.tile(user_features, (n_restaurants, 1))
        restaurant_features_stacked = np.vstack([
            restaurant_data[rid]["features"] for rid in restaurant_ids
        ])
        
        x = torch.tensor(
            np.hstack((user_features_tiled, restaurant_features_stacked)),
            dtype=torch.float32
        )
        timings['feature_prep'] = (time.perf_counter() - t0) * 1000
        
        # 6. Batch inference
        t0 = time.perf_counter()
        with torch.inference_mode():
            y_pred = torch.sigmoid(model(x)).numpy()
        timings['inference'] = (time.perf_counter() - t0) * 1000
        
        # 7. Build results
        t0 = time.perf_counter()
        results = [
            Restaurant(
                id=rid,
                score=float(score),
                displacement=filtered_restaurants[rid]
            )
            for rid, score in zip(restaurant_ids, y_pred)
        ]
        
        # 8. Sort by distance or score
        if request.sort_dist:
            results.sort(key=lambda r: r.displacement)
        else:
            results.sort(key=lambda r: r.score, reverse=True)
        
        # 9. Limit to requested size
        results = results[:request.size]
        timings['sort_response'] = (time.perf_counter() - t0) * 1000
        
        timings['total'] = (time.perf_counter() - total_start) * 1000
        
        # Add timing to response headers for debugging
        response.headers["X-Timing-Total"] = f"{timings['total']:.1f}ms"
        response.headers["X-Timing-H3-Filter"] = f"{timings['h3_filter']:.1f}ms"
        response.headers["X-Timing-User"] = f"{timings['user_features']:.1f}ms"
        response.headers["X-Timing-Restaurants"] = f"{timings['restaurant_features']:.1f}ms"
        response.headers["X-Timing-Distance"] = f"{timings['distance_filter']:.1f}ms"
        response.headers["X-Timing-Prep"] = f"{timings['feature_prep']:.1f}ms"
        response.headers["X-Timing-Inference"] = f"{timings['inference']:.1f}ms"
        response.headers["X-Timing-Sort"] = f"{timings['sort_response']:.1f}ms"
        response.headers["X-Candidates-Total"] = str(len(request.candidate_restaurant_ids))
        response.headers["X-Candidates-H3-Filtered"] = str(len(h3_filtered_ids))
        response.headers["X-Candidates-Distance-Filtered"] = str(n_restaurants)
        
        # Log timing breakdown
        logger.info(
            f"Request timing (ms): total={timings['total']:.1f} | "
            f"h3={timings['h3_filter']:.1f} | "
            f"user={timings['user_features']:.1f} | "
            f"restaurants={timings['restaurant_features']:.1f} | "
            f"distance={timings['distance_filter']:.1f} | "
            f"prep={timings['feature_prep']:.1f} | "
            f"inference={timings['inference']:.1f} | "
            f"sort={timings['sort_response']:.1f} | "
            f"candidates={len(request.candidate_restaurant_ids)} | "
            f"h3_filtered={len(h3_filtered_ids)} | "
            f"final={n_restaurants}"
        )
        
        return RecommendResponse(restaurants=results)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
