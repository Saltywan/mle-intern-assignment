"""
Load user and restaurant features from parquet files into Redis
Optimized for fast lookups during inference
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import redis
from tqdm import tqdm


def load_data_to_redis(data_dir: Path, redis_host: str = "localhost", redis_port: int = 6379):
    """
    Load user and restaurant features into Redis
    
    Storage format:
    - user:{user_id} -> bytes of float32 array (30 features)
    - restaurant:{restaurant_id} -> bytes of float32 array (10 features + lat + lon)
    """
    # Connect to Redis
    r = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
    BATCH_SIZE = 10000
    
    # ---------------------------------------------------------
    # 1. OPTIMIZED USER LOADING
    # ---------------------------------------------------------
    print("Loading user features...")
    user_df = pd.read_parquet(data_dir / "user_features.parquet")
    
    # Pre-convert to numpy for speed (Standard iterrows is too slow)
    user_ids = user_df["user_id"].values.astype(int)
    # Drop user_id col, keep only features f00-f29
    # Ensure float32 and contiguous memory for tobytes()
    user_features = user_df.drop(columns=["user_id"]).to_numpy(dtype=np.float32)
    
    pipe = r.pipeline(transaction=False)
    for i, (uid, feats) in tqdm(enumerate(zip(user_ids, user_features)), total=len(user_ids), desc="Users"):
        pipe.set(f"user:{uid}", feats.tobytes())
        
        # Batch execute to save memory
        if (i + 1) % BATCH_SIZE == 0:
            pipe.execute()
    pipe.execute() # Final batch
    print(f"Loaded {len(user_df)} users")
    
    # Clean up to free memory
    del user_df, user_ids, user_features
    
    # ---------------------------------------------------------
    # 2. OPTIMIZED RESTAURANT LOADING
    # ---------------------------------------------------------
    print("\nLoading restaurant features...")
    restaurant_df = pd.read_parquet(data_dir / "restaurant_features.parquet")
    
    rest_ids = restaurant_df["restaurant_id"].values.astype(int)
    
    # Vectorized construction of the payload: [features (10), lat (1), lon (1)]
    feature_cols = [f"f{i:02d}" for i in range(10)]
    dataset = np.hstack([
        restaurant_df[feature_cols].values,
        restaurant_df[["latitude", "longitude"]].values
    ]).astype(np.float32)
    
    pipe = r.pipeline(transaction=False)
    for i, (rid, data) in tqdm(enumerate(zip(rest_ids, dataset)), total=len(rest_ids), desc="Restaurants"):
        pipe.set(f"restaurant:{rid}", data.tobytes())
        
        if (i + 1) % BATCH_SIZE == 0:
            pipe.execute()
    pipe.execute() # Final batch
    print(f"Loaded {len(restaurant_df)} restaurants")
    
    # Verify
    print("\nVerifying data...")
    user_count = len(r.keys("user:*"))
    restaurant_count = len(r.keys("restaurant:*"))
    print(f"Total keys in Redis: {user_count + restaurant_count}")
    print(f"  - Users: {user_count}")
    print(f"  - Restaurants: {restaurant_count}")
    
    # Test sample retrieval
    sample_user_key = r.keys("user:*")[0]
    sample_data = r.get(sample_user_key)
    sample_array = np.frombuffer(sample_data, dtype=np.float32)
    print(f"\nSample user data shape: {sample_array.shape} (expected: 30)")
    
    sample_rest_key = r.keys("restaurant:*")[0]
    sample_data = r.get(sample_rest_key)
    sample_array = np.frombuffer(sample_data, dtype=np.float32)
    print(f"Sample restaurant data shape: {sample_array.shape} (expected: 12 [10 features + lat + lon])")


if __name__ == "__main__":
    import os
    
    data_dir = Path("data")
    if len(sys.argv) > 1:
        data_dir = Path(sys.argv[1])
    
    # Use environment variables if available (for Docker), otherwise localhost
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    
    if not data_dir.exists():
        print(f"Error: Data directory {data_dir} not found")
        sys.exit(1)
    
    print(f"Loading data from: {data_dir}")
    print(f"Redis: {redis_host}:{redis_port}\n")
    
    load_data_to_redis(data_dir, redis_host, redis_port)
    print("\n✓ Data loading complete!")
