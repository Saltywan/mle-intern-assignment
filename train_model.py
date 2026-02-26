# train_model.py - BF16 Mixed Precision Version
import gc
import time
import psutil
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from pathlib import Path
import glob

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 1280
EPOCHS = 5
INPUT_DIM = 30 + 10  # user + restaurant features
torch.manual_seed(42)
# torch.set_num_threads(4)

# DO NOT EDIT MODEL ARCHITECTURE
class RankNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.model(x).squeeze(-1)
    
def load_data():
    process = psutil.Process(os.getpid())
    
    print("Loading Data...")
    user_df = pd.read_parquet(DATA_DIR / "user_features.parquet", columns=["f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09",
                                                                         "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19",
                                                                         "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f27", "f28", "f29"])
    u_feats = torch.from_numpy(user_df.astype(np.float32).values).contiguous()
    del user_df
    gc.collect()
    
    mem_after_users = process.memory_info().rss / 1024 / 1024
    print(f"  After loading user features: {mem_after_users:.0f}MB")
    
    item_df = pd.read_parquet(DATA_DIR / "restaurant_features.parquet", columns=["f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09"])
    i_feats = torch.from_numpy(item_df.astype(np.float32).values).contiguous()
    del item_df
    gc.collect()
    
    mem_after_items = process.memory_info().rss / 1024 / 1024
    print(f"  After loading item features: {mem_after_items:.0f}MB")
    
    files = sorted(glob.glob(str(DATA_DIR / "train" / "*.parquet")))
    
    u_ids_list, i_ids_list, lbls_list = [], [], []
    for f in files:
        df = pd.read_parquet(f, columns=["user_id", "restaurant_id", "click"])
        u_ids_list.append(df["user_id"].values)
        i_ids_list.append(df["restaurant_id"].values)
        lbls_list.append(df["click"].values)
        
    u_ids = np.concatenate(u_ids_list)
    i_ids = np.concatenate(i_ids_list)
    lbls = np.concatenate(lbls_list)
    
    del u_ids_list, i_ids_list, lbls_list
    gc.collect()
    
    mem_after_interactions = process.memory_info().rss / 1024 / 1024
    print(f"  After loading interactions: {mem_after_interactions:.0f}MB")
    
    mask = (u_ids < len(u_feats)) & (i_ids < len(i_feats))
    
    u_idx = torch.from_numpy(u_ids[mask])
    i_idx = torch.from_numpy(i_ids[mask])
    labels = torch.from_numpy(lbls[mask]).to(torch.float32)
    
    del u_ids, i_ids, lbls
    gc.collect()
    
    mem_final = process.memory_info().rss / 1024 / 1024
    print(f"  Final memory after cleanup: {mem_final:.0f}MB ({mem_final/1024:.2f}GB)")
    print(f"Data Loaded: {len(labels)} samples")
    return u_feats, i_feats, u_idx, i_idx, labels

def train():
    u_feats, i_feats, u_idx, i_idx, labels = load_data()
    num_samples = len(labels)
    process = psutil.Process(os.getpid())
    
    print(f"Using BF16 mixed precision training")
    
    # 1. Instantiate Model (Weights stay in FP32)
    model = RankNet(INPUT_DIM)
    
    # 2. Compile Model for faster Training
    # 'reduce-overhead' is good for small models/CPU; 'default' or 'max-autotune' also work
    # print("Compiling model (this may take a moment on the first step)...")
    # compiled_model = torch.compile(model, mode="reduce-overhead")
    compiled_model = model
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-8, fused=True)
    
    indices = torch.arange(0, num_samples, BATCH_SIZE)
    
    peak_memory_mb = 0
    peak_cpu_percent = 0
    process.cpu_percent()

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train() # Set mode on the underlying model
        
        for start in indices:
            end = min(start + BATCH_SIZE, num_samples)
            
            b_u = u_idx[start:end]
            b_i = i_idx[start:end]
            b_y = labels[start:end]
            
            # Feature lookups happen in FP32
            batch_u = u_feats[b_u]
            batch_i = i_feats[b_i]
            x = torch.cat([batch_u, batch_i], dim=1)
            
            optimizer.zero_grad()
            
            # 3. Mixed Precision Context
            # Automatic casting to BF16 for ops that benefit from it
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                output = model(x)
                loss = criterion(output, b_y)
            
            loss.backward()
            optimizer.step()
        
        elapsed = time.time() - start_time
        
        # Telemetry
        mem_info = process.memory_info()
        memory_mb = mem_info.rss / 1024 / 1024
        cpu_percent = process.cpu_percent()
        peak_memory_mb = max(peak_memory_mb, memory_mb)
        peak_cpu_percent = max(peak_cpu_percent, cpu_percent)
        
        print(f"Epoch {epoch + 1}/{EPOCHS} completed in {elapsed:.3f}s | Mem: {memory_mb:.0f}MB | CPU: {cpu_percent:.1f}%")
    
    print(f"\nPeak Memory: {peak_memory_mb:.0f}MB")
    print(f"Peak CPU: {peak_cpu_percent:.1f}%")

    # Option 1: Standard PyTorch Weights (Recommended)
    torch.save(model.state_dict(), MODEL_DIR / "model.pth")
    print("Saved weights to model/model.pth")

    # Option 2: Standard JIT Script (If you need a single portable file)
    # This won't bake in BF16, but it works reliably.
    scripted_model = torch.jit.script(model)
    scripted_model.save(MODEL_DIR / "model2.pt")
    print("Saved JIT model to model/model2.pt")


if __name__ == "__main__":
    train()