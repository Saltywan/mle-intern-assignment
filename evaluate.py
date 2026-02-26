# evaluate.py
import gc
import numpy as np
import torch
import pandas as pd
from pathlib import Path
import glob
from tqdm import tqdm

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
BATCH_SIZE = 2048  # Can use larger batch for inference
INPUT_DIM = 30 + 10

def load_test_data():
    print("Loading Test Data...")
    # Load feature tables
    user_df = pd.read_parquet(DATA_DIR / "user_features.parquet", columns=["f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09",
                                                                     "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19",
                                                                     "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f27", "f28", "f29"])
    u_feats = torch.from_numpy(user_df.astype(np.float32).values).contiguous()
    del user_df
    gc.collect()
    
    item_df = pd.read_parquet(DATA_DIR / "restaurant_features.parquet", columns=["f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08", "f09"])
    i_feats = torch.from_numpy(item_df.astype(np.float32).values).contiguous()
    del item_df
    gc.collect()
    
    # Load test interactions
    files = sorted(glob.glob(str(DATA_DIR / "test" / "*.parquet")))
    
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
    
    # Filter out-of-bounds
    mask = (u_ids < len(u_feats)) & (i_ids < len(i_feats))
    
    u_idx = torch.from_numpy(u_ids[mask])
    i_idx = torch.from_numpy(i_ids[mask])
    labels = torch.from_numpy(lbls[mask]).to(torch.float32)
    
    del u_ids, i_ids, lbls
    gc.collect()
    
    print(f"Test Data Loaded: {len(labels)} samples")
    return u_feats, i_feats, u_idx, i_idx, labels


def evaluate():
    # Load test data
    u_feats, i_feats, u_idx, i_idx, labels = load_test_data()
    num_samples = len(labels)
    
    # Load model
    print("Loading model...")
    model = torch.jit.load(MODEL_DIR / "model2.pt")
    model.eval()
    
    # Evaluate in batches
    total_correct = 0
    total_samples = 0
    
    indices = torch.arange(0, num_samples, BATCH_SIZE)
    
    with torch.no_grad():
        pbar = tqdm(indices, desc="Evaluating")
        for start in pbar:
            end = min(start + BATCH_SIZE, num_samples)
            
            b_u = u_idx[start:end]
            b_i = i_idx[start:end]
            b_y = labels[start:end]
            
            batch_u = u_feats[b_u]
            batch_i = i_feats[b_i]
            x = torch.cat([batch_u, batch_i], dim=1)
            
            # Forward pass
            output = model(x)
            preds = (output > 0).float()
            correct = (preds == b_y).sum().item()
            
            total_correct += correct
            total_samples += b_y.size(0)
            
            pbar.set_postfix(acc=f"{total_correct/total_samples:.4f}")
    
    accuracy = total_correct / total_samples
    print(f"\nTest Accuracy: {accuracy:.4f}")
    return accuracy


if __name__ == "__main__":
    evaluate()
