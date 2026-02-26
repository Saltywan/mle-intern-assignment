"""
Request Profiling Tool
Sends test requests and collects detailed timing breakdowns
"""
import requests
import pandas as pd
import numpy as np
import time
from pathlib import Path
from collections import defaultdict

# Load test requests
print("Loading test requests...")
data_dir = Path("../../data")
if not data_dir.exists():
    data_dir = Path("../data")

df = pd.read_parquet(data_dir / "requests.parquet")

# Sample diverse requests
sample_size = 100
sample_df = df.sample(sample_size, random_state=42)

API_URL = "http://localhost:8000"

print(f"\n{'=' * 80}")
print(f"REQUEST PROFILING - {sample_size} REQUESTS")
print(f"{'=' * 80}\n")

results = []

for idx, (_, req) in enumerate(sample_df.iterrows()):
    user_id = int(req['user_id'])
    payload = {
        'candidate_restaurant_ids': req['candidate_restaurant_ids'][:1000].tolist(),
        'latitude': float(req['latitude']),
        'longitude': float(req['longitude']),
        'size': int(req['size']),
        'max_dist': int(req['max_dist']),
        'sort_dist': bool(req['sort_dist'])
    }
    
    # Send request
    start = time.perf_counter()
    try:
        response = requests.post(f"{API_URL}/recommend/{user_id}", json=payload, timeout=5)
        end = time.perf_counter()
        
        if response.status_code == 200:
            # Extract timing headers
            headers = response.headers
            
            # Helper to parse timing values (remove 'ms' suffix)
            def parse_timing(value):
                if isinstance(value, str):
                    return float(value.replace('ms', '').strip())
                return float(value)
            
            result = {
                'user_id': user_id,
                'max_dist': req['max_dist'],
                'total_time': (end - start) * 1000,  # ms
                'h3_filter': parse_timing(headers.get('X-Timing-H3-Filter', 0)),
                'user_fetch': parse_timing(headers.get('X-Timing-User', 0)),
                'restaurant_fetch': parse_timing(headers.get('X-Timing-Restaurants', 0)),
                'distance_calc': parse_timing(headers.get('X-Timing-Distance', 0)),
                'prep_tensors': parse_timing(headers.get('X-Timing-Prep', 0)),
                'inference': parse_timing(headers.get('X-Timing-Inference', 0)),
                'sort': parse_timing(headers.get('X-Timing-Sort', 0)),
                'candidates_total': int(headers.get('X-Candidates-Total', 0)),
                'candidates_h3': int(headers.get('X-Candidates-H3-Filtered', 0)),
                'candidates_final': int(headers.get('X-Candidates-Distance-Filtered', 0)),
                'status': 'success'
            }
            results.append(result)
            
            if (idx + 1) % 20 == 0:
                print(f"Progress: {idx + 1}/{sample_size} requests...")
        else:
            print(f"Error: Request {idx + 1} returned status {response.status_code}")
    except Exception as e:
        print(f"Error: Request {idx + 1} failed - {str(e)}")

print(f"\nCompleted {len(results)}/{sample_size} requests successfully\n")

# Convert to DataFrame
df_results = pd.DataFrame(results)

# Calculate statistics
print(f"{'=' * 80}")
print("TIMING BREAKDOWN (milliseconds)")
print(f"{'=' * 80}\n")

timing_cols = ['h3_filter', 'user_fetch', 'restaurant_fetch', 'distance_calc', 
               'prep_tensors', 'inference', 'sort', 'total_time']

print(f"{'Stage':<20} {'Mean':>8} {'Median':>8} {'p95':>8} {'p99':>8} {'Max':>8}")
print("-" * 80)

for col in timing_cols:
    if col in df_results.columns:
        mean = df_results[col].mean()
        median = df_results[col].median()
        p95 = df_results[col].quantile(0.95)
        p99 = df_results[col].quantile(0.99)
        max_val = df_results[col].max()
        print(f"{col:<20} {mean:>8.2f} {median:>8.2f} {p95:>8.2f} {p99:>8.2f} {max_val:>8.2f}")

# Percentage breakdown
print(f"\n{'=' * 80}")
print("TIMING PERCENTAGE BREAKDOWN (% of total)")
print(f"{'=' * 80}\n")

internal_timing_cols = ['h3_filter', 'user_fetch', 'restaurant_fetch', 'distance_calc', 
                        'prep_tensors', 'inference', 'sort']

for col in internal_timing_cols:
    if col in df_results.columns:
        pct = (df_results[col].sum() / df_results[internal_timing_cols].sum(axis=1).sum()) * 100
        print(f"{col:<20} {pct:>6.1f}%")

# Candidate filtering analysis
print(f"\n{'=' * 80}")
print("CANDIDATE FILTERING EFFECTIVENESS")
print(f"{'=' * 80}\n")

print(f"{'Metric':<30} {'Mean':>10} {'Median':>10} {'p95':>10}")
print("-" * 80)

filter_cols = ['candidates_total', 'candidates_h3', 'candidates_final']
for col in filter_cols:
    if col in df_results.columns:
        mean = df_results[col].mean()
        median = df_results[col].median()
        p95 = df_results[col].quantile(0.95)
        print(f"{col:<30} {mean:>10.1f} {median:>10.1f} {p95:>10.1f}")

# Calculate reduction percentages
h3_reduction = (1 - df_results['candidates_h3'].mean() / df_results['candidates_total'].mean()) * 100
final_reduction = (1 - df_results['candidates_final'].mean() / df_results['candidates_total'].mean()) * 100

print(f"\nH3 Filtering:      {h3_reduction:.1f}% reduction")
print(f"Distance Filtering: {final_reduction:.1f}% total reduction")

# Correlation analysis
print(f"\n{'=' * 80}")
print("LATENCY CORRELATION ANALYSIS")
print(f"{'=' * 80}\n")

print("What factors most impact total latency?\n")

correlations = {}
for col in ['max_dist', 'candidates_h3', 'candidates_final', 'h3_filter', 'restaurant_fetch', 'inference']:
    if col in df_results.columns:
        corr = df_results[col].corr(df_results['total_time'])
        correlations[col] = corr

# Sort by absolute correlation
sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)

print(f"{'Factor':<25} {'Correlation':>12} {'Impact':>10}")
print("-" * 80)
for factor, corr in sorted_corr:
    impact = "Strong" if abs(corr) > 0.6 else "Moderate" if abs(corr) > 0.3 else "Weak"
    print(f"{factor:<25} {corr:>12.3f} {impact:>10}")

# Identify slow requests
print(f"\n{'=' * 80}")
print("SLOW REQUEST ANALYSIS (Top 10)")
print(f"{'=' * 80}\n")

slow_requests = df_results.nlargest(10, 'total_time')

print(f"{'User ID':>10} {'Total':>8} {'Inference':>10} {'H3 Filter':>10} {'Redis':>8} {'H3 Cand':>8} {'Final':>8}")
print("-" * 80)

for _, row in slow_requests.iterrows():
    print(f"{row['user_id']:>10} {row['total_time']:>8.1f} {row['inference']:>10.1f} "
          f"{row['h3_filter']:>10.1f} {row['restaurant_fetch']:>8.1f} "
          f"{row['candidates_h3']:>8.0f} {row['candidates_final']:>8.0f}")

# Fast requests
print(f"\n{'=' * 80}")
print("FAST REQUEST ANALYSIS (Top 10)")
print(f"{'=' * 80}\n")

fast_requests = df_results.nsmallest(10, 'total_time')

print(f"{'User ID':>10} {'Total':>8} {'Inference':>10} {'H3 Filter':>10} {'Redis':>8} {'H3 Cand':>8} {'Final':>8}")
print("-" * 80)

for _, row in fast_requests.iterrows():
    print(f"{row['user_id']:>10} {row['total_time']:>8.1f} {row['inference']:>10.1f} "
          f"{row['h3_filter']:>10.1f} {row['restaurant_fetch']:>8.1f} "
          f"{row['candidates_h3']:>8.0f} {row['candidates_final']:>8.0f}")

# Summary insights
print(f"\n{'=' * 80}")
print("KEY INSIGHTS")
print(f"{'=' * 80}\n")

bottleneck = max([(col, df_results[col].mean()) for col in internal_timing_cols], key=lambda x: x[1])
print(f"1. Primary bottleneck: {bottleneck[0]} ({bottleneck[1]:.1f}ms avg, "
      f"{(bottleneck[1] / df_results[internal_timing_cols].sum(axis=1).mean()) * 100:.1f}% of total)")

fastest_stage = min([(col, df_results[col].mean()) for col in internal_timing_cols], key=lambda x: x[1])
print(f"2. Fastest stage: {fastest_stage[0]} ({fastest_stage[1]:.3f}ms avg)")

variance = df_results['total_time'].std() / df_results['total_time'].mean()
print(f"3. Latency variance: {variance:.2%} (CV = std/mean)")

if variance > 0.5:
    print("   High variance - request complexity varies significantly")
elif variance > 0.2:
    print("   Moderate variance - some variation in request complexity")
else:
    print("   Low variance - consistent performance across requests")

# Network overhead
network_overhead = df_results['total_time'].mean() - df_results[internal_timing_cols].sum(axis=1).mean()
if network_overhead > 1:
    print(f"4. Network/overhead: {network_overhead:.1f}ms (~{(network_overhead / df_results['total_time'].mean()) * 100:.1f}% of total)")
else:
    print(f"4. Network/overhead: Negligible (<1ms)")

print(f"\n5. H3 filtering effectiveness: {h3_reduction:.1f}% reduction "
      f"({df_results['candidates_total'].mean():.0f} → {df_results['candidates_h3'].mean():.0f} candidates)")

# Save detailed results
output_file = 'profiling_results.csv'
df_results.to_csv(output_file, index=False)
print(f"\n✓ Detailed results saved to: {output_file}")

print(f"\n{'=' * 80}")
print("PROFILING COMPLETE")
print(f"{'=' * 80}")
