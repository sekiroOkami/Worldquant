import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ============================================================================
# UNDERSTANDING: series.rolling(window=decay_days).apply(lambda x: np.dot(x, weights), raw=True)
# ============================================================================

print("="*70)
print("EXAMPLE 1: Simple 3-day decay on a small dataset")
print("="*70)

# Create a simple time series
data = pd.Series([10, 20, 30, 40, 50], index=pd.date_range('2024-01-01', periods=5))
print("\nOriginal Data:")
print(data)

# Set decay days
decay_days = 3
weights = np.arange(1, decay_days+1)[::-1]/np.arange(1, decay_days+1).sum()
print(f"\nWeights for {decay_days}-day decay: {weights}")
print(f"  - Most recent (position 2): {weights[2]:.3f}")
print(f"  - Middle (position 1): {weights[1]:.3f}")
print(f"  - Oldest (position 0): {weights[0]:.3f}")

result = data.rolling(window=decay_days).apply(lambda x: np.dot(x, weights), raw=True)
print("\nResult after decay:")
print(result)

print("\n" + "-"*70)
print("MANUAL CALCULATION BREAKDOWN:")
print("-"*70)

for i in range(len(data)):
    window_data = data.iloc[max(0, i-decay_days+1): i+1]
    if len(window_data) == decay_days:
        print(f"\nDay {i} (value={data.iloc[i]}):")
        print(f"  Window: {window_data.values} (indices {data.index[max(0, i-decay_days+1)]} to {data.index[i]})")
        print(f"  Calculation: {window_data.values[0]:.1f}*{weights[0]:.3f} + {window_data.values[1]:.1f}*{weights[1]:.3f} + {window_data.values[2]:.1f}*{weights[2]:.3f}")
        manual_result = np.dot(window_data.values, weights)
        print(f"  Result: {manual_result:.2f}")
    else:
        print(f"\nDay {i} (value={data.iloc[i]}): NaN (not enough data yet)")