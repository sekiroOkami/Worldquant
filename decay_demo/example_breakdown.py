import numpy as np
import pandas as pd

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
weights = np.arange(1, decay_days+1)[::-1] / np.arange(1, decay_days+1).sum()
print(f"\nWeights for {decay_days}-day decay: {weights}")
print(f"  - Most recent (position 2): {weights[2]:.3f}")
print(f"  - Middle (position 1): {weights[1]:.3f}")
print(f"  - Oldest (position 0): {weights[0]:.3f}")

# Apply the rolling window
result = data.rolling(window=decay_days).apply(lambda x: np.dot(x, weights), raw=True)
print("\nResult after decay:")
print(result)

print("\n" + "-"*70)
print("MANUAL CALCULATION BREAKDOWN:")
print("-"*70)

# Show what happens in each window
for i in range(len(data)):
    window_data = data.iloc[max(0, i-decay_days+1):i+1]
    if len(window_data) == decay_days:
        print(f"\nDay {i} (value={data.iloc[i]}):")
        print(f"  Window: {window_data.values} (indices {data.index[max(0, i-decay_days+1)]} to {data.index[i]})")
        print(f"  Calculation: {window_data.values[0]:.1f}*{weights[0]:.3f} + {window_data.values[1]:.1f}*{weights[1]:.3f} + {window_data.values[2]:.1f}*{weights[2]:.3f}")
        manual_result = np.dot(window_data.values, weights)
        print(f"  Result: {manual_result:.2f}")
    else:
        print(f"\nDay {i} (value={data.iloc[i]}): NaN (not enough data yet)")


print("\n" + "="*70)
print("EXAMPLE 2: What does 'raw=True' do?")
print("="*70)

print("\nWithout raw=True, lambda receives a pandas Series:")
data.rolling(window=3).apply(lambda x: print(f"  Type: {type(x)}") or 0)

print("\nWith raw=True, lambda receives a numpy array (FASTER):")
data.rolling(window=3).apply(lambda x: print(f"  Type: {type(x)}") or 0, raw=True)


print("\n" + "="*70)
print("EXAMPLE 3: Realistic stock price example")
print("="*70)

# Simulate a stock price that's trending up with some noise
np.random.seed(42)
dates = pd.date_range('2024-01-01', periods=10)
prices = pd.Series(100 + np.arange(10)*2 + np.random.randn(10)*3, index=dates)
print("\nStock Prices:")
print(prices)

decay_days = 5
weights_5d = np.arange(1, decay_days+1)[::-1] / np.arange(1, decay_days+1).sum()
smoothed = prices.rolling(window=decay_days).apply(lambda x: np.dot(x, weights_5d), raw=True)

print(f"\nAfter {decay_days}-day linear decay smoothing:")
print(smoothed)

print("\n" + "="*70)
print("EXAMPLE 4: Understanding np.dot() in the lambda")
print("="*70)

sample_window = np.array([10, 20, 30])
sample_weights = np.array([0.5, 0.333, 0.167])

print(f"\nWindow values: {sample_window}")
print(f"Weights: {sample_weights}")
print(f"\nnp.dot(window, weights) computes:")
print(f"  = {sample_window[0]} * {sample_weights[0]:.3f} + {sample_window[1]} * {sample_weights[1]:.3f} + {sample_window[2]} * {sample_weights[2]:.3f}")
print(f"  = {sample_window[0] * sample_weights[0]:.2f} + {sample_window[1] * sample_weights[1]:.2f} + {sample_window[2] * sample_weights[2]:.2f}")
print(f"  = {np.dot(sample_window, sample_weights):.2f}")

print("\nThis is a WEIGHTED AVERAGE where recent values matter more!")
print("="*70)