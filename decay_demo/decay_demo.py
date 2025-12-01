from hmac import digest_size

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def ts_decay_linear(series: pd.Series, decay_days:int):
    """
    Replicates BRAIN's ts_decay_linear operator.

    Weights: [decay_days, decay_days-1, ...., 2, 1]
    Most recent day gets highest weight.

    :param series: Your raw alpha signal
    :param decay_days: How many days to decay your signal
    :return: Smoothed Alpha Signal
    """
    weights = np.arange(1, decay_days+1) # [1, 2, 3, .... , d]
    weights = weights[::-1] # Reverse to [d, d-1, .... ,1] (recent = highest)
    weights = weights/weights.sum() #Normalize

    return series.rolling(window=decay_days).apply(lambda x : np.dot(x, weights), raw=True)


def ts_decay_exp(series: pd.Series, halflife: int) -> pd.Series:
    """
    Exponential decay - alternative to linear.

    More aggressive weighting toward recent values.
    Halflife = days until weight drops to 50%
    :param series:
    :param halflife:
    :return:
    """
    return series.ewm(halflife=halflife).mean()

def demonstrate_decay_effect():
    """
        Create synthetic alpha signal and show how decay transforms it.
        """
    np.random.seed(42)

    # simulate 100 days of raw alpha signal
    # Real signal + noise
    days = 100
    true_signal = np.sin(np.linspace(0, 4 * np.pi, days)) * 0.5 # Underlying pattern
    noise = np.random.normal(0, 1, days) # Daily noise
    raw_alpha = true_signal + noise

    df = pd.DataFrame({
        'day': range(days),
        'true_signal': true_signal,
        'raw_alpha':raw_alpha
    })

    # Apply different decay values
    df['decay_1'] = df['raw_alpha'] # No decay (just today)
    df['decay_3'] = ts_decay_linear(df['raw_alpha'], 3)
    df['decay_5'] = ts_decay_linear(df['raw_alpha'], 5)
    df['decay_10'] = ts_decay_linear(df['raw_alpha'], 10)
    df['decay_20'] = ts_decay_linear(df['raw_alpha'], 20)
    
    # plot
    fig, axes = plt.subplots(2, 1, figsize=(14,16))
    
    # Top plot: Raw vs Decayed signals
    ax1 = axes[0]
    ax1.plot(df['day'], df['raw_alpha'], alpha=0.4, label='Raw Alpha(noisy)', linewidth=1)
    ax1.plot(df['day'], df['decay_5'], label='Decay=5', linewidth=2)
    ax1.plot(df['day'], df['decay_10'], label='Decay=10', linewidth=2)
    ax1.plot(df['day'], df['decay_20'], label='Decay=20', linewidth=2)
    ax1.plot(df['day'], df['true_signal'], '--',color='black',  label='True Signal', linewidth=1)
    ax1.set_title('Effect of Decay', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Day')
    ax1.set_ylabel('Alpha')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bottom plot: Turnover comparison
    ax2=axes[1]
    for col, label in [('decay_1', 'No Decay'), ('decay_5', 'Decay=5'),
                        ('decay_10', 'Decay=10'), ('decay_20', 'Decay=20')]:
        daily_change = df[col].diff().abs()
        ax2.plot(df['day'], daily_change, label=f'{label}(avg change: {daily_change.mean():.3f}')

    ax2.set_title('Daily Signal Change (Proxy for Turnover)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Day')
    ax2.set_ylabel('Absolute Daily Change')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('outputs/decay_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()

    return df

# ============================================================================
# PART 3: PRACTICAL ALPHA EXAMPLE
# ============================================================================
def practical_alpha_example():
    """
        Real-world example: Momentum alpha with decay.

        Hypothesis: Stocks with high recent returns continue to outperform.
        Problem: Raw momentum is noisy. Decay smooths it.
    """
    np.random.seed(42)

    # simulate 5 stocks over 60 days
    n_stocks = 5
    n_days = 60
    stock_names =['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META']

    # Generate fake daily returns
    returns = pd.DataFrame(
        np.random.normal(0.001, 0.02, (n_days, n_stocks)),
        columns=stock_names
    )

    # Calculate raw momentum signal (5-day return)
    raw_momentum = returns.rolling(5).sum()

    print("=" * 70)
    print("PRACTICAL EXAMPLE: MOMENTUM ALPHA WITH DECAY")
    print("=" * 70)

    print("\n1. RAW MOMENTUM SIGNAL (last 10 days):")
    print(raw_momentum.tail(10).round(4))

    # Apply decay
    decayed_momentum = raw_momentum.apply(lambda col: ts_decay_linear(col, decay_days=5))

    print("\n2. DECAYED MOMENTUM (decay=5, last 10 days):")
    print(decayed_momentum.tail(10).round(4))

    # show the ranking difference
    print("\n3. RANKING COMPARISON (Day 59):")
    day_59_raw = raw_momentum.iloc[-1].sort_values(ascending=False)
    day_59_decayed = decayed_momentum.iloc[-1].sort_values(ascending=False)

    comparison = pd.DataFrame({
        'Raw_Rank': range(1, n_stocks+1),
        'Raw_Value': day_59_raw.values,
        'Decay_Rank':[list(day_59_decayed.index).index(s) + 1 for s in day_59_raw.index],
        'Decay_Value': [day_59_decayed[s] for s in day_59_raw.index]
    }, index=day_59_raw.index)


    print(comparison.round(4))

    # Turnover analysis
    print("\n4. TURNOVER ANALYSIS:")
    raw_turnover = raw_momentum.diff().abs().mean().mean()
    decayed_turnover = decayed_momentum.diff().abs().mean().mean()

    print(f"   Average daily signal change (Raw):     {raw_turnover:.4f}")
    print(f"   Average daily signal change (Decayed): {decayed_turnover:.4f}")
    print(f"   Turnover reduction:                    {(1 - decayed_turnover / raw_turnover) * 100:.1f}%")

    return raw_momentum, decayed_momentum

# ============================================================================
# PART 4: HOW TO CHOOSE DECAY VALUE
# =

def decay_selection_guide():
    """
        Print guidelines for choosing decay parameter.
        """
    guide = """
    ================================================================================
    HOW TO CHOOSE DECAY VALUE FOR BRAIN
    ================================================================================

    GENERAL RULES:
    --------------
    • decay=1-3:   Very responsive. Use for high-frequency signals, 
                   news-based alphas, or when you WANT high turnover.

    • decay=5-10:  Balanced. Good starting point for most alphas.
                   Reduces noise while staying responsive.

    • decay=10-20: Smooth signals. Use for slow-moving factors like 
                   value, quality, or fundamental-based alphas.

    • decay=20+:   Very slow. Only for long-term signals. Risk: may 
                   miss short-term opportunities.

    TUNING STRATEGY:
    ----------------
    1. Start with decay=5
    2. Check your alpha's turnover in BRAIN simulation
    3. If turnover > 70%: increase decay (try 8, 10, 12)
    4. If Sharpe drops with higher decay: signal is fast-moving, use lower decay
    5. If Sharpe improves with higher decay: signal benefits from smoothing

    BRAIN-SPECIFIC TIPS:
    --------------------
    • BRAIN penalizes high turnover (transaction costs)
    • Decay is often the difference between a passing and failing alpha
    • Combine with ts_rank() or zscore() AFTER decay for cleaner signals

    COMMON PATTERNS:
    ----------------
    1. Price-based alphas (momentum, mean reversion):
       → decay=5-10

    2. Fundamental alphas (value, quality):
       → decay=10-20

    3. Volume/liquidity alphas:
       → decay=3-7

    4. Sentiment/news alphas:
       → decay=1-5 (signals decay quickly in reality)

    FORMULA IN BRAIN EXPRESSION LANGUAGE:
    --------------------------------------
    ts_decay_linear(your_signal, decay_days)

    EXAMPLE:
    ts_decay_linear(ts_delta(close, 5) / ts_delta(close, 20), 10)
        → Momentum signal with 10-day decay
    ================================================================================
    """
    print(guide)

# ============================================================================
# PART 5: BRAIN EXPRESSION EXAMPLES
# ============================================================================

def brain_expression_examples():
    """
    Show equivalent BRAIN expressions.
    """
    examples = """
================================================================================
BRAIN EXPRESSION EXAMPLES WITH DECAY
================================================================================

EXAMPLE 1: Simple Momentum with Decay
--------------------------------------
Python concept:
    raw = (close - close.shift(10)) / close.shift(10)  # 10-day return
    alpha = ts_decay_linear(raw, 5)

BRAIN expression:
    ts_decay_linear(ts_delta(close, 10) / delay(close, 10), 5)


EXAMPLE 2: Volume Surprise with Decay
--------------------------------------
Python concept:
    vol_ratio = volume / volume.rolling(20).mean()
    alpha = ts_decay_linear(vol_ratio, 3)

BRAIN expression:
    ts_decay_linear(volume / ts_mean(volume, 20), 3)


EXAMPLE 3: Mean Reversion with Decay
--------------------------------------
Python concept:
    z_score = (close - close.rolling(20).mean()) / close.rolling(20).std()
    raw_alpha = -z_score  # Bet on reversion (negative = buy oversold)
    alpha = ts_decay_linear(raw_alpha, 7)

BRAIN expression:
    ts_decay_linear(-ts_zscore(close, 20), 7)


EXAMPLE 4: Combining Multiple Signals with Decay
-------------------------------------------------
Python concept:
    momentum = ts_decay_linear(returns_5d, 5)
    value = ts_decay_linear(book_to_price, 15)
    alpha = 0.5 * momentum + 0.5 * value

BRAIN expression:
    0.5 * ts_decay_linear(ts_delta(close, 5)/delay(close, 5), 5) + 
    0.5 * ts_decay_linear(book_value / close, 15)


KEY OPERATORS TO KNOW:
----------------------
• ts_decay_linear(x, d)  → Linear decay over d days
• ts_decay_exp(x, d)     → Exponential decay (faster drop-off)
• delay(x, d)            → Value d days ago
• ts_delta(x, d)         → x - delay(x, d)
• ts_mean(x, d)          → Rolling mean over d days
• ts_zscore(x, d)        → Rolling z-score over d days
• ts_rank(x, d)          → Percentile rank over d days

================================================================================
"""
    print(examples)