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



