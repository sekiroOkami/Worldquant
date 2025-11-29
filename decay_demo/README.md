"""
================================================================================
DECAY IN ALPHA SIGNALS - COMPREHENSIVE DEMONSTRATION
================================================================================

WHAT IS DECAY?
--------------
Decay controls how much weight you give to PAST values of your signal vs TODAY's value.

The problem decay solves:
- Raw signals are noisy day-to-day
- You don't want to trade on every tiny fluctuation (high turnover = high costs)
- But you also don't want stale signals that miss new information

Decay = smoothing mechanism that balances responsiveness vs stability

BRAIN use this formula for linear decay:
    decayed_signal = (d * today + (d-1)) * yesterday + (d-2) * day_before + .... + 1 * oldest)/ sum(weights)

Where d = decay parameter (number of days to look back)

Think of it like:
- decay=1: only use today's signal(most responsive, highest turnover)
- decay=5: Blend last 5 days , today weighted most heavily
- decay=20: very smooth signal, slow to react, low turnover
"""