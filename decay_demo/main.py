from decay_demo import demonstrate_decay_effect
from decay_demo import practical_alpha_example
from decay_demo import decay_selection_guide
from decay_demo import brain_expression_examples

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" DECAY DEMONSTRATION - WorldQuant BRAIN Preparation")
    print("=" * 70 + "\n")

    # Part 1 & 2: Visualize decay effect
    print("Generating visualization...")
    df = demonstrate_decay_effect()

    # Part 3: Practical example
    print("\n")
    raw, decayed = practical_alpha_example()

    # Part 4: Selection guide
    print("\n")
    decay_selection_guide()

    # Part 5: BRAIN expressions
    print("\n")
    brain_expression_examples()

    # Summary stats
    print("\n" + "=" * 70)
    print(" QUICK REFERENCE")
    print("=" * 70)
    print("""
    DECAY FORMULA (Linear):

        decayed[t] = Σ(w[i] * signal[t-i]) / Σ(w[i])

        where w[i] = d - i  (most recent gets weight d, oldest gets weight 1)

    IN PLAIN ENGLISH:

        Decay blends recent days together, trusting today more than yesterday.
        Higher decay = smoother signal = lower turnover = slower reaction.

    YOUR NEXT STEP:

        1. Run this script to see the visualization
        2. Take a simple alpha you've built
        3. Wrap it in ts_decay_linear(your_alpha, 5)
        4. Compare simulation results with and without decay
        5. Tune decay value based on turnover and Sharpe changes
    """)