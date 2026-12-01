"""Generate the threshold-sensitivity figure for the report.

Re-runs the (e) final configuration (Set 2 + add-one) at a range of
low-frequency thresholds and saves a line chart of known / unknown / total
error rates to figs/threshold_sensitivity.png.

Standalone -- not run as part of ex3.py's main flow -- because it produces a
PNG, not text output.
"""

import os
from collections import Counter

from ex3 import (
    CLASSIFY_SET_2,
    error_rates,
    load_data,
    make_add1_emit_fn,
    preprocess_for_pseudowords,
    tag_test_bigram,
    train_bigram_hmm_add1,
)


THRESHOLDS = [2, 3, 5, 7, 10]
REPORTED_THRESHOLD = 5


def _eval_threshold(train, test, train_word_counts, original_vocab, threshold):
    train_pp = preprocess_for_pseudowords(train, train_word_counts, CLASSIFY_SET_2, threshold)
    test_pp = preprocess_for_pseudowords(test, train_word_counts, CLASSIFY_SET_2, threshold)
    t, e, e_default, tags, _ = train_bigram_hmm_add1(train_pp)
    emit_fn = make_add1_emit_fn(e, e_default, tags)
    pred_sents = tag_test_bigram(test_pp, t, emit_fn)
    return error_rates(pred_sents, test, original_vocab)


def main() -> None:
    train, test = load_data()
    train_word_counts: Counter = Counter(w for sent in train for w, _ in sent)
    original_train_vocab = set(train_word_counts)

    knowns, unknowns, totals = [], [], []
    for t in THRESHOLDS:
        k, u, tot = _eval_threshold(train, test, train_word_counts, original_train_vocab, t)
        knowns.append(k)
        unknowns.append(u)
        totals.append(tot)
        print(f"threshold={t:2d}: known={k:.4f}  unknown={u:.4f}  total={tot:.4f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; numbers above are enough for the report.")
        return

    # Three stacked subplots, each with its own y-scale, so the U-shape in
    # each curve is visible (a single plot squashed the known/total curves
    # against the bottom because the unknown curve sits ~3x higher).
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True)

    series = [
        ("Total",   totals,   "#55a868", "^"),
        ("Known",   knowns,   "#4c72b0", "o"),
        ("Unknown", unknowns, "#dd8452", "s"),
    ]
    for ax, (title, ys, color, marker) in zip(axes, series):
        ax.plot(THRESHOLDS, ys, marker=marker, linestyle="-",
                color=color, linewidth=2.0)
        ax.axvline(REPORTED_THRESHOLD, color="gray", linestyle=":", alpha=0.7,
                   label=f"reported ({REPORTED_THRESHOLD})")
        ax.set_ylabel(f"{title.lower()} error")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(THRESHOLDS)
        ax.legend(loc="upper left", fontsize=8)

    axes[-1].set_xlabel(
        "Low-frequency threshold (collapse words with count $<$ threshold)"
    )
    fig.suptitle("Threshold sensitivity (Set 2 + add-one)", y=0.995)

    os.makedirs("figs", exist_ok=True)
    fig.tight_layout()
    out = "figs/threshold_sensitivity.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
