"""Confusion-matrix heatmap for (e)(iii) Set 2 + add-one.

The full matrix is 90 x 90 with the vast majority of cells zero, so we
restrict the visualisation to the top 20 tags by gold-frequency and zero
out the diagonal (those cells are correct predictions, not confusions).
This emphasises the *off-diagonal* structure -- where the model gets
things wrong.

Saves figs/confusion_matrix.png.
"""

import os
from collections import Counter

from ex3 import (
    CLASSIFY_SET_2,
    confusion_matrix,
    load_data,
    make_add1_emit_fn,
    preprocess_for_pseudowords,
    tag_test_bigram,
    train_bigram_hmm_add1,
)


TOP_N = 20


def main() -> None:
    train, test = load_data()
    train_word_counts: Counter = Counter(w for sent in train for w, _ in sent)

    train_pp = preprocess_for_pseudowords(train, train_word_counts, CLASSIFY_SET_2)
    test_pp = preprocess_for_pseudowords(test, train_word_counts, CLASSIFY_SET_2)
    t, e, e_default, tags, _ = train_bigram_hmm_add1(train_pp)
    emit_fn = make_add1_emit_fn(e, e_default, tags)
    pred_sents = tag_test_bigram(test_pp, t, emit_fn)

    cm = confusion_matrix(pred_sents, test)

    # Pick the top N tags by gold-side frequency.
    gold_totals: Counter = Counter()
    for (g, _), n in cm.items():
        gold_totals[g] += n
    top_tags = [tag for tag, _ in gold_totals.most_common(TOP_N)]
    tag_index = {t: i for i, t in enumerate(top_tags)}

    try:
        import numpy as np
        import matplotlib.pyplot as plt
    except ImportError:
        print("numpy / matplotlib not available; cannot generate heatmap.")
        return

    # Dense submatrix for the top tags.
    K = len(top_tags)
    matrix = np.zeros((K, K), dtype=int)
    for (gold, pred), n in cm.items():
        if gold in tag_index and pred in tag_index:
            matrix[tag_index[gold], tag_index[pred]] = n

    # Zero out the diagonal: we want the *confusion* signal.
    off_diag = matrix.copy()
    for i in range(K):
        off_diag[i, i] = 0

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(off_diag, cmap="Blues")

    # Annotate each non-zero off-diagonal cell with its count.
    for i in range(K):
        for j in range(K):
            v = off_diag[i, j]
            if v <= 0:
                continue
            color = "white" if v > off_diag.max() * 0.55 else "black"
            ax.text(j, i, str(v), ha="center", va="center",
                    color=color, fontsize=7)

    # Mark the diagonal explicitly so it doesn't look like missing data.
    for i in range(K):
        ax.text(i, i, "-", ha="center", va="center",
                color="gray", fontsize=10)

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(top_tags, rotation=45, ha="right")
    ax.set_yticklabels(top_tags)
    ax.set_xlabel("Predicted tag")
    ax.set_ylabel("Gold tag")
    ax.set_title(
        f"Confusion matrix (top {TOP_N} gold tags, diagonal hidden)\n"
        "(e)(iii) Set 2 + add-one"
    )
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Number of mispredicted tokens")

    fig.tight_layout()
    os.makedirs("figs", exist_ok=True)
    out = "figs/confusion_matrix.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
