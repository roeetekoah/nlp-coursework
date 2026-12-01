"""Inform pseudo-word class design for (e), using only the training set.

Design discipline
-----------------
The exercise asks us to design pseudo-word classes for unknown test words and
low-frequency training words. To avoid leakage, we design *only* from
low-frequency training words (their gold tags in training are observed data,
not test data). The test set is used purely as a post-hoc diagnostic at the
end of this script -- to compare the design's coverage on the population it
will actually face -- and never to choose the classes.

What this script produces
-------------------------
1. Training-only stats: how many low-freq word types fall into each class,
   and which gold tag dominates each class (this is what motivates the
   design choices).
2. Coverage statistic: percentage of low-freq training types that land in
   *any* class other than the catch-all "other".
3. Two PNG figures for the report:
     - figs/lowfreq_class_sizes.png
     - figs/lowfreq_class_top_tag.png
4. A clearly-marked "post-hoc" block that reports the same stats on test
   unknowns, for the writeup's discussion only.
"""

import os
import re
from collections import Counter
from ex3 import load_data

# ---------------------------------------------------------------------------
# Pseudo-word classifier (candidate design)
# ---------------------------------------------------------------------------
# Order matters: first matching condition wins.

HAS_DIGIT = re.compile(r"\d")
HAS_ALPHA = re.compile(r"[A-Za-z]")
PURE_DIGITS = re.compile(r"^\d+$")


def classify(word: str) -> str:
    if not word:
        return "empty"

    if PURE_DIGITS.fullmatch(word):
        if len(word) == 2:
            return "twoDigitNum"
        if len(word) == 4:
            return "fourDigitNum"
        return "otherNum"
    if HAS_DIGIT.search(word):
        if "/" in word:
            return "containsDigitAndSlash"
        if "-" in word:
            return "containsDigitAndDash"
        if "," in word:
            return "containsDigitAndComma"
        if "." in word:
            return "containsDigitAndPeriod"
        if HAS_ALPHA.search(word):
            return "containsDigitAndAlpha"
        return "otherNum"

    if word.isupper() and len(word) > 1:
        return "allCaps"
    if word[0].isupper() and word.endswith("."):
        return "capPeriod"
    if word[0].isupper():
        return "initCap"

    if word.endswith("ing"):
        return "endIng"
    if word.endswith("ed"):
        return "endEd"
    if word.endswith("ly"):
        return "endLy"
    if word.endswith("ion") or word.endswith("ions"):
        return "endIon"
    if word.endswith("ness"):
        return "endNess"
    if word.endswith("ment") or word.endswith("ments"):
        return "endMent"
    if word.endswith("er") or word.endswith("ers"):
        return "endEr"
    if word.endswith("s") and len(word) > 1:
        return "endS"

    if word.islower():
        return "lowercase"
    return "other"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

LOW_FREQ_THRESHOLD = 5


def _collect_training_low_freq(train):
    """Return (low_freq_types, low_freq_tagged_tokens).

    low_freq_types : list[str] of word types with count < LOW_FREQ_THRESHOLD.
    low_freq_tagged_tokens : list[(word, tag)] for every (word, tag) occurrence
        in training whose word is low-frequency. Used to estimate per-class
        gold-tag distributions, which is what motivates the design.
    """
    train_counts: Counter = Counter()
    for sent in train:
        for w, _ in sent:
            train_counts[w] += 1

    low_freq_types = [w for w, c in train_counts.items() if c < LOW_FREQ_THRESHOLD]
    low_freq_set = set(low_freq_types)

    low_freq_tagged_tokens: list[tuple[str, str]] = []
    for sent in train:
        for w, t in sent:
            if w in low_freq_set:
                low_freq_tagged_tokens.append((w, t))

    return low_freq_types, low_freq_tagged_tokens


def _collect_test_unknowns(train, test):
    """Return (unknown_test_tokens) -- list[(word, gold_tag)]. POST-HOC ONLY."""
    train_vocab = {w for sent in train for w, _ in sent}
    return [(w, t) for sent in test for w, t in sent if w not in train_vocab]


def _per_class_tag_dist(tagged_tokens):
    """Group a list of (word, tag) by classify(word), counting tags."""
    out: dict[str, Counter] = {}
    for w, t in tagged_tokens:
        out.setdefault(classify(w), Counter())[t] += 1
    return out


def _print_class_table(title: str, class_sizes: Counter, class_to_tags: dict):
    print(title)
    for cls, n in class_sizes.most_common():
        top = ", ".join(f"{t}={c}" for t, c in class_to_tags.get(cls, Counter()).most_common(3))
        print(f"  {cls:25s} n={n:5d}  | top tags: {top}")
    print()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _make_figures(class_sizes: Counter, class_to_tags: dict, out_dir: str):
    """Two bar charts of the training-only diagnostic:
       (1) class sizes, (2) per-class top-tag proportion (informativeness)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping figures.")
        return

    os.makedirs(out_dir, exist_ok=True)

    # --- Figure 1: class sizes ---
    classes = [c for c, _ in class_sizes.most_common()]
    sizes = [class_sizes[c] for c in classes]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(classes) + 1))
    ax.barh(range(len(classes)), sizes, color="#4c72b0")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.invert_yaxis()
    ax.set_xlabel("Number of low-frequency word types in training")
    ax.set_title(f"Coverage of low-frequency training types by pseudo-word class\n"
                 f"(types with count < {LOW_FREQ_THRESHOLD} in training)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lowfreq_class_sizes.png"), dpi=150)
    plt.close(fig)

    # --- Figure 2: top-tag proportion per class ---
    # For each class, fraction of token occurrences in training that have the
    # most-common tag. High values = sharp/informative class.
    fracs, top_tags = [], []
    for cls in classes:
        tagdist = class_to_tags.get(cls, Counter())
        total = sum(tagdist.values())
        if total == 0:
            fracs.append(0.0)
            top_tags.append("--")
            continue
        top_tag, top_n = tagdist.most_common(1)[0]
        fracs.append(top_n / total)
        top_tags.append(top_tag)

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(classes) + 1))
    bars = ax.barh(range(len(classes)), fracs, color="#55a868")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Proportion of class tokens carrying its top gold tag")
    ax.set_title("Pseudo-word class informativeness\n"
                 "(higher = more concentrated on a single tag = better signal)")
    # annotate bars with the top tag
    for i, (b, t) in enumerate(zip(bars, top_tags)):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2,
                t, va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lowfreq_class_top_tag.png"), dpi=150)
    plt.close(fig)

    print(f"Figures written to {out_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    train, test = load_data()
    print(f"train sentences: {len(train)}    test sentences: {len(test)}")
    print()

    # =================================================================
    # DESIGN PHASE: training only
    # =================================================================
    low_freq_types, low_freq_tokens = _collect_training_low_freq(train)
    type_class_sizes = Counter(classify(w) for w in low_freq_types)
    token_class_to_tags = _per_class_tag_dist(low_freq_tokens)

    print(f"[DESIGN] Low-frequency training types "
          f"(count < {LOW_FREQ_THRESHOLD}): {len(low_freq_types)}")

    coverage = 1 - type_class_sizes.get("other", 0) / max(1, len(low_freq_types))
    print(f"[DESIGN] Coverage (fraction of low-freq types classified into a "
          f"non-'other' class): {coverage:.4f}")
    print()

    _print_class_table(
        "[DESIGN] Training low-freq word *types* by class, with the dominant "
        "gold tag of that class's *tokens*:",
        type_class_sizes, token_class_to_tags,
    )

    _make_figures(type_class_sizes, token_class_to_tags, out_dir="figs")
    print()

    # =================================================================
    # POST-HOC DIAGNOSTIC: do NOT use any of this to inform the design.
    # =================================================================
    print("=" * 70)
    print("POST-HOC: test-set diagnostics (for the report's commentary only)")
    print("=" * 70)
    unknowns = _collect_test_unknowns(train, test)
    test_class_sizes = Counter(classify(w) for w, _ in unknowns)
    test_class_to_tags = _per_class_tag_dist(unknowns)

    print(f"Unknown test tokens: {len(unknowns)}")
    test_coverage = 1 - test_class_sizes.get("other", 0) / max(1, len(unknowns))
    print(f"Coverage of test unknowns by the classes designed from training:"
          f" {test_coverage:.4f}")
    print()

    _print_class_table(
        "Test unknown tokens by class, with their gold-tag distribution:",
        test_class_sizes, test_class_to_tags,
    )


if __name__ == "__main__":
    main()
