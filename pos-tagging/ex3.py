"""NLP ex3 - HMM POS tagger on the Brown 'news' corpus."""
from collections import defaultdict, Counter
from collections.abc import Callable
from functools import partial

import math
import re

import nltk

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UNKNOWN_TAG = "NN"  # forced fallback / arbitrary tag for unknown words
START = "<START>"  # synthetic boundary at position 0
STOP = "<STOP>"  # synthetic boundary at position n+1
NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# (a) Data loading
# ---------------------------------------------------------------------------

def normalize_tag(tag: str) -> str:
    """Strip complex tags: take prefix before first '+' or '-'."""
    for sep in ("+", "-"):
        i = tag.find(sep)
        if i != -1:
            tag = tag[:i]
    return tag


def load_data() -> tuple[list[list[tuple[str, str]]], list[list[tuple[str, str]]]]:
    """Load Brown 'news' tagged sentences, normalize tags, split 90/10."""
    from nltk.corpus import brown

    try:
        sents = brown.tagged_sents(categories="news")
    except LookupError as exc:
        raise SystemExit("Install the Brown corpus with: python -m nltk.downloader brown") from exc
    sents = [[(w, normalize_tag(t)) for w, t in s] for s in sents]

    split = int(len(sents) * 0.9)
    train = sents[:split]
    test = sents[split:]
    return train, test


# ---------------------------------------------------------------------------
# (b) Most-likely-tag baseline
# ---------------------------------------------------------------------------

def train_most_likely_tag(train) -> dict[str, str]:
    """Return a dict {word: most_likely_tag} based on MLE over the training set.

    p(t|w) = #(w, t) / #(w), so the argmax over t is just the tag that
    co-occurred most often with w in training.
    """
    counts = defaultdict(Counter)
    for sent in train:
        for word, tag in sent:
            counts[word][tag] += 1

    return {w: max(tag_counts, key=tag_counts.get) for w, tag_counts in counts.items()}


def evaluate_baseline(
        word_to_tag: dict[str, str], test, unknown_tag: str = UNKNOWN_TAG
) -> tuple[float, float, float]:
    """Apply the lookup tagger to `test` and return (known, unknown, total) error rates.

    A test token (w, gold_t) is 'known' iff w appears in `word_to_tag`,
    otherwise 'unknown' and predicted as `unknown_tag`.
    """
    known_total = known_wrong = unknown_total = unknown_wrong = 0

    for sent in test:
        for w, gold_t in sent:
            if w in word_to_tag:
                known_total += 1
                if word_to_tag[w] != gold_t:
                    known_wrong += 1
                continue

            unknown_total += 1
            if unknown_tag != gold_t:
                unknown_wrong += 1

    def _safe(num, den):
        return num / den if den else 0.0

    err_known = _safe(known_wrong, known_total)
    err_unknown = _safe(unknown_wrong, unknown_total)
    err_total = _safe(known_wrong + unknown_wrong, known_total + unknown_total)
    return err_known, err_unknown, err_total


# ===========================================================================
# Bigram HMM:  parts (c), (d), (e)
# ===========================================================================
#
# Model (Lecture 4):
#     p(x_1..x_n, y_1..y_{n+1}) = q(STOP|y_n) * prod_i q(y_i|y_{i-1}) * e(x_i|y_i)
#     with y_0 = START.
#
# Training (MLE):
#     q(v|u) = #(u, v) / #(u)         transitions
#     e(w|t) = #(w, t) / #(t)         emissions
#
# Viterbi recursion (bigram, log-space):
#     pi(0, START) = 0  (i.e. log 1)
#     pi(k, v) = max_u [ pi(k-1, u) + log q(v|u) + log e(x_k|v) ]
#     final   = max_u [ pi(n, u) + log q(STOP|u) ]
#
# Parts (c), (d), (e) all use this same Viterbi. They differ only in *how*
# they produce the candidate (tag, log_emission) pairs for each word -- the
# `EmitFn` abstraction below isolates that difference.

# ----- Helpers -------------------------------------------------------------

def _safe_log(p: float) -> float:
    return math.log(p) if p > 0 else NEG_INF


def _normalize_log(counter: Counter) -> dict[str, float]:
    """Turn raw counts into a log-probability dict in one pass."""
    total = sum(counter.values())
    return {k: _safe_log(c / total) for k, c in counter.items()}


def _count_bigram_hmm(
        train,
) -> tuple[set[str], set[str], dict[str, Counter], dict[str, Counter]]:
    """Walk the training data once and collect raw counts.

    Returns
    -------
    vocab        : set[str]                    -- training words.
    tags         : set[str]                    -- POS tags observed in training.
    emit_counts  : dict[tag, Counter[word]]    -- emit_counts[t][w] = #(w, t).
    trans_counts : dict[u, Counter[v]]         -- framed with START / STOP.
    """
    vocab, tags = set(), set()
    emit_counts: dict[str, Counter] = defaultdict(Counter)
    trans_counts: dict[str, Counter] = defaultdict(Counter)

    for sent in train:
        for word, tag in sent:
            emit_counts[tag][word] += 1
            vocab.add(word)
            tags.add(tag)

        framed = [START] + [t for _, t in sent] + [STOP]
        for u, v in zip(framed, framed[1:]):
            trans_counts[u][v] += 1

    return vocab, tags, emit_counts, trans_counts


# ----- Trainers ------------------------------------------------------------

def train_bigram_hmm(
        train,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], set[str], set[str]]:
    """(c): Bigram HMM with MLE transitions and emissions.

    Returns (transitions, emissions, tags, vocab). All probabilities are
    log-space; missing entries are -inf.
    """
    vocab, tags, emit_counts, trans_counts = _count_bigram_hmm(train)
    transitions = {u: _normalize_log(c) for u, c in trans_counts.items()}
    emissions = {t: _normalize_log(c) for t, c in emit_counts.items()}
    return transitions, emissions, tags, vocab


def train_bigram_hmm_add1(
        train,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, float], set[str], set[str]]:
    """(d): Bigram HMM with MLE transitions and add-one-smoothed emissions.

    We augment the training vocabulary V with a single synthetic <UNK> symbol,
    giving an effective vocabulary of size |V| + 1. The smoothed emission is

        e(w | t) = (#(w, t) + 1) / (#(t) + |V| + 1)

    For observed (w, t) pairs the numerator is #(w, t) + 1. For pairs with
    #(w, t) = 0 -- including all unknown test words, which we treat as the
    synthetic <UNK> -- the numerator is 1, giving the per-tag default
    1 / (#(t) + |V| + 1). The distribution properly normalizes over
    V_train union {<UNK>}.

    Returns (transitions, emissions, emission_default, tags, vocab).

    `emissions` stores the smoothed value for observed (w, t) pairs only;
    `emission_default[t]` is the value to use for any other word, including
    unknowns. Splitting these two pieces keeps the sparse dict small instead
    of storing |V| x |tags| entries.
    """
    vocab, tags, emit_counts, trans_counts = _count_bigram_hmm(train)
    transitions = {u: _normalize_log(c) for u, c in trans_counts.items()}

    vocab_size_with_unk = len(vocab) + 1
    emissions: dict[str, dict[str, float]] = {}
    emission_default: dict[str, float] = {}
    for tag, counter in emit_counts.items():
        denom = sum(counter.values()) + vocab_size_with_unk
        emissions[tag] = {w: math.log((c + 1) / denom) for w, c in counter.items()}
        emission_default[tag] = math.log(1 / denom)

    return transitions, emissions, emission_default, tags, vocab


# ----- Emission-function factories -----------------------------------------
#
# An emission function (`EmitFn`) abstracts the per-word candidate set. Given
# a word, it returns the list of (tag, log_emission) pairs Viterbi should
# consider at that position. This is the only thing that differs between
# parts (c) and (d):
#
#   (c) MLE             -- sparse candidates: tags that emitted the word in
#                          training. Unknown words fall back to a single
#                          forced-tag candidate.
#   (d) add-one         -- dense candidates: every tag, with smoothed
#                          emission looked up from the table or filled in
#                          by the per-tag default.

EmitFn = Callable[[str], list[tuple[str, float]]]


def make_mle_emit_fn(
        emissions: dict[str, dict[str, float]],
        fallback_tag: str = UNKNOWN_TAG,
) -> EmitFn:
    """(c)-style emit_fn: candidates are tags that emitted the word in
    training. For unknown words (no tag emits them), fall back to one
    forced-tag candidate with log-emission 0 (probability 1)."""

    def emit(word: str) -> list[tuple[str, float]]:
        cands = [
            (tag, tag_emissions[word])
            for tag, tag_emissions in emissions.items()
            if word in tag_emissions
        ]
        return cands or [(fallback_tag, 0.0)]

    return emit


def make_add1_emit_fn(
        emissions: dict[str, dict[str, float]],
        emission_default: dict[str, float],
        tags: set[str],
) -> EmitFn:
    """(d)-style emit_fn: every tag is a candidate, with smoothed
    log-emission looked up from the table or filled in by the per-tag
    default (the value the smoothing formula gives for unobserved pairs)."""
    tag_list = list(tags)

    def emit(word: str) -> list[tuple[str, float]]:
        return [
            (tag, emissions.get(tag, {}).get(word, emission_default[tag]))
            for tag in tag_list
        ]

    return emit


# ----- Viterbi decoding ----------------------------------------------------
#
# Viterbi is split into four small phases (see Lecture 4). Each phase is its
# own helper so that the top-level `viterbi_bigram` reads as just the four
# steps in order.

def _best_predecessor(
        prev_pos_scores: dict[str, float],
        transitions: dict[str, dict[str, float]],
        current_tag: str,
) -> tuple[str | None, float]:
    """Find the best previous tag for reaching `current_tag`.

    Returns (best_prev_tag, best_score). The returned score includes the
    best path up to the previous position + the transition into
    `current_tag`, but NOT the emission of the current word.
    """
    best_prev_tag: str | None = None
    best_score = NEG_INF

    for prev_tag, prev_path_score in prev_pos_scores.items():
        transition_score = transitions.get(prev_tag, {}).get(current_tag, NEG_INF)
        score_before_emission = prev_path_score + transition_score

        if score_before_emission > best_score:
            best_prev_tag = prev_tag
            best_score = score_before_emission

    return best_prev_tag, best_score


def _viterbi_forward(
        words: list[str],
        transitions: dict[str, dict[str, float]],
        emit_fn: EmitFn,
) -> tuple[list[dict[str, float]], list[dict[str, str]]]:
    """Phases 1+2: initialize and fill the trellis left to right.

    Returns (pi, bp), each a list of dicts indexed by position 0..n.
        pi[position][tag] = best log-prob of any path ending in `tag` here.
        bp[position][tag] = the predecessor `tag` that achieved pi[position][tag].
    """
    n = len(words)
    pi: list[dict[str, float]] = [{} for _ in range(n + 1)]
    bp: list[dict[str, str]] = [{} for _ in range(n + 1)]

    # Phase 1: position 0 is "before any word"; only START is possible there.
    pi[0][START] = 0.0

    # Phase 2: forward DP, k = 1..n.
    for position in range(1, n + 1):
        word = words[position - 1]
        for current_tag, emission_log_prob in emit_fn(word):
            prev_tag, prev_path_score = _best_predecessor(
                pi[position - 1], transitions, current_tag,
            )
            if prev_tag is None or prev_path_score == NEG_INF:
                continue
            pi[position][current_tag] = prev_path_score + emission_log_prob
            bp[position][current_tag] = prev_tag

    return pi, bp


def _viterbi_terminate(
        final_scores: dict[str, float],
        transitions: dict[str, dict[str, float]],
) -> str | None:
    """Phase 3: pick the best last tag by accounting for the STOP transition.

    Returns the chosen final tag, or None if no positive-probability path
    survived to the end (a pathological case after Phase 2 cliff cascades).
    """
    return _best_predecessor(final_scores, transitions, STOP)[0]


def _viterbi_backtrace(
        bp: list[dict[str, str]],
        best_final_tag: str,
        n: int,
) -> list[str]:
    """Phase 4: walk the backpointers from position n down to 1 to recover
    the tag sequence. No new computation -- just pointer following."""
    tags_at_position: list[str | None] = [None] * (n + 1)
    tags_at_position[n] = best_final_tag

    for position in range(n, 1, -1):
        current_tag = tags_at_position[position]
        assert current_tag is not None
        tags_at_position[position - 1] = bp[position][current_tag]

    return tags_at_position[1:]  # type: ignore[return-value]


def viterbi_bigram(
        words: list[str],
        transitions: dict[str, dict[str, float]],
        emit_fn: EmitFn,
        fallback_tag: str = UNKNOWN_TAG,
) -> list[str]:
    """Decode the most-likely tag sequence for one sentence under a bigram HMM.

    Same algorithm for (c), (d), (e); the only thing that varies between them
    is `emit_fn`, which controls the candidate set per word. The four
    classical phases (initialize, forward, terminate, backtrace) are factored
    into the small helpers above; this function just orchestrates them.
    """
    n = len(words)
    if n == 0:
        return []

    pi, bp = _viterbi_forward(words, transitions, emit_fn)
    best_final_tag = _viterbi_terminate(pi[n], transitions)
    if best_final_tag is None:
        return [fallback_tag] * n
    return _viterbi_backtrace(bp, best_final_tag, n)


def tag_test_bigram(
        test,
        transitions: dict[str, dict[str, float]],
        emit_fn: EmitFn,
        fallback_tag: str = UNKNOWN_TAG,
) -> list[list[str]]:
    """Run Viterbi on every test sentence. Returns predicted tag lists,
    parallel in shape to `test` (one inner list per sentence)."""
    return [
        viterbi_bigram([w for w, _ in sent], transitions, emit_fn, fallback_tag)
        for sent in test
    ]


# ----- Evaluation ----------------------------------------------------------

def error_rates(
        pred_sents: list[list[str]],
        gold_sents,
        train_vocab: set[str],
) -> tuple[float, float, float]:
    """Generic evaluator reused by (c), (d), (e).

    A test token is 'known' iff its word appears in `train_vocab`. The
    prediction comes from `pred_sents` (already produced by whichever tagger).

    Returns (err_known, err_unknown, err_total).
    """
    known_total = known_wrong = 0
    unknown_total = unknown_wrong = 0

    for pred_sent, gold_sent in zip(pred_sents, gold_sents):
        assert len(pred_sent) == len(gold_sent)

        for pred_tag, (word, gold_tag) in zip(pred_sent, gold_sent):
            known_total += word in train_vocab
            known_wrong += word in train_vocab and pred_tag != gold_tag
            unknown_total += word not in train_vocab
            unknown_wrong += word not in train_vocab and pred_tag != gold_tag

    total_wrong = known_wrong + unknown_wrong
    total = known_total + unknown_total

    err_known = known_wrong / known_total if known_total else 0.0
    err_unknown = unknown_wrong / unknown_total if unknown_total else 0.0
    err_total = total_wrong / total if total else 0.0

    return err_known, err_unknown, err_total


# ---------------------------------------------------------------------------
# (e) Pseudo-words
# ---------------------------------------------------------------------------
#
# We map every word that is either unknown at test time or low-frequency in
# training (count below LOW_FREQ_THRESHOLD) to a small finite set of
# pseudo-word classes describing its orthographic shape. The classes were
# designed against the low-frequency training distribution only (see
# analyze_unknowns.py); coverage on both populations is essentially 100%.
# Frequent training words are kept as-is.
#
# Once the train and test sentences have been preprocessed this way, *the
# same* bigram-HMM trainer and Viterbi decoder from (c)/(d) are reused
# without modification. The pseudo-word approach is purely a preprocessing
# layer over the data.

LOW_FREQ_THRESHOLD = 5

_HAS_DIGIT = re.compile(r"\d")
_HAS_ALPHA = re.compile(r"[A-Za-z]")
_PURE_DIGITS = re.compile(r"^\d+$")


def classify(
        word: str,
        position: int = -1,
        *,
        split_sentence_initial: bool = False,
) -> str:
    """Pseudo-word classifier.

    `position` is the 0-indexed position within the sentence. It is consulted
    only when `split_sentence_initial=True` (the Set 2 design): in that case
    a capitalised word (that is not all-caps or a `capPeriod` abbreviation)
    at position 0 is routed to a separate class `initCapFirst`. With the
    default `split_sentence_initial=False` (Set 1), `position` is ignored.

    Class assignment order matters: each word receives the *first* matching
    class.
    """
    if not word:
        return "empty"

    # --- numeric patterns ---
    if _PURE_DIGITS.fullmatch(word):
        if len(word) == 2:
            return "twoDigitNum"
        if len(word) == 4:
            return "fourDigitNum"
        return "otherNum"
    if _HAS_DIGIT.search(word):
        if "/" in word:
            return "containsDigitAndSlash"
        if "-" in word:
            return "containsDigitAndDash"
        if "," in word:
            return "containsDigitAndComma"
        if "." in word:
            return "containsDigitAndPeriod"
        if _HAS_ALPHA.search(word):
            return "containsDigitAndAlpha"
        return "otherNum"

    # --- alphabetic shape ---
    if word.isupper() and len(word) > 1:
        return "allCaps"
    if word[0].isupper() and word.endswith("."):
        return "capPeriod"
    if word[0].isupper():
        if split_sentence_initial and position == 0:
            return "initCapFirst"
        return "initCap"

    # --- lowercase suffix patterns ---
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


Classifier = Callable[[str, int], str]

# Two named designs over the same `classify` function:
#   * Set 1 = shape only.
#   * Set 2 = Set 1 + sentence-initial initCap split.
# Set 2 is the same function with the flag pre-applied via `functools.partial`,
# so the call sites read uniformly: both are callables of shape
# (word, position) -> str.
CLASSIFY_SET_1: Classifier = classify
CLASSIFY_SET_2: Classifier = partial(classify, split_sentence_initial=True)


def preprocess_for_pseudowords(
        sents: list[list[tuple[str, str]]],
        train_word_counts: dict[str, int],
        classifier: Classifier = CLASSIFY_SET_1,
        threshold: int = LOW_FREQ_THRESHOLD,
) -> list[list[tuple[str, str]]]:
    """Replace every word with its pseudo-word class whenever the word's
    training count is below `threshold` (which includes test words unknown to
    training, since their count is 0). Frequent training words are kept.

    The classifier receives the word's position within its sentence (0-indexed)
    in case the class depends on it (used by `CLASSIFY_SET_2`)."""
    result: list[list[tuple[str, str]]] = []
    for sent in sents:
        transformed: list[tuple[str, str]] = []
        for position, (w, t) in enumerate(sent):
            if train_word_counts.get(w, 0) >= threshold:
                transformed.append((w, t))
            else:
                transformed.append((classifier(w, position), t))
        result.append(transformed)
    return result


def confusion_matrix(
        pred_sents: list[list[str]],
        gold_sents,
) -> Counter:
    """Returns Counter[(gold_tag, pred_tag)] = number of tokens."""
    cm: Counter = Counter()
    for pred_sent, gold_sent in zip(pred_sents, gold_sents):
        for pred_tag, (_, gold_tag) in zip(pred_sent, gold_sent):
            cm[(gold_tag, pred_tag)] += 1
    return cm


def top_confusion_errors(cm: Counter, k: int = 15) -> list[tuple[str, str, int]]:
    """Top k off-diagonal cells of the confusion matrix (where gold != pred),
    sorted by count descending."""
    errors = [(g, p, n) for (g, p), n in cm.items() if g != p]
    errors.sort(key=lambda x: -x[2])
    return errors[:k]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    train, test = load_data()
    print(f"train sentences: {len(train)}")
    print(f"test sentences:  {len(test)}")
    print(f"train tokens:    {sum(len(s) for s in train)}")
    print(f"test tokens:     {sum(len(s) for s in test)}")

    # (b) Most-likely-tag baseline
    word_to_tag = train_most_likely_tag(train)
    err_known, err_unknown, err_total = evaluate_baseline(word_to_tag, test)
    print()
    print("(b) Most-likely-tag baseline")
    print(f"  known   error rate: {err_known:.4f}")
    print(f"  unknown error rate: {err_unknown:.4f}")
    print(f"  total   error rate: {err_total:.4f}")

    # (c) Bigram HMM + Viterbi (MLE)
    transitions, emissions, tags, vocab = train_bigram_hmm(train)
    emit_fn_mle = make_mle_emit_fn(emissions)
    pred_sents = tag_test_bigram(test, transitions, emit_fn_mle)

    num_all_nn_fallbacks = sum(
        1 for s in pred_sents if s == [UNKNOWN_TAG] * len(s)
    )

    err_known, err_unknown, err_total = error_rates(pred_sents, test, vocab)
    print()
    print("(c) Bigram HMM (MLE) + Viterbi")
    print(f"  all-NN fallback sentences: {num_all_nn_fallbacks}")
    print(f"  known   error rate: {err_known:.4f}")
    print(f"  unknown error rate: {err_unknown:.4f}")
    print(f"  total   error rate: {err_total:.4f}")

    # (d) Bigram HMM with add-one-smoothed emissions
    t_d, e_d, e_default_d, tags_d, vocab_d = train_bigram_hmm_add1(train)
    emit_fn_add1 = make_add1_emit_fn(e_d, e_default_d, tags_d)
    pred_sents_d = tag_test_bigram(test, t_d, emit_fn_add1)

    num_all_nn_fallbacks_d = sum(
        1 for s in pred_sents_d if s == [UNKNOWN_TAG] * len(s)
    )

    err_known_d, err_unknown_d, err_total_d = error_rates(pred_sents_d, test, vocab_d)
    print()
    print("(d) Bigram HMM (add-one emissions) + Viterbi")
    print(f"  all-NN fallback sentences: {num_all_nn_fallbacks_d}")
    print(f"  known   error rate: {err_known_d:.4f}")
    print(f"  unknown error rate: {err_unknown_d:.4f}")
    print(f"  total   error rate: {err_total_d:.4f}")

    # (e) Pseudo-words.
    # Preprocess: replace low-frequency training words and unknown test words
    # with their pseudo-word class. The (c)/(d) trainers and Viterbi are
    # reused without modification. Known/unknown accounting for evaluation
    # uses the *original* training vocabulary -- the preprocessing only
    # affects what the model sees, not how we score.
    train_word_counts: Counter = Counter(w for sent in train for w, _ in sent)
    original_train_vocab = set(train_word_counts)

    # A "trainer" packages a training recipe: given preprocessed training
    # data, it returns (transitions, emit_fn) ready to hand to Viterbi.
    def _train_mle(train_pp) -> tuple[dict[str, dict[str, float]], EmitFn]:
        t, e, _, _ = train_bigram_hmm(train_pp)
        return t, make_mle_emit_fn(e)

    def _train_add1(train_pp) -> tuple[dict[str, dict[str, float]], EmitFn]:
        t, e, e_default, tags, _ = train_bigram_hmm_add1(train_pp)
        return t, make_add1_emit_fn(e, e_default, tags)

    Trainer = Callable[
        [list[list[tuple[str, str]]]],
        tuple[dict[str, dict[str, float]], EmitFn],
    ]

    def _eval_pseudowords(
            classifier: Classifier,
            trainer: Trainer,
            threshold: int = LOW_FREQ_THRESHOLD,
    ):
        """Preprocess with `classifier` and `threshold`, train with `trainer`,
        decode, evaluate. Returns (err_known, err_unknown, err_total,
        pred_sents)."""
        train_pp = preprocess_for_pseudowords(
            train, train_word_counts, classifier, threshold,
        )
        test_pp = preprocess_for_pseudowords(
            test, train_word_counts, classifier, threshold,
        )
        transitions, emit_fn = trainer(train_pp)
        pred_sents = tag_test_bigram(test_pp, transitions, emit_fn)
        err = error_rates(pred_sents, test, original_train_vocab)
        return *err, pred_sents

    # Compare the four pseudo-word configurations.
    designs = [
        ("Set 1 (shape only)",                              CLASSIFY_SET_1),
        ("Set 2 (Set 1 + sentence-initial initCap split)",  CLASSIFY_SET_2),
    ]

    trainers = [
        ("(e)(ii) MLE   ", _train_mle),
        ("(e)(iii) add-1", _train_add1),
    ]

    for design_name, classifier in designs:
        print()
        print(f"(e) Pseudo-words -- {design_name}")
        for label, trainer in trainers:
            k, u, tot, _ = _eval_pseudowords(classifier, trainer)
            print(f"  {label}: known={k:.4f}  unknown={u:.4f}  total={tot:.4f}")

    # Run the final configuration (Set 2 + add-one) once more for its
    # predictions, so we can build the confusion matrix required by (e)(iii).
    *_, final_preds = _eval_pseudowords(CLASSIFY_SET_2, _train_add1)
    cm = confusion_matrix(final_preds, test)
    print()
    print("(e)(iii) Top 15 confusion-matrix errors (Set 2 + add-one):")
    for gold, pred, n in top_confusion_errors(cm, k=15):
        print(f"  gold={gold:8s}  predicted={pred:8s}  count={n}")

    # Threshold sensitivity check. Our official (e)(iii) result remains at
    # the lecture's threshold of 5 (Bikel et al. 1999); the sweep is reported
    # for transparency, not used to pick a different operating point.
    print()
    print("Threshold sensitivity (Set 2 + add-one):")
    for threshold in [2, 3, 5, 7, 10]:
        k, u, tot, _ = _eval_pseudowords(CLASSIFY_SET_2, _train_add1, threshold=threshold)
        marker = " *" if threshold == LOW_FREQ_THRESHOLD else "  "
        print(f"  threshold={threshold:2d}{marker} known={k:.4f}  unknown={u:.4f}  total={tot:.4f}")


if __name__ == "__main__":
    main()
