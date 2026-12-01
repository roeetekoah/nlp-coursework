# Tagging words the model has never seen

We used the first 90% of Brown news sentences for training and the final 10% for evaluation. A token counted as unseen when its word did not occur in the training split. The baseline assigns each familiar word its most frequent training tag and calls unseen words nouns.

Our bigram hidden Markov model decodes tag sequences with Viterbi. The final configuration uses add-one emission smoothing and groups rare words by spelling cues such as capitalization, digits and suffixes. We used a word-frequency threshold of five.

| Held-out token error rate | Known words | Unseen words | All words |
| --- | ---: | ---: | ---: |
| Most-frequent-tag baseline | 7.04% | 75.04% | 14.81% |
| HMM with smoothing and word classes | 11.56% | 37.43% | 14.51% |

Only about 11.4% of test tokens were unseen. The large gain on those tokens barely outweighed the loss on familiar words. The [confusion matrix](figs/confusion_matrix.png) shows which tags the model confused. The [threshold sweep](figs/threshold_sensitivity.png) shows how the tradeoff moves as more words lose their individual identities.

## Reproduce the comparison

From the repository root with Python 3.10 or later, run:

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader brown
cd pos-tagging
python ex3.py
```

The script prints the baseline, HMM variants, error counts by tag pair and threshold sweep. To regenerate the figures, run `python analyze_unknowns.py`, `python confusion_figure.py` and `python threshold_figure.py` in the same directory. NLTK supplies the Brown Corpus separately.

Roee Tekoah and Yona Gan wrote the implementation and ran the experiments. The course report credits Claude for conceptual explanations, bug review, code styling and typesetting.
