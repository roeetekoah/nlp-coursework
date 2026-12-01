# Natural language processing

How much does a tagger gain from a word’s shape when it has never seen the word before? On the Brown news test split, a bigram HMM with spelling-based word classes cut unseen-word tagging errors from **75.04% to 37.43%**. Known-word errors rose, leaving an overall improvement of just **0.30 percentage points**.

[Read the POS tagging study](pos-tagging/README.md) · [Inspect the tagger](pos-tagging/ex3.py)

| Related coursework | What to explore |
| --- | --- |
| [Dependency parsing](https://github.com/roeetekoah/dependency-parsing) | Compare learned dependency trees with the structure available in frozen BERT attention. |
| [Sentiment classification](https://github.com/roeetekoah/sentiment-classification) | Compare word-level models, frozen embeddings and fine-tuning on sentiment and negation. |

The tagging study is joint work by Roee Tekoah and Yona Gan at the Hebrew University of Jerusalem.
