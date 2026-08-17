# MIND News Recommendation with LambdaMART

An end-to-end learning-to-rank pipeline for the Microsoft MIND-large news recommendation dataset. The project parses impression logs and user click histories, constructs leakage-aware behavioral and taxonomy features, trains a GPU-accelerated XGBoost LambdaMART ranker, and evaluates rankings at the impression level.

## Results

Evaluation uses all 376,471 labeled impressions and 14,085,557 candidates in the official MIND-large development split.

| Model | Group AUC | MRR | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| Click popularity | 0.5385 | 0.2337 | 0.2453 | 0.3079 |
| Personalized taxonomy affinity | 0.6065 | 0.2729 | 0.2899 | 0.3535 |
| **LambdaMART** | **0.6381** | **0.3105** | **0.3415** | **0.4005** |

LambdaMART improves NDCG@10 by **30.1%** over full-training click popularity and **13.3%** over the personalized taxonomy baseline. The final model uses 291 trees and was trained on 10,082,218 sampled candidate rows. Its strongest gain-based feature is the share of a user's history belonging to the candidate's subcategory.

Detailed metrics and training traces are available in [`results/`](results/).

## Pipeline

1. Stream the 83.5 million training candidate rows without loading the behavior log into memory at once.
2. Build true click-popularity, category-backoff, and Bayesian personalized taxonomy baselines.
3. Split the labeled week chronologically:
   - November 9–11: population reference statistics;
   - November 12–13: LambdaMART training;
   - November 14: validation and early stopping.
4. Retain every positive and sample four negatives per positive for ranker training; keep complete impressions for evaluation.
5. Refit 291 trees on November 12–14 and evaluate once on the official development split.
6. Stream 93,115,001 unlabeled test candidates into the frozen model and generate the official CodaLab rank-list archive.

Candidate position is deliberately excluded from the features. Popularity features are computed only from the earlier reference window, preventing a candidate's own label or future clicks from leaking into its training row.

## Features

The ranker uses 16 numeric features:

- article, category, and subcategory click counts;
- whether the article appeared in the reference clicks;
- user history length and empty-history indicator;
- user category/subcategory counts and shares;
- smoothed category/subcategory log-lift over population preferences;
- personalized taxonomy score;
- candidate-set size and metadata-availability indicators.

## Repository layout

```text
notebooks/mind_news_recommendation.ipynb  Full analysis and training workflow
src/create_test_submission.py             Bounded-memory official test scorer
results/                                  Curated development metrics and traces
```

Large datasets, Parquet feature caches, trained model binaries, and submission archives are intentionally excluded from Git.

## Setup

Use Python 3.11 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Download MIND-large from the [official MIND website](https://msnews.github.io/) and extract it into this layout:

```text
MINDlarge_train/MINDlarge_train/behaviors.tsv
MINDlarge_train/MINDlarge_train/news.tsv
MINDlarge_dev/MINDlarge_dev/behaviors.tsv
MINDlarge_dev/MINDlarge_dev/news.tsv
MINDlarge_test/MINDlarge_test/behaviors.tsv
MINDlarge_test/MINDlarge_test/news.tsv
```

Open the notebook and run it from top to bottom. The baseline and validation stages use cached artifacts when available. Set `RUN_FINAL_DEV_EVALUATION = True` for the one-time final refit and development evaluation.

The checked-in configuration uses CUDA through XGBoost's histogram tree method. Set the XGBoost `device` parameter to `cpu` if a compatible NVIDIA GPU is unavailable.

## Test submission

After the notebook has created `artifacts/lambdamart/xgboost_lambdamart_final.json`, run:

```bash
python src/create_test_submission.py
```

This creates `artifacts/submissions/lambdamart_prediction.zip`. The generator performs feature-equivalence checks, verifies that every impression contains a complete 1-based rank permutation, and confirms that the ZIP contains only `prediction.txt`.

## Metrics

- **Group AUC:** ROC AUC calculated within each impression and averaged.
- **MRR:** mean reciprocal rank of clicked candidates, using the MIND multi-click definition.
- **NDCG@5/10:** position-discounted ranking quality normalized within each impression.

All ties are resolved deterministically by original candidate order.
