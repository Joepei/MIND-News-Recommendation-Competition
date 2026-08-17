"""Create a validated MIND-large test submission from the frozen LambdaMART model.

The script streams test impressions in bounded-memory chunks and writes the official
submission format: one ``impression_id [rank1,rank2,...]`` line per impression in a
ZIP archive containing only ``prediction.txt``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from itertools import chain
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import xgboost as xgb


BEHAVIOR_COLUMNS = ["Impression ID", "User ID", "Time", "History", "Impressions"]
NEWS_COLUMNS = [
    "News ID",
    "Category",
    "Subcategory",
    "Title",
    "Abstract",
    "URL",
    "Title Entities",
    "Abstract Entities",
]
FEATURE_COLUMNS = [
    "log_article_clicks",
    "log_category_clicks",
    "log_subcategory_clicks",
    "article_seen",
    "log_history_length",
    "history_category_count",
    "history_subcategory_count",
    "history_category_share",
    "history_subcategory_share",
    "category_log_lift",
    "subcategory_log_lift",
    "personalized_taxonomy_score",
    "log_candidate_set_size",
    "empty_history",
    "category_available",
    "subcategory_available",
]

REFERENCE_END = pd.Timestamp("2019-11-11 23:59:59")
VIRTUAL_CLICKS = 10.0
DEFAULT_CHUNK_SIZE = 20_000


def project_paths(project_root: Path) -> dict[str, Path]:
    return {
        "train": project_root / "MINDlarge_train" / "MINDlarge_train",
        "dev": project_root / "MINDlarge_dev" / "MINDlarge_dev",
        "test": project_root / "MINDlarge_test" / "MINDlarge_test",
        "model": project_root
        / "artifacts"
        / "lambdamart"
        / "xgboost_lambdamart_final.json",
        "output": project_root / "artifacts" / "submissions",
    }


def read_news(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=NEWS_COLUMNS,
        dtype="string",
        usecols=[0, 1, 2],
    )


def build_catalogs(paths: dict[str, Path]):
    train_news = read_news(paths["train"] / "news.tsv")
    dev_news = read_news(paths["dev"] / "news.tsv")
    test_news = read_news(paths["test"] / "news.tsv")

    # Priors must match model training, which used the train+development catalog.
    prior_catalog = (
        pd.concat([train_news, dev_news], ignore_index=True)
        .drop_duplicates("News ID", keep="last")
        .reset_index(drop=True)
    )
    # Test metadata is required to score newly published test articles and histories.
    scoring_catalog = (
        pd.concat([train_news, dev_news, test_news], ignore_index=True)
        .drop_duplicates("News ID", keep="last")
        .reset_index(drop=True)
    )
    category_map = scoring_catalog.set_index("News ID")["Category"].to_dict()
    subcategory_map = scoring_catalog.set_index("News ID")["Subcategory"].to_dict()
    return prior_catalog, scoring_catalog, category_map, subcategory_map


def build_reference_statistics(
    train_behaviors: Path,
    prior_catalog: pd.DataFrame,
    category_map: dict,
    subcategory_map: dict,
) -> dict:
    article_counts: Counter = Counter()
    summary: Counter = Counter()

    for chunk in pd.read_csv(
        train_behaviors,
        sep="\t",
        header=None,
        names=BEHAVIOR_COLUMNS,
        dtype={"Impression ID": "int64", "User ID": "string", "History": "string", "Impressions": "string"},
        chunksize=50_000,
    ):
        timestamps = pd.to_datetime(chunk["Time"], format="%m/%d/%Y %I:%M:%S %p")
        selected = chunk.loc[timestamps <= REFERENCE_END, "Impressions"]
        summary["reference_impressions"] += len(selected)
        for impressions in selected:
            tokens = impressions.split()
            summary["reference_candidates"] += len(tokens)
            for token in tokens:
                news_id, label = token.rsplit("-", 1)
                if label == "1":
                    article_counts[news_id] += 1
                    summary["reference_positives"] += 1

    category_counts: Counter = Counter()
    subcategory_counts: Counter = Counter()
    for news_id, count in article_counts.items():
        category = category_map.get(news_id)
        subcategory = subcategory_map.get(news_id)
        if pd.notna(category):
            category_counts[category] += count
        if pd.notna(subcategory):
            subcategory_counts[subcategory] += count

    def laplace_prior(values, counts: Counter) -> dict:
        values = list(values)
        denominator = sum(counts.get(value, 0) for value in values) + len(values)
        return {value: (counts.get(value, 0) + 1.0) / denominator for value in values}

    summary["reference_clicked_articles"] = len(article_counts)
    return {
        "article_counts": article_counts,
        "category_counts": category_counts,
        "subcategory_counts": subcategory_counts,
        "category_prior": laplace_prior(
            prior_catalog["Category"].dropna().unique(), category_counts
        ),
        "subcategory_prior": laplace_prior(
            prior_catalog["Subcategory"].dropna().unique(), subcategory_counts
        ),
        "summary": dict(summary),
    }


def user_profile(history, category_map: dict, subcategory_map: dict):
    history_ids = [] if pd.isna(history) or not history else history.split()
    category_counts: Counter = Counter()
    subcategory_counts: Counter = Counter()
    mapped_categories = 0
    mapped_subcategories = 0
    for news_id in history_ids:
        category = category_map.get(news_id)
        subcategory = subcategory_map.get(news_id)
        if pd.notna(category):
            category_counts[category] += 1
            mapped_categories += 1
        if pd.notna(subcategory):
            subcategory_counts[subcategory] += 1
            mapped_subcategories += 1
    return (
        category_counts,
        subcategory_counts,
        mapped_categories,
        mapped_subcategories,
        len(history_ids),
    )


def log_lift(value, user_counts: Counter, mapped_count: int, population_prior: dict) -> float:
    prior = population_prior.get(value)
    if prior is None:
        return 0.0
    posterior = (user_counts.get(value, 0) + VIRTUAL_CLICKS * prior) / (
        mapped_count + VIRTUAL_CLICKS
    )
    return math.log(posterior / prior)


def compute_features(
    candidate_ids: list[str],
    history,
    reference: dict,
    category_map: dict,
    subcategory_map: dict,
) -> np.ndarray:
    (
        user_categories,
        user_subcategories,
        category_total,
        subcategory_total,
        history_length,
    ) = user_profile(history, category_map, subcategory_map)
    features = np.empty((len(candidate_ids), len(FEATURE_COLUMNS)), dtype=np.float32)
    candidate_set_log = math.log1p(len(candidate_ids))
    history_length_log = math.log1p(history_length)

    for row_index, news_id in enumerate(candidate_ids):
        category = category_map.get(news_id)
        subcategory = subcategory_map.get(news_id)
        article_count = reference["article_counts"].get(news_id, 0)
        category_count = reference["category_counts"].get(category, 0)
        subcategory_count = reference["subcategory_counts"].get(subcategory, 0)
        user_category_count = user_categories.get(category, 0)
        user_subcategory_count = user_subcategories.get(subcategory, 0)
        category_lift = log_lift(
            category, user_categories, category_total, reference["category_prior"]
        )
        subcategory_lift = log_lift(
            subcategory,
            user_subcategories,
            subcategory_total,
            reference["subcategory_prior"],
        )
        log_article_count = math.log1p(article_count)
        features[row_index] = [
            log_article_count,
            math.log1p(category_count),
            math.log1p(subcategory_count),
            float(article_count > 0),
            history_length_log,
            user_category_count,
            user_subcategory_count,
            user_category_count / category_total if category_total else 0.0,
            user_subcategory_count / subcategory_total if subcategory_total else 0.0,
            category_lift,
            subcategory_lift,
            log_article_count + category_lift + subcategory_lift,
            candidate_set_log,
            float(history_length == 0),
            float(pd.notna(category)),
            float(pd.notna(subcategory)),
        ]
    return features


def build_feature_index(scoring_catalog: pd.DataFrame, reference: dict) -> dict:
    """Encode string metadata once so test chunks can be processed with NumPy."""
    news_ids = pd.Index(scoring_catalog["News ID"].astype(str))
    category_values = pd.Index(scoring_catalog["Category"].dropna().astype(str).unique())
    subcategory_values = pd.Index(
        scoring_catalog["Subcategory"].dropna().astype(str).unique()
    )
    category_lookup = {value: index for index, value in enumerate(category_values)}
    subcategory_lookup = {value: index for index, value in enumerate(subcategory_values)}

    news_category_codes = (
        scoring_catalog["Category"].map(category_lookup).fillna(-1).to_numpy(dtype=np.int32)
    )
    news_subcategory_codes = (
        scoring_catalog["Subcategory"]
        .map(subcategory_lookup)
        .fillna(-1)
        .to_numpy(dtype=np.int32)
    )
    article_clicks = np.fromiter(
        (reference["article_counts"].get(news_id, 0) for news_id in news_ids),
        dtype=np.int64,
        count=len(news_ids),
    )
    category_clicks = np.fromiter(
        (reference["category_counts"].get(value, 0) for value in category_values),
        dtype=np.int64,
        count=len(category_values),
    )
    subcategory_clicks = np.fromiter(
        (reference["subcategory_counts"].get(value, 0) for value in subcategory_values),
        dtype=np.int64,
        count=len(subcategory_values),
    )
    category_priors = np.fromiter(
        (reference["category_prior"].get(value, 0.0) for value in category_values),
        dtype=np.float64,
        count=len(category_values),
    )
    subcategory_priors = np.fromiter(
        (reference["subcategory_prior"].get(value, 0.0) for value in subcategory_values),
        dtype=np.float64,
        count=len(subcategory_values),
    )
    return {
        "news_ids": news_ids,
        "news_category_codes": news_category_codes,
        "news_subcategory_codes": news_subcategory_codes,
        "article_clicks": article_clicks,
        "category_clicks": category_clicks,
        "subcategory_clicks": subcategory_clicks,
        "category_priors": category_priors,
        "subcategory_priors": subcategory_priors,
        "category_count": len(category_values),
        "subcategory_count": len(subcategory_values),
    }


def flatten_lists(token_lists: list[list[str]], lengths: np.ndarray) -> np.ndarray:
    total = int(lengths.sum())
    return np.fromiter(chain.from_iterable(token_lists), dtype=object, count=total)


def metadata_codes(news_ids: np.ndarray, feature_index: dict):
    positions = feature_index["news_ids"].get_indexer(news_ids)
    valid = positions >= 0
    category_codes = np.full(len(positions), -1, dtype=np.int32)
    subcategory_codes = np.full(len(positions), -1, dtype=np.int32)
    category_codes[valid] = feature_index["news_category_codes"][positions[valid]]
    subcategory_codes[valid] = feature_index["news_subcategory_codes"][positions[valid]]
    return positions, category_codes, subcategory_codes


def grouped_value_counts(
    group_ids: np.ndarray,
    value_codes: np.ndarray,
    group_count: int,
    value_count: int,
) -> np.ndarray:
    valid = value_codes >= 0
    keys = group_ids[valid].astype(np.int64) * value_count + value_codes[valid]
    return np.bincount(keys, minlength=group_count * value_count).reshape(
        group_count, value_count
    )


def vectorized_features(
    candidate_lists: list[list[str]],
    history_lists: list[list[str]],
    feature_index: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the same 16 model features for an entire behavior chunk."""
    group_count = len(candidate_lists)
    candidate_lengths = np.fromiter(
        (len(values) for values in candidate_lists), dtype=np.int64, count=group_count
    )
    history_lengths = np.fromiter(
        (len(values) for values in history_lists), dtype=np.int64, count=group_count
    )
    if np.any(candidate_lengths <= 0):
        raise ValueError("Every test impression must contain at least one candidate.")

    candidate_group_ids = np.repeat(
        np.arange(group_count, dtype=np.int32), candidate_lengths
    )
    history_group_ids = np.repeat(np.arange(group_count, dtype=np.int32), history_lengths)
    candidate_news_ids = flatten_lists(candidate_lists, candidate_lengths)
    history_news_ids = flatten_lists(history_lists, history_lengths)

    candidate_positions, candidate_categories, candidate_subcategories = metadata_codes(
        candidate_news_ids, feature_index
    )
    _, history_categories, history_subcategories = metadata_codes(
        history_news_ids, feature_index
    )

    category_table = grouped_value_counts(
        history_group_ids,
        history_categories,
        group_count,
        feature_index["category_count"],
    )
    subcategory_table = grouped_value_counts(
        history_group_ids,
        history_subcategories,
        group_count,
        feature_index["subcategory_count"],
    )
    category_totals = np.bincount(
        history_group_ids[history_categories >= 0], minlength=group_count
    )
    subcategory_totals = np.bincount(
        history_group_ids[history_subcategories >= 0], minlength=group_count
    )

    row_count = len(candidate_news_ids)
    article_clicks = np.zeros(row_count, dtype=np.int64)
    valid_news = candidate_positions >= 0
    article_clicks[valid_news] = feature_index["article_clicks"][
        candidate_positions[valid_news]
    ]

    category_available = candidate_categories >= 0
    subcategory_available = candidate_subcategories >= 0
    category_clicks = np.zeros(row_count, dtype=np.int64)
    subcategory_clicks = np.zeros(row_count, dtype=np.int64)
    user_category_counts = np.zeros(row_count, dtype=np.int64)
    user_subcategory_counts = np.zeros(row_count, dtype=np.int64)
    category_priors = np.zeros(row_count, dtype=np.float64)
    subcategory_priors = np.zeros(row_count, dtype=np.float64)

    category_clicks[category_available] = feature_index["category_clicks"][
        candidate_categories[category_available]
    ]
    subcategory_clicks[subcategory_available] = feature_index["subcategory_clicks"][
        candidate_subcategories[subcategory_available]
    ]
    user_category_counts[category_available] = category_table[
        candidate_group_ids[category_available], candidate_categories[category_available]
    ]
    user_subcategory_counts[subcategory_available] = subcategory_table[
        candidate_group_ids[subcategory_available],
        candidate_subcategories[subcategory_available],
    ]
    category_priors[category_available] = feature_index["category_priors"][
        candidate_categories[category_available]
    ]
    subcategory_priors[subcategory_available] = feature_index["subcategory_priors"][
        candidate_subcategories[subcategory_available]
    ]

    candidate_category_totals = category_totals[candidate_group_ids]
    candidate_subcategory_totals = subcategory_totals[candidate_group_ids]
    category_shares = np.divide(
        user_category_counts,
        candidate_category_totals,
        out=np.zeros(row_count, dtype=np.float64),
        where=candidate_category_totals > 0,
    )
    subcategory_shares = np.divide(
        user_subcategory_counts,
        candidate_subcategory_totals,
        out=np.zeros(row_count, dtype=np.float64),
        where=candidate_subcategory_totals > 0,
    )

    category_lifts = np.zeros(row_count, dtype=np.float64)
    valid_category_prior = category_priors > 0
    category_lifts[valid_category_prior] = np.log(
        (
            user_category_counts[valid_category_prior]
            + VIRTUAL_CLICKS * category_priors[valid_category_prior]
        )
        / (candidate_category_totals[valid_category_prior] + VIRTUAL_CLICKS)
        / category_priors[valid_category_prior]
    )
    subcategory_lifts = np.zeros(row_count, dtype=np.float64)
    valid_subcategory_prior = subcategory_priors > 0
    subcategory_lifts[valid_subcategory_prior] = np.log(
        (
            user_subcategory_counts[valid_subcategory_prior]
            + VIRTUAL_CLICKS * subcategory_priors[valid_subcategory_prior]
        )
        / (candidate_subcategory_totals[valid_subcategory_prior] + VIRTUAL_CLICKS)
        / subcategory_priors[valid_subcategory_prior]
    )

    log_article_clicks = np.log1p(article_clicks)
    features = np.empty((row_count, len(FEATURE_COLUMNS)), dtype=np.float32)
    features[:, 0] = log_article_clicks
    features[:, 1] = np.log1p(category_clicks)
    features[:, 2] = np.log1p(subcategory_clicks)
    features[:, 3] = article_clicks > 0
    features[:, 4] = np.log1p(history_lengths[candidate_group_ids])
    features[:, 5] = user_category_counts
    features[:, 6] = user_subcategory_counts
    features[:, 7] = category_shares
    features[:, 8] = subcategory_shares
    features[:, 9] = category_lifts
    features[:, 10] = subcategory_lifts
    features[:, 11] = log_article_clicks + category_lifts + subcategory_lifts
    features[:, 12] = np.log1p(candidate_lengths[candidate_group_ids])
    features[:, 13] = history_lengths[candidate_group_ids] == 0
    features[:, 14] = category_available
    features[:, 15] = subcategory_available
    return features, candidate_lengths


def deterministic_ranks(scores: np.ndarray) -> np.ndarray:
    """Return 1-based ranks; lower original candidate index wins an exact score tie."""
    order = np.lexsort((np.arange(len(scores), dtype=np.int64), -scores))
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


def validate_ranks(ranks: np.ndarray) -> None:
    if ranks.size == 0 or ranks.min() != 1 or ranks.max() != ranks.size:
        raise ValueError("Invalid ranking range.")
    if np.unique(ranks).size != ranks.size:
        raise ValueError("Ranks are not a permutation within an impression.")


def vectorized_ranks(scores: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank all candidates in a chunk, grouping by impression."""
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    group_ids = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    candidate_positions = np.arange(len(scores), dtype=np.int64) - np.repeat(
        offsets[:-1], lengths
    )
    order = np.lexsort((candidate_positions, -scores, group_ids))
    sorted_ranks = np.arange(len(scores), dtype=np.int64) - np.repeat(
        offsets[:-1], lengths
    ) + 1
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = sorted_ranks

    rank_sums = np.add.reduceat(ranks.astype(np.int64), offsets[:-1])
    rank_square_sums = np.add.reduceat(ranks.astype(np.int64) ** 2, offsets[:-1])
    expected_sums = lengths * (lengths + 1) // 2
    expected_square_sums = lengths * (lengths + 1) * (2 * lengths + 1) // 6
    if not np.array_equal(rank_sums, expected_sums) or not np.array_equal(
        rank_square_sums, expected_square_sums
    ):
        raise ValueError("At least one impression does not contain a valid rank permutation.")
    return ranks, offsets


def verify_vectorized_features(
    test_behaviors: Path,
    reference: dict,
    category_map: dict,
    subcategory_map: dict,
    feature_index: dict,
) -> None:
    """Guard against changing any model feature while optimizing test inference."""
    sample = pd.read_csv(
        test_behaviors,
        sep="\t",
        header=None,
        names=BEHAVIOR_COLUMNS,
        dtype={"Impression ID": "int64", "User ID": "string", "History": "string", "Impressions": "string"},
        nrows=32,
    )
    candidate_lists = sample["Impressions"].str.split().tolist()
    history_lists = sample["History"].fillna("").str.split().tolist()
    actual, lengths = vectorized_features(candidate_lists, history_lists, feature_index)
    expected = np.vstack(
        [
            compute_features(ids, history, reference, category_map, subcategory_map)
            for ids, history in zip(candidate_lists, sample["History"])
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    probe_scores = np.linspace(-1.0, 1.0, len(actual), dtype=np.float32)
    vector_ranks, offsets = vectorized_ranks(probe_scores, lengths)
    for index in range(len(lengths)):
        expected_ranks = deterministic_ranks(probe_scores[offsets[index] : offsets[index + 1]])
        if not np.array_equal(
            vector_ranks[offsets[index] : offsets[index + 1]], expected_ranks
        ):
            raise AssertionError("Vectorized ranks differ from per-impression ranks.")


def create_submission(
    project_root: Path,
    output_stem: str,
    chunk_size: int,
    force: bool,
    limit: int | None,
) -> dict:
    paths = project_paths(project_root)
    required = [
        paths["train"] / "behaviors.tsv",
        paths["train"] / "news.tsv",
        paths["dev"] / "news.tsv",
        paths["test"] / "behaviors.tsv",
        paths["test"] / "news.tsv",
        paths["model"],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    paths["output"].mkdir(parents=True, exist_ok=True)
    prediction_path = paths["output"] / f"{output_stem}.txt"
    archive_path = paths["output"] / f"{output_stem}.zip"
    audit_path = paths["output"] / f"{output_stem}_audit.json"
    if not force and (prediction_path.exists() or archive_path.exists()):
        raise FileExistsError(
            f"Submission output already exists at {archive_path}. Use --force to rebuild it."
        )

    started = time.perf_counter()
    print("Loading train/development/test news metadata...", flush=True)
    prior_catalog, scoring_catalog, category_map, subcategory_map = build_catalogs(paths)
    print(
        f"Scoring catalog: {len(category_map):,} articles; building frozen reference statistics...",
        flush=True,
    )
    reference = build_reference_statistics(
        paths["train"] / "behaviors.tsv",
        prior_catalog,
        category_map,
        subcategory_map,
    )
    print(f"Reference statistics: {reference['summary']}", flush=True)
    feature_index = build_feature_index(scoring_catalog, reference)
    verify_vectorized_features(
        paths["test"] / "behaviors.tsv",
        reference,
        category_map,
        subcategory_map,
        feature_index,
    )
    print("Vectorized feature/ranking equivalence check: passed", flush=True)

    ranker = xgb.XGBRanker()
    ranker.load_model(paths["model"])
    booster = ranker.get_booster()

    temporary_prediction = prediction_path.with_suffix(".tmp.txt")
    temporary_archive = archive_path.with_suffix(".tmp.zip")
    for path in (temporary_prediction, temporary_archive):
        if path.exists():
            path.unlink()

    impressions_written = 0
    candidates_scored = 0
    smallest_candidate_set = None
    largest_candidate_set = 0
    first_impression_id = None
    last_impression_id = None

    test_reader = pd.read_csv(
        paths["test"] / "behaviors.tsv",
        sep="\t",
        header=None,
        names=BEHAVIOR_COLUMNS,
        dtype={"Impression ID": "int64", "User ID": "string", "History": "string", "Impressions": "string"},
        chunksize=chunk_size,
    )

    try:
        with temporary_prediction.open("w", encoding="utf-8", newline="\n") as output_file:
            for chunk_number, chunk in enumerate(test_reader, start=1):
                if limit is not None:
                    remaining = limit - impressions_written
                    if remaining <= 0:
                        break
                    chunk = chunk.iloc[:remaining]

                candidate_lists = chunk["Impressions"].str.split().tolist()
                history_lists = chunk["History"].fillna("").str.split().tolist()
                feature_matrix, lengths = vectorized_features(
                    candidate_lists, history_lists, feature_index
                )
                predictions = booster.predict(xgb.DMatrix(feature_matrix))
                ranks, offsets = vectorized_ranks(predictions, lengths)

                for row_index, impression_id in enumerate(chunk["Impression ID"].to_numpy()):
                    impression_ranks = ranks[offsets[row_index] : offsets[row_index + 1]]
                    rank_text = "[" + ",".join(map(str, impression_ranks.tolist())) + "]"
                    output_file.write(f"{int(impression_id)} {rank_text}\n")

                chunk_impressions = len(chunk)
                chunk_candidates = int(lengths.sum())
                impressions_written += chunk_impressions
                candidates_scored += chunk_candidates
                chunk_min = int(lengths.min())
                chunk_max = int(lengths.max())
                smallest_candidate_set = (
                    chunk_min
                    if smallest_candidate_set is None
                    else min(smallest_candidate_set, chunk_min)
                )
                largest_candidate_set = max(largest_candidate_set, chunk_max)
                if first_impression_id is None:
                    first_impression_id = int(chunk["Impression ID"].iloc[0])
                last_impression_id = int(chunk["Impression ID"].iloc[-1])

                if chunk_number == 1 or chunk_number % 5 == 0:
                    elapsed_minutes = (time.perf_counter() - started) / 60
                    print(
                        f"Scored {impressions_written:,} impressions / "
                        f"{candidates_scored:,} candidates in {elapsed_minutes:.1f} min",
                        flush=True,
                    )

        temporary_prediction.replace(prediction_path)
        with zipfile.ZipFile(temporary_archive, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(prediction_path, arcname="prediction.txt")
        temporary_archive.replace(archive_path)
    finally:
        for path in (temporary_prediction, temporary_archive):
            if path.exists():
                path.unlink()

    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.namelist()
        if members != ["prediction.txt"]:
            raise ValueError(f"Archive must contain only prediction.txt; found {members}")
        if archive.getinfo("prediction.txt").file_size != prediction_path.stat().st_size:
            raise ValueError("Archived prediction size does not match the source file.")

    audit = {
        "created_at": datetime.now().isoformat(),
        "submission_format": "impression_id [rank1,rank2,...]",
        "model": str(paths["model"]),
        "xgboost_version": xgb.__version__,
        "feature_count": len(FEATURE_COLUMNS),
        "reference_end": REFERENCE_END.isoformat(),
        "impressions": impressions_written,
        "candidates": candidates_scored,
        "minimum_candidates_per_impression": smallest_candidate_set,
        "maximum_candidates_per_impression": largest_candidate_set,
        "first_impression_id": first_impression_id,
        "last_impression_id": last_impression_id,
        "limited_run": limit is not None,
        "elapsed_minutes": (time.perf_counter() - started) / 60,
        "prediction_file": str(prediction_path),
        "prediction_bytes": prediction_path.stat().st_size,
        "archive_file": str(archive_path),
        "archive_bytes": archive_path.stat().st_size,
        "archive_members": ["prediction.txt"],
        "reference_summary": reference["summary"],
    }
    with audit_path.open("w", encoding="utf-8") as audit_file:
        json.dump(audit, audit_file, indent=2)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="MIND Practice project root (default: parent of the src directory).",
    )
    parser.add_argument("--output-stem", default="lambdamart_prediction")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Development-only impression limit; never submit a limited run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when supplied.")
    audit = create_submission(
        project_root=args.project_root.resolve(),
        output_stem=args.output_stem,
        chunk_size=args.chunk_size,
        force=args.force,
        limit=args.limit,
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
