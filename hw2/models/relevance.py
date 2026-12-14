from dataclasses import dataclass

from catboost import CatBoostClassifier
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Relevance:
    labels: np.ndarray
    partitions: np.ndarray
    scores: np.ndarray
    semantic_thresholds: np.ndarray
    lexical_thresholds: tuple


def pair_partitions(pairs, seed):
    lower = np.minimum(pairs.source, pairs.target).astype(np.uint64)
    upper = np.maximum(pairs.source, pairs.target).astype(np.uint64)
    value = (lower << 32) + upper + np.uint64(seed)
    value = (value ^ (value >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    value = (value ^ (value >> 27)) * np.uint64(0x94d049bb133111eb)
    bucket = (value ^ (value >> 31)) % 10
    return np.where(bucket < 6, 0, np.where(bucket < 8, 1, 2)).astype(np.uint8)


def train_relevance(pairs, seed, threads, iterations, depth, lexical_thresholds, semantic_quantiles):
    partitions = pair_partitions(pairs, seed)
    has_embedding = pairs.semantic > 0
    use_for_thresholds = (partitions == 0) & has_embedding
    low, high, very_high = np.quantile(pairs.semantic[use_for_thresholds], semantic_quantiles)
    weak_lexical, strong_lexical = lexical_thresholds
    related = has_embedding & (
        ((pairs.lexical >= strong_lexical) & (pairs.semantic >= high))
        | (pairs.semantic >= very_high)
    )
    unrelated = has_embedding & (pairs.lexical <= weak_lexical) & (pairs.semantic <= low)
    labels = np.full(len(partitions), -1, dtype=np.int8)
    labels[unrelated] = 0
    labels[related] = 1
    train = (partitions == 0) & (labels >= 0)
    model = CatBoostClassifier(iterations=iterations, depth=depth, learning_rate=0.07,
                               auto_class_weights='Balanced', random_seed=seed, thread_count=threads,
                               verbose=False, allow_writing_files=False)
    model.fit(pairs.features[train], labels[train])
    scores = model.predict_proba(pairs.features, thread_count=threads)[:, 1].astype(np.float32)
    return Relevance(labels, partitions, scores, np.array([low, high, very_high]), lexical_thresholds)


def filter_rows(relevance, mask, partition):
    part = relevance.partitions == partition
    labeled = part & (relevance.labels >= 0)
    kept = part & mask
    kept_labeled = kept & labeled
    positive = relevance.labels == 1
    totals = np.count_nonzero(positive & labeled)
    return (np.count_nonzero(kept), np.count_nonzero(kept_labeled),
            np.mean(positive[kept_labeled]) if kept_labeled.any() else np.nan,
            np.count_nonzero(positive & kept_labeled) / totals if totals else np.nan)


def relevance_metrics(relevance, partition):
    known = (relevance.partitions == partition) & (relevance.labels >= 0)
    labels, scores = relevance.labels[known], relevance.scores[known]
    return roc_auc_score(labels, scores), average_precision_score(labels, scores)
