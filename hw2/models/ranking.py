from dataclasses import dataclass

from catboost import CatBoostClassifier
import numpy as np

from .data import historical_matrix


@dataclass
class Examples:
    pair_rows: np.ndarray
    users: np.ndarray
    labels: np.ndarray
    groups: np.ndarray


def rate_examples(anchors, held_out, pairs, keep):
    rows_all, users_all, labels_all, group_sizes = [], [], [], []
    for user, ((history_items, history_labels), (items, labels)) in enumerate(zip(anchors, held_out)):
        order = np.argsort(items)
        items = items[order]
        labels = labels[order]
        if not len(items):
            continue
        for item in history_items[history_labels == 1]:
            rows = np.arange(pairs.indptr[item], pairs.indptr[item + 1], dtype=np.int32)
            rows = rows[keep[rows]]
            candidates = pairs.target[rows]
            positions = np.searchsorted(items, candidates).clip(max=len(items) - 1)
            rated = candidates == items[positions]
            if rated.any():
                rows_all.append(rows[rated])
                labels_all.append(labels[positions[rated]])
                group_sizes.append(np.count_nonzero(rated))
                users_all.append(np.full(group_sizes[-1], user, dtype=np.int32))
    return Examples(np.concatenate(rows_all), np.concatenate(users_all), np.concatenate(labels_all),
                    np.cumsum([0, *group_sizes], dtype=np.int32))


@dataclass
class UserContext:
    latent: np.ndarray
    decoder: np.ndarray
    bias: np.ndarray
    positive_centroids: np.ndarray
    negative_centroids: np.ndarray
    counts: np.ndarray


def user_context(history, vae, embeddings):
    positive = historical_matrix(history, len(embeddings), 1)
    negative = historical_matrix(history, len(embeddings), 0)
    latent, decoder, bias = vae.user_factors(positive)
    centroids = []
    for matrix in (positive, negative):
        values = matrix @ embeddings
        values /= np.linalg.norm(values, axis=1, keepdims=True).clip(min=1e-12)
        centroids.append(values)
    return UserContext(latent, decoder, bias, *centroids, np.log1p(positive.getnnz(axis=1)))


def ranking_features(rows, users, pairs, relevance, context, embeddings):
    targets = pairs.target[rows]
    latent = np.einsum('ij,ij->i', context.latent[users], context.decoder[:, targets].T)
    text = embeddings[targets]
    positive = np.einsum('ij,ij->i', context.positive_centroids[users], text)
    negative = np.einsum('ij,ij->i', context.negative_centroids[users], text)
    return np.column_stack([
        pairs.features[rows], relevance.scores[rows], latent + context.bias[targets],
        context.counts[users], positive, negative,
    ]).astype(np.float32)


def fit_attractiveness(examples, pairs, relevance, context, embeddings, seed, threads, params):
    features = []
    for start in range(0, len(examples.labels), 32768):
        portion = slice(start, start + 32768)
        rows, users = examples.pair_rows[portion], examples.users[portion]
        features.append(ranking_features(rows, users, pairs, relevance, context, embeddings))
    features = np.concatenate(features)
    sizes = np.diff(examples.groups)
    weights = np.repeat(1 / np.sqrt(sizes), sizes)
    model = CatBoostClassifier(random_seed=seed, thread_count=threads, verbose=False,
                               allow_writing_files=False, **params)
    model.fit(features, examples.labels, sample_weight=weights)
    return model


def attractiveness_scores(model, rows, users, pairs, relevance, context, embeddings, threads):
    scores = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), 32768):
        portion = slice(start, start + 32768)
        features = ranking_features(rows[portion], users[portion], pairs, relevance, context, embeddings)
        scores[portion] = model.predict(features, prediction_type='RawFormulaVal', thread_count=threads)
    return scores


def per_anchor_lists(pairs, scores, keep, item_limit):
    lists = []
    for start, stop in zip(pairs.indptr[:-1], pairs.indptr[1:]):
        rows = np.arange(start, stop, dtype=np.int32)
        rows = rows[keep[rows]]
        order = np.lexsort((pairs.target[rows], -scores[rows]))
        lists.append(rows[order[:item_limit]])
    return lists


def retrieval_rows(history, lists, pairs):
    for items, labels in history:
        liked = items[labels == 1]
        rows = np.concatenate([lists[item] for item in liked]) if len(liked) else np.empty(0, dtype=np.int32)
        yield rows[~np.isin(pairs.target[rows], items)]


def single_ranking(candidates, scores, limit):
    order = np.lexsort((candidates, -scores))
    ranked = candidates[order]
    _, first = np.unique(ranked, return_index=True)
    return ranked[np.sort(first)[:limit]]


def retrieve_all(history, lists, pairs, scores, limit):
    return [single_ranking(pairs.target[rows], scores[rows], limit)
            for rows in retrieval_rows(history, lists, pairs)]


def relevancy_rankings(history, lists, retrieved, pairs, scores, top_k):
    rankings = []
    for rows, candidates in zip(retrieval_rows(history, lists, pairs), retrieved):
        rows = rows[np.isin(pairs.target[rows], candidates)]
        rankings.append(single_ranking(pairs.target[rows], scores[rows], top_k))
    return rankings


def rerank_all(history, lists, retrieved, pairs, relevance, context, embeddings, model, threads, top_k):
    rankings = []
    rows_batch = []
    for user, (rows, candidates) in enumerate(zip(retrieval_rows(history, lists, pairs), retrieved)):
        rows_batch.append(rows[np.isin(pairs.target[rows], candidates)])
        if len(rows_batch) < 48 and user != len(history) - 1:
            continue
        lengths = [len(entry) for entry in rows_batch]
        first_user = user + 1 - len(rows_batch)
        user_ids = np.repeat(np.arange(first_user, user + 1, dtype=np.int32), lengths)
        all_rows = np.concatenate(rows_batch)
        scores = attractiveness_scores(model, all_rows, user_ids, pairs, relevance, context, embeddings, threads)
        bounds = np.cumsum([0, *lengths])
        for entry, start, stop in zip(rows_batch, bounds[:-1], bounds[1:]):
            ranked = single_ranking(pairs.target[entry], scores[start:stop], top_k)
            rankings.append(ranked)
        rows_batch.clear()
    return rankings
