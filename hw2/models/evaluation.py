from dataclasses import dataclass

import numpy as np


@dataclass
class Evaluation:
    users: np.ndarray
    targets: list
    counts: dict


def evaluation_set(holdout, history, raw_likes, subset=None):
    users, targets = [], []
    counts = dict.fromkeys(('users', 'no_likes', 'no_available_targets', 'no_anchor', 'evaluated_users',
                            'raw_targets', 'outside_catalog', 'seen', 'no_anchor_targets', 'targets'), 0)
    for user, ((items, labels), (seen, replies), n_likes) in enumerate(zip(holdout, history, raw_likes)):
        if subset is not None and not subset[user]:
            continue
        positive = items[labels == 1]
        repeats = np.isin(positive, seen)
        unseen = positive[~repeats]
        counts['users'] += 1
        counts['raw_targets'] += n_likes
        counts['outside_catalog'] += n_likes - len(positive)
        counts['seen'] += np.count_nonzero(repeats)
        if n_likes == 0:
            counts['no_likes'] += 1
        elif not len(unseen):
            counts['no_available_targets'] += 1
        else:
            if not np.any(replies == 1):
                counts['no_anchor'] += 1
                counts['no_anchor_targets'] += len(unseen)
            users.append(user)
            targets.append(unseen)
            counts['evaluated_users'] += 1
            counts['targets'] += len(unseen)
    return Evaluation(np.array(users, dtype=np.int32), targets, counts)


def candidate_recall(candidates, data):
    hits = [np.count_nonzero(np.isin(candidates[user], targets))
            for user, targets in zip(data.users, data.targets)]
    return np.mean(np.asarray(hits) / np.array([len(items) for items in data.targets]))


def popular_rankings(popularity, history, k):
    ids = np.arange(len(popularity))
    ordered = np.lexsort((ids, -popularity))
    return [ordered[~np.isin(ordered, seen)][:k] for seen, _ in history]


def discounts(k):
    return 1 / np.log2(np.arange(2, k + 2))


def ranking_metrics(rankings, data, k):
    discount = discounts(k)
    ndcg, recall, hit_counts, lengths = [], [], [], []
    for user, targets in zip(data.users, data.targets):
        ranking = rankings[user][:k]
        hits = np.isin(ranking, targets)
        hit_count = np.count_nonzero(hits)
        hit_counts.append(hit_count)
        lengths.append(len(ranking))
        recall.append(hit_count / len(targets))
        ndcg.append(hits @ discount[:len(hits)] / discount[:min(k, len(targets))].sum())
    return dict(ndcg=np.mean(ndcg), recall=np.mean(recall), hits=sum(hit_counts), length=np.mean(lengths))


def grouped_ndcg(examples, scores, pairs, k, subset, mixed_only=True):
    result = []
    discount = discounts(k)
    for start, end in zip(examples.groups[:-1], examples.groups[1:]):
        if not subset[examples.users[start]]:
            continue
        labels = examples.labels[start:end]
        positives = np.count_nonzero(labels)
        if not positives or (mixed_only and positives == len(labels)):
            continue
        candidates = pairs.target[examples.pair_rows[start:end]]
        ordered = np.lexsort((candidates, -scores[start:end]))[:k]
        result.append(labels[ordered] @ discount[:len(ordered)] / discount[:min(k, positives)].sum())
    return np.asarray(result)


def attraction_comparison(examples, relevance_scores, attraction_scores, pairs, k, subset):
    values = []
    for label, scores in [('Релевантность', relevance_scores), ('Аттрактивность', attraction_scores)]:
        overall = grouped_ndcg(examples, scores, pairs, k, subset, mixed_only=False)
        mixed = grouped_ndcg(examples, scores, pairs, k, subset)
        values.append((label, len(overall), overall.mean(), len(mixed), mixed.mean()))
    return values
