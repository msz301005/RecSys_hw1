from collections import Counter
import csv
from dataclasses import dataclass, field
import gzip
from hashlib import blake2b
from heapq import heappush, heapreplace
import json

import numpy as np
from scipy import sparse


@dataclass
class Counts:
    users: int = 0
    items: set = field(default_factory=set)
    ratings: Counter = field(default_factory=Counter)
    lengths: Counter = field(default_factory=Counter)

    def add(self, items, labels):
        self.users += bool(len(items))
        self.items.update(items)
        self.ratings.update(labels)
        self.lengths[len(items)] += 1

    def row(self, split):
        return (split, self.users, len(self.items), sum(self.ratings.values()),
                self.ratings[0], self.ratings[1])


@dataclass
class TrainingData:
    users: np.ndarray
    items: np.ndarray
    history: list
    fitting: list
    validation: list
    validation_likes: np.ndarray
    raw: Counts
    sample: Counts
    catalog: Counts
    eligible_users: int


def rows(path):
    csv.field_size_limit(32 * 1024**2)
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def ratings(field):
    return json.loads(field.replace("'", '"'))


def split_ratings(items, labels, user, seed):
    rng = np.random.default_rng([seed, int(user) & (2**64 - 1)])
    indices = []
    for label in (0, 1):
        matching = np.flatnonzero(labels == label)
        shuffled = rng.permutation(matching)
        bounds = [int(len(shuffled) * fraction) for fraction in (0.60, 0.85)]
        indices.append(np.split(shuffled, bounds))
    splits = []
    for zero, one in zip(*indices):
        chosen = np.sort(np.concatenate([zero, one]))
        splits.append((items[chosen], labels[chosen]))
    return splits


def in_catalog(items, labels, catalog):
    positions = np.searchsorted(catalog, items)
    mask = (positions < len(catalog)) & (catalog[positions.clip(max=len(catalog) - 1)] == items)
    return positions[mask].astype(np.int32), labels[mask]


def load_training(data_path, seed, user_limit, item_limit, min_per_label):
    raw, sample, catalog_counts = Counts(), Counts(), Counts()
    chosen_users = []
    eligible = 0
    for row in rows(data_path):
        user = int(row['userId'])
        train = ratings(row['trainRatings'])
        label_counts = Counter(train.values())
        raw.users += 1
        raw.items.update(train)
        raw.ratings.update(label_counts)
        raw.lengths[len(train)] += 1
        if min(label_counts[0], label_counts[1]) < min_per_label:
            continue
        eligible += 1
        digest = blake2b(f'{seed}:{user}'.encode(), digest_size=8).digest()
        priority = -int.from_bytes(digest, 'little')
        if len(chosen_users) >= user_limit and (priority, user) <= chosen_users[0][:2]:
            continue
        sorted_items = sorted((int(key), value) for key, value in train.items() if value in (0, 1))
        selected_items = np.fromiter((item for item, _ in sorted_items), dtype=np.int64)
        selected_labels = np.fromiter((label for _, label in sorted_items), dtype=np.uint8)
        entry = (priority, user, selected_items, selected_labels)
        if len(chosen_users) < user_limit:
            heappush(chosen_users, entry)
        else:
            heapreplace(chosen_users, entry)

    users = []
    splits = []
    liked = Counter()
    for _, user, items, labels in sorted(chosen_users, key=lambda entry: entry[1]):
        sample.add(items, labels)
        history, fitting, validation = split_ratings(items, labels, user, seed)
        liked.update(history[0][history[1] == 1])
        users.append(user)
        splits.append((history, fitting, validation))
    ordered = sorted(liked, key=lambda item: (-liked[item], item))[:item_limit]
    if not ordered:
        raise ValueError('No items have positive historical ratings')
    catalog = np.array(sorted(ordered), dtype=np.int64)
    history, fitting, validation = [], [], []
    validation_likes = []
    for parts in splits:
        encoded = [in_catalog(items, labels, catalog) for items, labels in parts]
        for items, labels in encoded:
            catalog_counts.items.update(items)
            catalog_counts.ratings.update(labels)
        catalog_counts.users += any(len(items) for items, _ in encoded)
        hist, fit, valid = encoded
        catalog_counts.lengths[len(hist[0])] += 1
        history.append(hist)
        fitting.append(fit)
        validation.append(valid)
        validation_likes.append(np.count_nonzero(parts[2][1]))
    return TrainingData(np.array(users), catalog, history, fitting, validation,
                        np.array(validation_likes), raw, sample, catalog_counts, eligible)


def load_metadata(path, catalog):
    positions = {item: index for index, item in enumerate(catalog)}
    titles = [''] * len(catalog)
    descriptions = [''] * len(catalog)
    for row in rows(path):
        index = positions.get(int(row['itemId']))
        if index is not None:
            titles[index] = ' '.join((row['title'] or '').split())
            descriptions[index] = ' '.join((row['content'] or '').split())[:1400]
    return titles, descriptions


def historical_matrix(history, n_items, label=None):
    selection = [items if label is None else items[labels == label] for items, labels in history]
    indptr = np.cumsum([0, *(len(items) for items in selection)], dtype=np.int32)
    columns = np.concatenate(selection)
    return sparse.csr_matrix((np.ones(len(columns), dtype=np.float32), columns, indptr),
                             shape=(len(history), n_items))


def known_history(data, final=False):
    if not final:
        return data.history
    known = []
    for parts in zip(data.history, data.fitting, data.validation):
        items = np.concatenate([items for items, _ in parts])
        labels = np.concatenate([labels for _, labels in parts])
        order = np.argsort(items)
        known.append((items[order], labels[order]))
    return known


def load_test(data_path, data):
    user_indices = {user: index for index, user in enumerate(data.users)}
    original, sample, catalog = Counts(), Counts(), Counts()
    test = [None] * len(data.users)
    test_likes = np.zeros(len(data.users), dtype=np.int32)
    for row in rows(data_path):
        values = ratings(row['testRatings'])
        original.add(values, values.values())
        user = user_indices.get(int(row['userId']))
        if user is None:
            continue
        raw_items = np.fromiter((int(key) for key in values), dtype=np.int64)
        labels = np.fromiter(values.values(), dtype=np.uint8)
        sample.add(raw_items, labels)
        test_likes[user] = np.count_nonzero(labels == 1)
        items, labels = in_catalog(raw_items, labels, data.items)
        test[user] = (items, labels)
        catalog.add(items, labels)
    if any(entry is None for entry in test):
        raise ValueError('Missing test record for a sampled user')
    return test, test_likes, original, sample, catalog
