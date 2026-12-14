from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Pairs:
    source: np.ndarray
    target: np.ndarray
    indptr: np.ndarray
    features: np.ndarray
    lexical: np.ndarray
    semantic: np.ndarray
    fusion: np.ndarray


def top_indices(scores, limit):
    ids = np.flatnonzero(np.isfinite(scores))
    order = np.lexsort((ids, -scores[ids]))
    return ids[order[:limit]]


def tfidf(texts, ngram_range, max_features):
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=2, max_df=0.35,
                                 max_features=max_features, sublinear_tf=True,
                                 dtype=np.float32, strip_accents=None)
    return vectorizer.fit_transform(texts)


def build_pairs(likes, seen, text_vectors, title_vectors, embeddings, vae_factors, quotas, block_size):
    source_factors, target_factors, vae_bias = vae_factors
    popularity = likes.getnnz(axis=0).astype(np.float32)
    views = seen.getnnz(axis=0)
    source_ids, target_ids, features, lexical, semantic, fusion = [], [], [], [], [], []
    for start in range(0, likes.shape[1], block_size):
        stop = min(start + block_size, likes.shape[1])
        from_item = likes[:, start:stop].T.tocsr()
        from_seen = seen[:, start:stop].T.tocsr()
        co_like = (from_item @ likes).toarray()
        co_exposure = (from_item @ seen).toarray()
        reverse_exposure = (from_seen @ likes).toarray()
        cosine = co_like / np.sqrt(popularity[start:stop, None] * popularity[None, :]).clip(min=1)
        tfidf_scores = (text_vectors[start:stop] @ text_vectors.T).toarray()
        vae_scores = source_factors[start:stop] @ target_factors

        for index, item in enumerate(range(start, stop)):
            co_like_candidates = cosine[index].copy()
            co_like_candidates[(co_like[index] <= 0)] = -np.inf
            co_like_candidates[item] = -np.inf
            vae_candidates = vae_scores[index] + 0.35 * vae_bias
            vae_candidates[item] = -np.inf
            text_candidates = tfidf_scores[index].copy()
            text_candidates[text_candidates <= 0] = -np.inf
            text_candidates[item] = -np.inf
            lists = [top_indices(scores, quota) for scores, quota in
                     zip((co_like_candidates, vae_candidates, text_candidates), quotas)]
            candidates = np.unique(np.concatenate(lists)).astype(np.int32)
            fused = np.zeros(len(candidates), dtype=np.float32)
            for matched, weight in zip(lists, (1.0, 1.0, 0.65)):
                fused[np.searchsorted(candidates, matched)] += weight / (20 + np.arange(1, len(matched) + 1))
            exposure = co_exposure[index, candidates]
            reverse = reverse_exposure[index, candidates]
            both_liked = co_like[index, candidates]
            ctr = (popularity[candidates] + 1) / (views[candidates] + 10)
            feature_row = np.column_stack([
                np.log1p(both_liked), cosine[index, candidates],
                (both_liked + 2 * ctr) / (popularity[item] + 2), np.log1p(exposure),
                (both_liked + 8 * ctr) / (exposure + 8),
                (both_liked + 8 * (popularity[item] + 1) / (views[item] + 10)) / (reverse + 8),
                np.full(len(candidates), np.log1p(popularity[item])),
                np.log1p(popularity[candidates]), ctr,
                vae_scores[index, candidates], vae_scores[index, candidates] + vae_bias[candidates],
                tfidf_scores[index, candidates], fused,
            ]).astype(np.float32)
            label_lexical = (title_vectors[item] @ title_vectors[candidates].T).toarray().ravel()
            label_semantic = embeddings[candidates] @ embeddings[item]
            source_ids.append(np.full(len(candidates), item, dtype=np.int32))
            target_ids.append(candidates)
            features.append(feature_row)
            lexical.append(label_lexical)
            semantic.append(label_semantic)
            fusion.append(fused)
    indptr = np.cumsum([0, *(len(row) for row in target_ids)], dtype=np.int32)
    return Pairs(np.concatenate(source_ids), np.concatenate(target_ids), indptr,
                 np.concatenate(features), np.concatenate(lexical), np.concatenate(semantic),
                 np.concatenate(fusion))
