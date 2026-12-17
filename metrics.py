"""Ranking metrics over the FULL catalogue (every movie the user hasn't seen is a candidate).

hit_rate@k   is the held-out movie in the top k?
ndcg@k       1 / log2(rank + 1) if it is (rank 1 = 1.0, rank 10 ≈ 0.29), else 0
coverage@k   share of the catalogue that gets recommended to at least one user
popularity   how mainstream the recommendations are (share of recommendations from the 1% most-watched movies)
"""
import numpy as np


def top_k_excluding_seen(model, users, seen, k=10, batch=1024):
    out = np.zeros((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        sc = model.score(u).astype(np.float32, copy=True)
        rows, cols = seen[u].nonzero()
        sc[rows, cols] = -np.inf                      # never recommend what they've already watched
        idx = np.argpartition(-sc, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sc, idx, axis=1), axis=1)
        out[s:s + batch] = np.take_along_axis(idx, order, axis=1)
    return out


def rank_metrics(topk, targets, k=10):
    hits = topk[:, :k] == targets[:, None]
    hit = hits.any(axis=1)
    pos = hits.argmax(axis=1)
    ndcg = np.where(hit, 1.0 / np.log2(pos + 2), 0.0)
    return {f"hit_rate@{k}": round(float(hit.mean()), 4), f"ndcg@{k}": round(float(ndcg.mean()), 4)}, hit


def beyond_accuracy(topk, item_popularity, n_items):
    top1pct = set(np.argsort(-item_popularity)[: max(1, n_items // 100)])
    recs = topk.ravel()
    return {"coverage": round(len(np.unique(recs)) / n_items, 4),
            "share_from_top_1pct_movies": round(float(np.mean([r in top1pct for r in recs])), 4),
            "avg_popularity_rank": round(float(np.mean(np.argsort(np.argsort(-item_popularity))[recs])), 1)}
