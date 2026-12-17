"""Tests for the recommenders and metrics on tiny synthetic data (no downloads)."""
import numpy as np
import pytest
from scipy import sparse

from metrics import beyond_accuracy, rank_metrics, top_k_excluding_seen
from models import EASE, ExplicitMF, ImplicitALS, ItemKNN, Popularity

# two taste groups: users 0-5 watch items 0-3, users 6-11 watch items 4-7; item 8 is watched by everyone
rows, cols = [], []
for u in range(12):
    group = range(0, 4) if u < 6 else range(4, 8)
    for i in list(group) + [8]:
        if not (u in (0, 6) and i in (3, 7)):              # hold out item 3 for user 0, item 7 for user 6
            rows.append(u)
            cols.append(i)
X = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(12, 9))


@pytest.mark.parametrize("model", [ItemKNN(k=5), EASE(lam=1.0), ImplicitALS(factors=4, reg=0.1, alpha=5, iterations=10)])
def test_models_recommend_within_the_users_taste_group(model):
    model.fit(X)
    top = top_k_excluding_seen(model, np.array([0, 6]), X, k=1)
    assert top[0, 0] == 3 and top[1, 0] == 7


def test_popularity_scores_every_user_the_same():
    sc = Popularity().fit(X).score(np.array([0, 6]))
    assert np.array_equal(sc[0], sc[1]) and sc[0].argmax() == 8


def test_seen_items_are_never_recommended():
    m = EASE(lam=1.0).fit(X)
    top = top_k_excluding_seen(m, np.arange(12), X, k=3)
    for u in range(12):
        assert not set(top[u]) & set(X[u].indices)


def test_ease_diagonal_is_zero():
    assert np.allclose(np.diag(EASE(lam=1.0).fit(X).B), 0)


def test_explicit_mf_fits_ratings():
    R = sparse.csr_matrix((np.where(np.array(cols) == 8, 1.0, 5.0), (rows, cols)), shape=(12, 9))
    m = ExplicitMF(factors=2, reg=0.1, iterations=10).fit(X, ratings=R)
    pred = m.predict(np.array(rows), np.array(cols))
    assert np.sqrt(np.mean((pred - R.data) ** 2)) < 0.5


def test_rank_metrics():
    topk = np.array([[5, 1, 2], [9, 8, 7], [0, 1, 2]])
    m, hit = rank_metrics(topk, np.array([5, 7, 4]), k=3)
    assert list(hit) == [True, True, False]
    assert m["hit_rate@3"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["ndcg@3"] == pytest.approx((1 + 1 / np.log2(4)) / 3, abs=1e-4)


def test_coverage_and_popularity_bias():
    pop = np.arange(200, 0, -1).astype(float)              # item 0 most popular
    b = beyond_accuracy(np.array([[0, 1], [0, 1]]), pop, 200)
    assert b["coverage"] == 0.01 and b["share_from_top_1pct_movies"] == 1.0
