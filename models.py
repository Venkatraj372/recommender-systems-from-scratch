"""Six recommenders, from scratch with numpy / scipy. Each has fit(X) and score(users) -> (n_users, n_items).

X is the user x item matrix of training interactions (1 = the user rated the movie, any star value),
except ExplicitMF, which fits the star ratings themselves.
"""
import numpy as np
from scipy import sparse


class Random:
    name = "Random"

    def fit(self, X, **_):
        self.n_items = X.shape[1]
        return self

    def score(self, users):
        return np.random.default_rng(0).random((len(users), self.n_items), dtype=np.float32)


class Popularity:
    """Recommend the most-watched movies to everyone. The baseline every recommender must beat."""
    name = "Popularity"

    def fit(self, X, **_):
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self.pop, (len(users), 1))


class ItemKNN:
    """'People who watched X also watched Y': cosine similarity between item columns, keep the top-k neighbours,
    score = sum of similarities to the items the user has watched."""
    name = "Item-kNN"

    def __init__(self, k=200, shrink=10.0):
        self.k, self.shrink = k, shrink

    def fit(self, X, **_):
        X = X.tocsc().astype(np.float32)
        co = (X.T @ X).toarray()
        norms = np.sqrt(np.diag(co))
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-8)
        np.fill_diagonal(sim, 0.0)
        if self.k < sim.shape[1]:                         # keep only each item's k most similar items
            idx = np.argpartition(-sim, self.k, axis=1)[:, self.k:]
            np.put_along_axis(sim, idx, 0.0, axis=1)
        self.sim, self.X = sim.astype(np.float32), X.tocsr()
        return self

    def score(self, users):
        return np.asarray(self.X[users] @ self.sim)


class EASE:
    """Embarrassingly Shallow AutoEncoder (Steck, 2019). Closed form, one matrix inverse:
        P = (XᵀX + λI)⁻¹,   B = I − P / diag(P),   diag(B) = 0,   scores = X B
    Learns how every item predicts every other item, with no hidden layer and no training loop."""
    name = "EASE"

    def __init__(self, lam=500.0):
        self.lam = lam

    def fit(self, X, **_):
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        np.fill_diagonal(B, 0.0)
        self.B, self.X = B.astype(np.float32), X.tocsr().astype(np.float32)
        return self

    def score(self, users):
        return np.asarray(self.X[users] @ self.B)


class ImplicitALS:
    """Matrix factorisation for implicit feedback (Hu, Koren & Volinsky 2008).
    Every (user, item) cell counts: watched = 1 with confidence 1 + alpha, not watched = 0 with confidence 1.
    Alternating least squares: fix item vectors, solve each user exactly, then swap."""
    name = "Implicit ALS"

    def __init__(self, factors=64, reg=0.1, alpha=10.0, iterations=12, seed=0):
        self.f, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iterations, seed

    def _solve(self, R, Y):
        """For every row r of R: argmin_x  Σ_j c_rj (p_rj − x·y_j)² + reg·|x|²  (the YᵀY trick keeps it fast)."""
        YtY = Y.T @ Y
        out = np.zeros((R.shape[0], self.f), dtype=np.float64)
        I = np.eye(self.f) * self.reg
        for r in range(R.shape[0]):
            idx = R.indices[R.indptr[r]:R.indptr[r + 1]]
            if len(idx) == 0:
                continue
            Yi = Y[idx]
            A = YtY + self.alpha * (Yi.T @ Yi) + I
            b = (1 + self.alpha) * Yi.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, X, verbose=False, **_):
        rng = np.random.default_rng(self.seed)
        X = X.tocsr()
        Xt = X.T.tocsr()
        self.U = rng.normal(0, 0.01, (X.shape[0], self.f))
        self.V = rng.normal(0, 0.01, (X.shape[1], self.f))
        for it in range(self.iters):
            self.U = self._solve(X, self.V)
            self.V = self._solve(Xt, self.U)
            if verbose:
                print(f"    ALS iteration {it + 1}/{self.iters}")
        return self

    def score(self, users):
        return (self.U[users] @ self.V.T).astype(np.float32)


class ExplicitMF:
    """Netflix-Prize style: predict the STAR RATING with user/item biases + factors, trained by ALS on the
    observed ratings only. Good at RMSE. But ranking all movies by predicted stars is a different job:
    it never learns which movies a user would choose to watch at all."""
    name = "MF on star ratings"

    def __init__(self, factors=32, reg=5.0, iterations=10, seed=0):
        self.f, self.reg, self.iters, self.seed = factors, reg, iterations, seed

    def fit(self, X, ratings=None, **_):
        R = ratings.tocsr().astype(np.float64)
        self.mu = R.data.mean()
        rng = np.random.default_rng(self.seed)
        nu, ni = R.shape
        self.U = rng.normal(0, 0.1, (nu, self.f))
        self.V = rng.normal(0, 0.1, (ni, self.f))
        self.bu, self.bi = np.zeros(nu), np.zeros(ni)
        Rt = R.T.tocsr()
        for _ in range(self.iters):
            self._half(R, self.U, self.bu, self.V, self.bi)
            self._half(Rt, self.V, self.bi, self.U, self.bu)
        return self

    def _half(self, R, X, bx, Y, by):
        """Solve [x_r, b_r] for every row r on its observed entries (ridge regression with a bias column)."""
        I = np.eye(self.f + 1) * self.reg
        I[-1, -1] = self.reg * 0.1
        for r in range(R.shape[0]):
            s, e = R.indptr[r], R.indptr[r + 1]
            if s == e:
                continue
            idx, y = R.indices[s:e], R.data[s:e] - self.mu - by[R.indices[s:e]]
            Z = np.hstack([Y[idx], np.ones((len(idx), 1))])
            sol = np.linalg.solve(Z.T @ Z + I, Z.T @ y)
            X[r], bx[r] = sol[:-1], sol[-1]

    def predict(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + np.sum(self.U[u] * self.V[i], axis=1)

    def score(self, users):
        return (self.mu + self.bu[users, None] + self.bi[None, :] + self.U[users] @ self.V.T).astype(np.float32)
