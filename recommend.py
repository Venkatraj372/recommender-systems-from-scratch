"""Try the EASE recommender yourself.

    python recommend.py --movie "Toy Story"            # movies similar to a title
    python recommend.py --user 1                        # recommendations for MovieLens user 1
    python recommend.py --liked "Matrix" "Alien" "Terminator 2"   # a new user: recommendations from 3 liked movies
"""
import argparse

import numpy as np
from scipy import sparse

from data import load_split
from models import EASE


def find(titles, query):
    q = query.lower()
    hits = [i for i, t in enumerate(titles) if q in t.lower()]
    if not hits:
        raise SystemExit(f"No movie matching '{query}'")
    return min(hits, key=lambda i: len(titles[i]))       # shortest match: "Matrix" -> "Matrix, The (1999)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movie")
    ap.add_argument("--user", type=int)
    ap.add_argument("--liked", nargs="+")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    s = load_split()
    X = s.matrix(s.train_plus_val())
    model = EASE(lam=300.0).fit(X)

    if args.movie:
        i = find(s.titles, args.movie)
        print(f"\nBecause you watched {s.titles[i]}:")
        for r, j in enumerate(np.argsort(-model.B[i])[:args.k], 1):
            print(f"  {r:2d}. {s.titles[j]}")
    if args.user:
        u = args.user - 1
        seen = set(X[u].indices)
        scores = model.score(np.array([u]))[0]
        scores[list(seen)] = -np.inf
        print(f"\nUser {args.user} has rated {len(seen)} movies. Recommended:")
        for r, j in enumerate(np.argsort(-scores)[:args.k], 1):
            print(f"  {r:2d}. {s.titles[j]}")
    if args.liked:
        ids = [find(s.titles, q) for q in args.liked]
        print("\nYou liked: " + ", ".join(s.titles[i] for i in ids))
        x = sparse.csr_matrix((np.ones(len(ids)), ([0] * len(ids), ids)), shape=(1, s.n_items))
        scores = np.asarray(x @ model.B).ravel()
        scores[ids] = -np.inf
        for r, j in enumerate(np.argsort(-scores)[:args.k], 1):
            print(f"  {r:2d}. {s.titles[j]}")


if __name__ == "__main__":
    main()
