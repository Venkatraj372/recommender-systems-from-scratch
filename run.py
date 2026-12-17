"""Train every recommender on train + validation, evaluate on each user's most recent movie (held out).

    python run.py            # ~2 min on CPU
Outputs: results.json, examples.md, plots/*.png
"""
import json
from pathlib import Path
import time

import numpy as np

from data import load_split
from metrics import beyond_accuracy, rank_metrics, top_k_excluding_seen
from models import EASE, ExplicitMF, ImplicitALS, ItemKNN, Popularity, Random

ROOT = Path(__file__).parent
# hyper-parameters chosen on the validation split (each user's second most recent movie)
MODELS = [Random(), Popularity(), ExplicitMF(factors=16, reg=10.0, iterations=10), ItemKNN(k=20, shrink=0.0),
          ImplicitALS(factors=128, reg=30.0, alpha=3.0, iterations=12), EASE(lam=300.0)]
DEMO_TITLES = ["Toy Story (1995)", "Godfather, The (1972)", "Matrix, The (1999)", "Titanic (1997)",
               "Silence of the Lambs, The (1991)"]


def buckets(values, edges, labels):
    return np.select([values < e for e in edges] + [np.ones_like(values, bool)], labels, default="")


def main():
    t0 = time.time()
    s = load_split()
    full = s.train_plus_val()
    X = s.matrix(full)
    R = s.matrix(full, values="rating")
    users = np.arange(s.n_users)
    target = s.test.set_index("u").loc[users, "i"].to_numpy()
    pop = np.asarray(X.sum(axis=0)).ravel()
    activity = np.asarray(X.sum(axis=1)).ravel()
    pop_rank = np.argsort(np.argsort(-pop))
    user_bucket = buckets(activity, [50, 200], ["light (<50 movies)", "medium (50-199)", "heavy (200+)"])
    target_bucket = buckets(pop_rank[target], [37, 370], ["top 1% (blockbusters)", "top 1-10%", "long tail (other 90%)"])
    print(f"{s.n_users:,} users | {s.n_items:,} movies | {X.nnz:,} training interactions")

    results = {"data": {"users": s.n_users, "movies": s.n_items, "train_interactions": int(X.nnz),
                        "test": "each user's most recent movie, ranked against every movie they haven't seen"},
               "models": {}}
    top10 = {}
    for m in MODELS:
        t = time.time()
        m.fit(X, ratings=R)
        fit_s = time.time() - t
        tk = top_k_excluding_seen(m, users, X, k=10)
        top10[m.name] = tk
        metrics, hit = rank_metrics(tk, target)
        row = {**metrics, **beyond_accuracy(tk, pop, s.n_items), "train_seconds": round(fit_s, 1),
               "hit_rate_by_user_activity": {b: round(float(hit[user_bucket == b].mean()), 4)
                                             for b in np.unique(user_bucket)},
               "hit_rate_by_target_popularity": {b: round(float(hit[target_bucket == b].mean()), 4)
                                                 for b in np.unique(target_bucket)}}
        if isinstance(m, ExplicitMF):
            row["test_rmse"] = round(float(np.sqrt(np.mean((m.predict(s.test.u.to_numpy(), s.test.i.to_numpy())
                                                             - s.test.rating) ** 2))), 4)
            row["global_mean_rmse"] = round(float(np.sqrt(np.mean((R.data.mean() - s.test.rating) ** 2))), 4)
        results["models"][m.name] = row
        print(f"  {m.name:22s} HR@10 {row['hit_rate@10']:.4f}  NDCG@10 {row['ndcg@10']:.4f}  "
              f"coverage {row['coverage']:.1%}  ({fit_s:.1f}s)")
    results["test_targets"] = {"share_blockbusters": round(float(np.mean(target_bucket == "top 1% (blockbusters)")), 4),
                               "share_long_tail": round(float(np.mean(target_bucket == "long tail (other 90%)")), 4),
                               "users_by_activity": {b: int((user_bucket == b).sum()) for b in np.unique(user_bucket)}}

    ease = next(m for m in MODELS if isinstance(m, EASE))
    title_idx = {t: i for i, t in enumerate(s.titles)}
    results["similar_movies_ease"] = {}
    for t in DEMO_TITLES:
        i = title_idx.get(t)
        if i is not None:
            results["similar_movies_ease"][t] = [s.titles[j] for j in np.argsort(-ease.B[i])[:5]]
    results["example_users"] = []
    for u in (0, 1, 9):
        hist = full[full.u == u].sort_values(["timestamp", "i"]).i.tolist()[-5:]
        results["example_users"].append({
            "user": int(u), "recently_watched": [s.titles[i] for i in hist], "next_movie_actually_watched": s.titles[target[u]],
            "recommendations": {name: [s.titles[i] for i in top10[name][u][:5]] for name in ("Popularity", "MF on star ratings", "EASE")}})
    (ROOT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_examples(results)
    from plots import make_plots
    make_plots(results)
    print(f"saved results.json, examples.md, plots/ ({time.time() - t0:.0f}s)")


def write_examples(r):
    lines = ["# What each recommender suggests", "", "## 'Because you watched…' (EASE item-to-item weights)", ""]
    for t, sims in r["similar_movies_ease"].items():
        lines.append(f"- **{t}** → {', '.join(sims)}")
    lines += ["", "## Example users (top 5 recommendations)", ""]
    for e in r["example_users"]:
        lines += [f"### User {e['user'] + 1}", f"- recently watched: {', '.join(e['recently_watched'])}",
                  f"- **actually watched next:** {e['next_movie_actually_watched']}"]
        for name, recs in e["recommendations"].items():
            lines.append(f"- *{name}:* {', '.join(recs)}")
        lines.append("")
    (ROOT / "examples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
