"""MovieLens 1M: 1,000,209 ratings (1-5 stars) from 6,040 users on 3,706 movies, collected 2000-2003.

Downloaded at run time (GroupLens licence: research use, no redistribution), from a GitHub mirror:
github.com/khanhnamle1994/movielens.

Split (leave-last-out by time, the standard for next-item recommendation):
  test       = each user's most recent movie
  validation = their second most recent (for tuning)
  train      = everything before
"""
from dataclasses import dataclass
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy import sparse

BASE = "https://raw.githubusercontent.com/khanhnamle1994/movielens/master/"
DATA = Path(__file__).parent / "data"


def _get(name):
    p = DATA / name
    if not p.exists():
        DATA.mkdir(exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(BASE + name, p)
    return p


def load_raw():
    r = pd.read_csv(_get("ratings.csv"), sep="\t", usecols=["user_id", "movie_id", "rating", "timestamp"])
    m = pd.read_csv(_get("movies.csv"), sep="\t", usecols=["movie_id", "title", "genres"], encoding="latin-1")
    return r, m


@dataclass
class Split:
    n_users: int
    n_items: int
    train: pd.DataFrame          # columns u, i, rating, timestamp (0-based ids)
    val: pd.DataFrame            # one row per user
    test: pd.DataFrame           # one row per user
    titles: list                 # item index -> "Title (year)"
    genres: list
    item_ids: np.ndarray         # item index -> MovieLens movie_id

    def matrix(self, df=None, values=None):
        df = self.train if df is None else df
        v = np.ones(len(df), dtype=np.float32) if values is None else df[values].to_numpy(np.float32)
        return sparse.csr_matrix((v, (df.u.to_numpy(), df.i.to_numpy())), shape=(self.n_users, self.n_items))

    def train_plus_val(self):
        return pd.concat([self.train, self.val], ignore_index=True)


def load_split():
    r, m = load_raw()
    users = np.sort(r.user_id.unique())
    items = np.sort(r.movie_id.unique())
    r["u"] = np.searchsorted(users, r.user_id)
    r["i"] = np.searchsorted(items, r.movie_id)
    # ties in timestamp are common (users rated many movies in one session): break them deterministically
    r = r.sort_values(["u", "timestamp", "i"]).reset_index(drop=True)
    pos_from_end = r.groupby("u").cumcount(ascending=False)
    test, val, train = r[pos_from_end == 0], r[pos_from_end == 1], r[pos_from_end >= 2]
    info = m.set_index("movie_id").reindex(items)
    return Split(len(users), len(items), train[["u", "i", "rating", "timestamp"]].reset_index(drop=True),
                 val[["u", "i", "rating", "timestamp"]].reset_index(drop=True),
                 test[["u", "i", "rating", "timestamp"]].reset_index(drop=True),
                 info.title.fillna("?").tolist(), info.genres.fillna("").tolist(), items)
