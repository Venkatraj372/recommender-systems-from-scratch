# Day 20 / 30: Recommender Systems from Scratch: Why the Netflix Prize Approach Loses to Popularity

"Because you watched…" engines drive Netflix, Amazon, Spotify, Swiggy and YouTube. This project builds **six recommenders from scratch** (numpy and scipy only) and tests them the way it matters in production: **can you predict the next movie a user actually watches**, out of every movie they haven't seen?

**Data:** [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), 1,000,209 ratings from 6,040 users on 3,706 movies. **Test:** hide each user's most recent movie and rank all ~3,700 unseen movies; did the hidden one make the top 10? (Full ranking, no sampled-negative shortcut.) Runs on a laptop CPU in under a minute.

Part of my **30 Days of AI** series. Previous: [Day 14 semantic search](https://github.com/Venkatraj372/semantic-search-insurance-qa) · [Day 19 drift monitoring](https://github.com/Venkatraj372/model-drift-monitoring) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## The models ([`models.py`](models.py))

| Model | Idea | Learns from |
|---|---|---|
| Random | — | — |
| **Popularity** | Recommend the most-watched movies to everyone | Counts |
| **MF on star ratings** | Netflix Prize style: predict a user's star rating with biases + latent factors (ALS) | Star ratings |
| **Item-kNN** | "People who watched X also watched Y": cosine similarity between movies | Who watched what |
| **Implicit ALS** | Matrix factorisation where *every* cell counts: watched = positive, unwatched = weak negative (Hu, Koren & Volinsky 2008) | Who watched what |
| **EASE** | One closed-form solution: B = I − P / diag(P) with P = (XᵀX + λI)⁻¹. Every movie predicts every other movie (Steck 2019) | Who watched what |

Hyper-parameters were tuned on each user's second-to-last movie, then everything was retrained and tested on the last one.

## Results

![Accuracy vs coverage](plots/accuracy_vs_coverage.png)

| Model | **Hit rate@10** | NDCG@10 | Catalogue coverage | From the top-1% blockbusters | Train time |
|---|---|---|---|---|---|
| Random | 0.3% | 0.001 | 95.8% | 0.6% | — |
| Popularity | 3.5% | 0.017 | 5.3% | 93.6% | 0 s |
| MF on star ratings | **2.0%** | 0.009 | 20.3% | 20.3% | 3 s |
| Item-kNN | 6.4% | 0.032 | 17.6% | 53.4% | 1 s |
| Implicit ALS | 8.8% | 0.045 | 41.4% | 20.4% | 35 s |
| **EASE** | **9.9%** | **0.049** | 37.6% | 26.0% | **3 s** |

### What I learned

**1. Predicting stars ≠ recommending.** The Netflix-Prize-style model has a **test RMSE of 0.906**, 22% better than guessing the average rating (1.168). But as a recommender it scored **2.0%, worse than plain popularity (3.5%)**. It recommends what you'd *rate* highly if you watched it, not what you'd *choose* to watch: *Song of Freedom (1936)*, *Mamma Roma (1962)*, *The Apple (1998)*… to almost everyone. Whether someone watches a movie at all is the strongest signal, and rating-only models throw it away.

**2. A one-line closed-form model won.** EASE, a single 3,706 × 3,706 matrix inverse with no training loop, hit **9.9% in 3 seconds**: 2.8x popularity, and better than implicit ALS, which needs 12 rounds of alternating optimisation.

**3. Popularity looks fine on blockbusters and is useless everywhere else.**

![Who it works for](plots/who_it_works_for.png)

| Next movie was… | Share of test cases | Popularity | EASE |
|---|---|---|---|
| a top-1% blockbuster | 7% | 49.5% | 40.2% |
| in the top 1–10% | 33% | 0.5% | **16.4%** |
| long tail (the other 90%) | 60% | **0.0%** | 2.8% |

60% of the next movies people watched were outside the top 10% of the catalogue. Popularity can never recommend those.

**4. Heavy users are the hardest to predict.** EASE hit 17.4% for light users (<50 ratings) but only 4.8% for heavy users (200+). Heavy users have already watched the obvious picks, so their next movie is more niche. "More data per user = easier" isn't true for next-item prediction.

**5. It learns genuine taste structure with no metadata** (no genres or plots, just who watched what):

| Because you watched… | EASE suggests |
|---|---|
| Toy Story (1995) | Toy Story 2, A Bug's Life, Aladdin, Babe, Groundhog Day |
| The Godfather (1972) | The Godfather Part II, Part III, Star Wars, One Flew Over the Cuckoo's Nest, Casablanca |
| The Matrix (1999) | Terminator 2, Saving Private Ryan, Jurassic Park, The Fugitive, The Fifth Element |
| *Liked* The Matrix + Alien + Terminator 2 | The Terminator, Aliens, Total Recall, Star Wars, Jurassic Park |

More in [`examples.md`](examples.md). For example, a user whose recent history was Disney animation got Lion King and Sleeping Beauty from EASE, and Star Wars and Jurassic Park from popularity.

### Caveats
- The hit rates look small because this is the strict version: one hidden movie, ranked against *every* unseen movie. Many papers sample 100 negatives instead, which inflates the numbers and can even change which model "wins".
- Order inside a user's history isn't used. Sequential models (GRU4Rec, SASRec, transformers) model "what comes next" directly and are the natural next step.
- MovieLens is an old, dense, US dataset. Real systems also handle cold-start items, time, context and business rules.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

pytest -q                                          # 9 tests on synthetic data
python run.py                                      # downloads MovieLens 1M (~38 MB), ~1 min on CPU
python recommend.py --movie "Toy Story"
python recommend.py --liked "Matrix" "Alien" "Terminator 2"
python recommend.py --user 1
```

## Files

| File | What it does |
|---|---|
| `models.py` | Random, Popularity, Item-kNN, EASE, Implicit ALS, explicit MF, from scratch |
| `metrics.py` | Full-catalogue top-k (never recommends what you've seen), hit rate, NDCG, coverage, popularity bias |
| `data.py` | MovieLens 1M loader, leave-last-out split by time |
| `run.py` | Trains and evaluates everything; breakdowns by user activity and movie popularity |
| `recommend.py` | "Movies like X", "recommend for user N", or recommendations from movies you liked |
| `plots.py`, `test_recommenders.py`, `CONCEPTS.md` | Charts, tests, notes and interview questions |

MovieLens data © GroupLens Research, University of Minnesota (Harper & Konstan, 2015). It's downloaded at run time and not included in this repo.
