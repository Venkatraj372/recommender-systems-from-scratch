# Day 20: Core concepts

## 1. Explicit vs implicit feedback
- **Explicit:** ratings and likes. Rare, biased (people rate what they chose to watch), and it says nothing about what they skipped.
- **Implicit:** views, clicks, purchases, watch time. Abundant, but there are no true negatives: an unwatched item could be disliked *or* undiscovered.
- **Missing not at random:** what someone chose to watch is itself the strongest signal. Rating-only models ignore it, which is why the Netflix Prize (RMSE) era gave way to top-N ranking.

## 2. Collaborative filtering
- **Neighbourhood methods:** item-item (Amazon, 2003) or user-user similarity (cosine, Jaccard), with shrinkage for small overlaps.
- **Matrix factorisation:** users and items as k-dimensional vectors; score = dot product.
  - **Explicit MF:** fit the observed ratings (with biases); train with SGD or ALS.
  - **Implicit ALS:** a weighted loss over *all* cells: confidence 1 + α·count for watched items, 1 for unwatched ones. Solved by alternating exact least squares, using the YᵀY trick for speed.
  - **BPR:** pairwise ranking. A watched item should score above a sampled unwatched one.
- **Linear autoencoders (EASE, SLIM):** learn an item×item weight matrix. EASE has a closed form and is a famously strong baseline.
- **Deep / sequential:** NCF, two-tower models, GRU4Rec, SASRec / BERT4Rec (transformers over the history). They don't always beat well-tuned simple baselines (see the "reproducibility crisis" papers in recommender systems, e.g. Dacrema et al. 2019).

## 3. Evaluation
- **Split by time** (leave-last-out or a global time cut) to avoid training on the future.
- **Full ranking vs sampled metrics:** ranking against 100 sampled negatives inflates the numbers and can flip model comparisons (Krichene & Rendle 2020). Prefer full ranking.
- **Metrics:** HitRate / Recall@k, NDCG@k, MAP, MRR.
- **Beyond accuracy:** coverage, diversity, novelty, serendipity, popularity bias and fairness to item providers.
- **Offline ≠ online:** the final judge is an A/B test (click-through, watch time, retention), because recommendations change what users do.

## 4. Practical problems
- **Cold start:** new users get popularity or onboarding questions; new items need content features (text, images, metadata) or hybrid models.
- **Popularity bias and feedback loops:** recommending popular items makes them more popular. Counter with re-ranking for diversity or exploration (bandits).
- **Scale:** two-stage systems. Candidate generation (ANN over embeddings, as in Day 14) feeds a ranking model with many features (as in Day 16), then business rules.

## 5. Interview questions
1. Why did RMSE-optimised models lose favour for top-N recommendation?
2. Explicit vs implicit feedback: how does each change the loss function?
3. Explain implicit ALS. Why is it efficient?
4. What is EASE, and why can a linear model beat deep ones?
5. How do you evaluate a recommender offline? What's wrong with sampled metrics?
6. How do you handle cold-start users and items?
7. What is popularity bias, and how do you measure and reduce it?
8. How would you design a recommender for 100M users and 10M items?
