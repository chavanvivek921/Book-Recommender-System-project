# Week 2 | Hybrid book recommendations

The selected hybrid found at least one highly rated test book for **39 of 500 readers**, compared with 28 for user KNN and 20 for popularity. This is a useful relative gain, but most readers still received no measured hit. Unrated suggestions may also be relevant.

## Experimental design

We randomized the 1,030,986 unique reader–edition pairs with seed 708. Training used 721,690 pairs, validation 206,197 and testing 103,099. No timestamps were available. This split tests hidden interactions, with no claim about future reading. The fixed 270,928-edition catalog supplies metadata to all splits. All behavior features, including popularity, came from training only. We selected weights on validation, evaluated the frozen models on test, then refitted on all rows solely for inference.

## Ranking

We sampled 500 readers without replacement from each split's eligible population (seeds 709 and 710). Eligibility required at least one explicit score of 8 or higher in that split. We scored the full catalog excluding training pairs. Among the 10,554 eligible test readers, 104 of the 500 sampled readers had no training history. These readers received the popularity fallback. This sample is a single comparison and small differences may reflect sampling noise.

Model | Precision@10 | Recall@10 | NDCG@10 | Hit rate
---|---:|---:|---:|---:
Popularity | 0.42% | 2.45% | 0.0155 | 4.0%
SVD | 0.20% | 1.15% | 0.0068 | 2.0%
User KNN | 0.56% | 3.41% | 0.0246 | 5.6%
Item KNN | 0.20% | 1.61% | 0.0126 | 2.0%
Content | 0.40% | 2.66% | 0.0157 | 3.8%
**Hybrid** | **0.82%** | **5.10%** | **0.0358** | **7.8%**

The winning validation blend uses 50% text similarity, 20% item KNN, 15% user KNN, 10% SVD and 5% log popularity. Each component is scaled to its maximum unseen score for that reader. Content uses hashed title terms, author and publisher with inverse document frequency weights. Item KNN uses up to ten high-weight seeds per reader to bound cost. Sparse singular value decomposition uses 16 factors. Implicit events contribute weak positive evidence. Previously seen ISBNs are excluded even when explicitly rated low. Editions of the same title may appear separately.

## Explicit rating prediction

Across all 38,279 explicit test scores, the selected predictor had RMSE **1.5898**, MAE **1.2167**, rounded exact accuracy **28.45%** and **51.42%** within one point. The global mean baseline had RMSE 1.8331. Reader and item biases reduced this to 1.6187. Adding author preference reduced it to 1.5898. The validation-selected residual SVD multiplier of 0.05 contributed less than 0.00001 RMSE compared with the author model alone. The practical gain came from author preferences. Accuracy here measures rating agreement, separate from top-ten relevance.

![Held-out model comparison](test_comparison.png)

See [split details](split.csv), [validation ranking](validation_ranking.csv), [validation ratings](validation_ratings.csv), [test ranking](test_ranking.csv) and [test ratings](test_ratings.csv) for the complete measurements.

## F1 and coverage

At ten suggestions the hybrid achieved macro F1 of 1.3234% and reached 1.2125% of 270,928 catalog editions across the 500 test readers. Coverage depends on the sample size. With only 5,000 recommendation slots the maximum possible coverage in this sample was 1.85%.

## Tutorial benchmarks by title

[Top 50 by tutorial score](Top_50_Tutorial.csv) uses at least 250 interactions per exact title. It reproduces the tutorial average including zeros. Harry Potter and the Prisoner of Azkaban (Book 3) leads at 5.853 across 428 records. This score mixes implicit activity and preference. [Top 50 by explicit mean](Top_50_Explicit.csv) uses the same activity threshold and averages only scores from 1 to 10. The Two Towers leads at 9.331 across 136 explicit ratings from 260 interactions. All original ISBNs remain in the hybrid.

Training on the 70% split produced 217 titles and 526 readers after filtering. For each of 3,014 readers with a high-scoring seed and a new high-scoring test title, the evaluation excluded every title seen in training. It compared the four best remaining neighbors with the four best remaining popularity picks. The test targets included titles outside the pivot.

Model | Precision@4 | Recall@4 | F1@4 | NDCG@4 | Hit rate | Titles reached
---|---:|---:|---:|---:|---:|---:
Popularity | 0.722% | 1.146% | 0.714% | 0.01189 | 2.72% | 14
Cosine | 0.888% | 1.666% | 0.972% | 0.01717 | 3.25% | 213

Cosine reached 0.088% of 242,082 distinct catalog titles. This benchmark has different readers, units and list lengths from the hybrid. Its metrics are not directly comparable. Title grouping can conflate unrelated books. In the tutorial pivot, absent scores and implicit activity both map to zero.

The final refit found 186 titles eligible for popularity. Of 811 readers above 200 records, 810 remained after requiring at least 50 records per title. The pivot has 706 titles and 810 readers. Cosine similarities form a 706 × 706 matrix. [Six tested inputs](Examples.csv) each returned four different recommendations. These examples demonstrate inference, separate from the holdout scores.
