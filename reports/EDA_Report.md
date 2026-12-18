# Week 1 | Linked readers and editions

92,100 users × 269,726 editions give 24,841,764,600 possible pairs. With 1,030,986 unique interactions the matrix is 99.995850% empty. An absent pair carries no observed feedback.

811 users exceed 200 interactions and 2,163 editions reach 50. Both counts use all linked data. Neither rule filters the export.

186,758 registered users and 1,202 catalog editions have no linked history. Another 120,057 linked editions lack explicit scores. Plan a popularity fallback for new readers and metadata discovery for unseen editions.

## Missing cells by field

Age dominates missingness. Invalid years and ages become blank. Metadata placeholders and shifted field repairs account for the decreases.

![Missing cells by field](figures/missing.png)

## Rows before reference checks

User coverage is unchanged. Ratings lose invalid codes and repeated pairs before joining. See Quality.csv for exact counts and Fields.csv for null percentages.

![Rows before reference checks](figures/cleaning.png)

## Recorded scores including implicit zeros

The most frequent explicit score is 8. Zero records activity without a preference score.

![Recorded scores including implicit zeros](figures/scores.png)

## Feedback by type

383,791 explicit and 647,195 implicit records. Including zeros in a mean would depress scores for highly browsed editions.

![Feedback by type](figures/feedback.png)

## Age bands of distinct linked readers

41.8% of readers have unknown age. Avoid generalizing from reported ages to all readers.

![Age bands of distinct linked readers](figures/ages.png)

## Explicit scores by reader age

Each explicit score has equal weight, so prolific readers influence the means more. See Age.csv for sample sizes.

![Explicit scores by reader age](figures/means.png)

## 20 most frequently recorded editions

Wild Animus leads with 2,502 interactions. Activity alone does not imply approval.

![20 most frequently recorded editions](figures/popular.png)

## 20 highest means among editions with 50+ explicit ratings

The Return of the King (The Lord of the Rings, Part 3) leads at 9.40 across 77 scores. Fifty votes limit the influence of isolated perfect scores. Ties favor larger samples.

![20 highest means among editions with 50+ explicit ratings](figures/best.png)

## Authors with the most interactions

Stephen King leads. Publisher leader is Ballantine Books. Credits use source spelling so aliases may split totals.

![Authors with the most interactions](figures/authors.png)

## Publication years of linked editions

The modal year is 2002. 4,549 unknown years are excluded.

![Publication years of linked editions](figures/years.png)

## 15 most active readers by rank

The busiest reader accounts for 11,143 records. User IDs stay in the local Active.csv.

![15 most active readers by rank](figures/active.png)

## Interactions per book

Median 1, maximum 2,502. 53.9% have only one interaction, making shared history scarce.

![Interactions per book](figures/book.png)

## Interactions per user

Median 1, maximum 11,143. 55.7% have only one interaction, making shared history scarce.

![Interactions per user](figures/user.png)

## Location and age favorites

The most common reported country label is usa (58,058 linked users). Country labels are approximate. Countries.csv lists the top 20. Age_Favorites.csv gives five leaders per band by activity.

- Adults — Wild Animus (1,898)
- Unknown — The Lovely Bones: A Novel (379)
- Adolescents — Wild Animus (155)
- Seniors — Wild Animus (78)
- Children — Harry Potter and the Sorcerer's Stone (Harry Potter (Paperback)) (10)