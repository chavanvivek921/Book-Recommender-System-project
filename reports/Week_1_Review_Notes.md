# P735 Book Recommendation | First review, 24 December 2026

## Demonstration

Open the locally executed notebook. Show one book with a leading zero in its ISBN, the before and after table, both join counts and the validation results. Then compare the popularity and explicit score plots. Finish with the five columns of Final_Merged_Dataset.csv. The first review covers data preparation and exploration only.

## What did we learn?

Readers can interact with a book without scoring it. We found 647,195 such events and 383,791 scored events after matching. Wild Animus has the most activity, but its 581 scores average only 4.39. The Return of the King edition with ISBN 0345339738 averages 9.40 across 77 scores. We required 50 actual scores for this ranking so a single ten could not dominate.

## Questions the mentor may ask

**Why are there fewer ratings?** From 1,149,780 rows, 15,377 failed ISBN checks, two were repeated pairs and 103,415 lacked a cleaned catalog match. All remaining reader IDs matched. We kept rejected data available locally to investigate.

**Why did we use ISBN?** A title can refer to several editions. Each normalized ISBN and each user ID must occur once in their own lookup table. We check this during each join and compare every eligible pair with the export.

**What happened to missing ages?** We label them Unknown. Assigning everyone the median age would make the adult group look larger. Children are under 13, adolescents 13–18, adults 19–59 and seniors 60 or older within the chosen validity range. Age coverage limits conclusions about group differences.

**Does zero mean someone disliked the book?** No. It indicates an interaction. Only values 1–10 go into average scores. A missing pair means we observed no interaction.

**What about readers with little history?** More than half of linked readers have just one interaction. Keep all of them. A future system could offer popular books until a reader has enough history.

**What can we use next week?** The linked file gives one row per reader and edition. Count rows to measure popularity or use positive scores to study preferences. The separate catalog supplies titles and covers. Recalculate summaries using training records only once a split exists.

**Where can I check the work?** Fields.csv has missing percentages, Quality.csv has duplicate counts and Data_Validation_Report.md records the export checks. Local reports/private holds unmatched keys and reader rankings.
