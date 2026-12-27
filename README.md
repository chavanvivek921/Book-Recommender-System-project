# Leafmark · Book Recommendation System

**P735** · Python · Flask · Collaborative filtering · Hybrid ranking

[Open Leafmark](https://leafmark-708.onrender.com/) · [Try *1984*](https://leafmark-708.onrender.com/recommend?id=0451524934) · [Highest rated books](https://leafmark-708.onrender.com/?sort=rated) · [Evaluation report](reports/week2/Results.md)

Find a book you enjoyed, then compare two ways to choose your next read. **Hybrid picks** combines several signals from a one-book reading profile. **Similar ratings** finds books that readers scored in similar patterns. Each mode returns four suggestions when available.

## Try the app

1. Search for a title or author and select a book from the results.
2. Switch between **Hybrid picks** and **Similar ratings** to compare the lists.
3. Bookmark up to 100 books in **My shelf**. The shelf stays in the current browser and does not affect rankings.

The app offers 707 starting titles. Of these, 706 support both modes. A recommendation outside the searchable set links to Open Library.

## What the evaluation measured

The Week 2 experiment asked whether a reader’s top ten suggestions included at least one hidden book they rated 8/10 or higher.

| Ranking method | Readers with a hit out of 500 | Hit rate |
| --- | ---: | ---: |
| SVD | 10 | 2.0% |
| Item KNN | 10 | 2.0% |
| Content | 19 | 3.8% |
| Popularity | 20 | 4.0% |
| User KNN | 28 | 5.6% |
| Hybrid | 39 | 7.8% |

The hybrid reached 19 more readers than popularity in this sample. Most readers still had no measured hit. These results describe the offline reader experiment. The website starts from one selected book, so its performance needs a separate evaluation.

## Choose a starting point

| Goal | Where to start |
| --- | --- |
| Run the website without downloading the training data | [Local app setup](#run-locally) |
| Clean and join the three CSV files | [Week 1 notebook](notebooks/Week_1_EDA_and_Data_Cleaning.ipynb) |
| Train and compare recommenders | [Week 2 notebook](notebooks/Week_2_Hybrid_Recommendation.ipynb) |
| Run the notebooks in Drive | [Google Colab setup](#run-in-google-colab) |
| Refresh the website after training | [Model export](#model-handoff) |

## Run locally

Use Python 3.13 for the Flask app. From the repository root, run these commands in Windows PowerShell. The repository includes the precomputed catalogue.

~~~powershell
py -3.13 -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-web\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-web\Scripts\python.exe app.py
~~~

Open [the local app](http://127.0.0.1:5000/) and check [service health](http://127.0.0.1:5000/health). Set `PORT` to change the default port. No database is required.

**Privacy and covers.** Opening a saved shelf sends its ISBNs to the server in the URL. The browser requests cover images from Open Library. A text cover appears if an image is unavailable.

## Render deployment

The default GitHub branch is `main`. The [Render configuration](render.yaml) points to `week3-heroku`. Check the service branch before releasing updates. For a manual release, run the tests, push the tested changes to the configured branch, then choose **Manual Deploy → Deploy latest commit** in Render. Check [service health](https://leafmark-708.onrender.com/health), search and both recommendation modes. The free service may take a moment to wake up.

## Model handoff

The web server reads catalog.json. It contains public book details and precomputed recommendations, without individual reader IDs or histories. Rebuild it locally after retraining with the trusted Week 2 model artifacts using the analysis environment and `python src/export_web.py`.

- **Hybrid picks** represent a new visitor who likes the selected title. The exporter picks the most observed ISBN for that title, projects a one-book profile into the learned SVD space and combines the five Week 2 signals. Only historical readers contribute as neighbors. Duplicate title strings and the input are excluded. Personal history and saved books are not used to rank. The Week 2 historical-user metrics do not measure this one-book interface.
- **Similar ratings** retrieves the four closest title vectors in the original cosine matrix. It covers 706 of the 707 starting titles. The additional starting title only has hybrid picks. Other suggested books link out to Open Library when no further lookup is available.
- **Highest rated** averages explicit ratings. **Popularity** reproduces the tutorial score including zero feedback. Both require at least 250 interactions. Search covers the starting titles, not every edition in the training data.

<details>\n<summary>Optional Heroku deployment</summary>\n

The Python build uses .python-version, requirements.txt and the root Procfile. Gunicorn listens on the assigned PORT. No paid add-ons are required. Use an authorized existing app with funded web capacity. Check the target and current release before deploying since this replaces the running app. From the Week 3 branch, after Heroku sign-in and setting HEROKU_APP to the intended name, run

~~~powershell
heroku apps:info --app $env:HEROKU_APP
heroku releases --app $env:HEROKU_APP
heroku git:remote --app $env:HEROKU_APP
git push heroku HEAD:main
heroku ps --app $env:HEROKU_APP
heroku open /health --app $env:HEROKU_APP
~~~

Expect status ok and 707 searchable titles in this snapshot. Verify both recommendation modes for 1984, unknown-title handling and bookmarks on the public URL. If the deployment fails, inspect the build log and `heroku logs --tail --app $env:HEROKU_APP`. For a regression, roll back to the previous known-good release from the Heroku dashboard.

</details>\n\n## Week 1 · Data preparation and exploration

Week 1 prepares reader activity for book discovery. A future popularity list needs evidence of reach, while personalized suggestions need trustworthy links between readers and editions.

[Open the notebook](notebooks/Week_1_EDA_and_Data_Cleaning.ipynb) · [Charts and findings](reports/EDA_Report.md) · [Review notes](reports/Week_1_Review_Notes.md) · [Validation](reports/Data_Validation_Report.md)

## Run in Google Colab

Both notebooks prefer `MyDrive/Project_735/` if present. The existing folder below continues to work without renaming.

Upload the [Week 2 notebook](notebooks/Week_2_Hybrid_Recommendation.ipynb) to `MyDrive/Project_708/ipynb/`. Open it with Google Colab, choose **Runtime → Run all**, and allow Drive access. You can start directly with Week 2 if `MyDrive/Project_708/data/processed/` contains both `Final_Merged_Dataset.csv` and `Book_Metadata.csv`. No source folder, repository checkout or local setup is required.

To regenerate the processed files, first run the [Week 1 notebook](notebooks/Week_1_EDA_and_Data_Cleaning.ipynb) with Books.csv, Ratings.csv and Users.csv under `MyDrive/Project_708/data/raw/`. Wait for Week 1 to finish before starting Week 2.

Week 2 saves hybrid.joblib, four Pickle files and two validation manifests in `Project_708/models/`. Evaluation tables and the comparison chart go in `Project_708/reports/week2/`. Compatible saved artifacts are reused. Missing outputs, changes to either CSV or incompatible runtime versions trigger a fresh fit. Use only model files you trust. To force a fresh fit after editing the algorithms, set RETRAIN to True. Use `recommend_reader(user_id)` for a personalized list or `recommend("1984")` for similar titles.

## Reproduce the analysis on Windows

Use Python 3.14 (tested on 3.14.6). From the repository root, put the three original UTF-8 CSV files in data/raw with the names below. Keep the source copies unchanged. The public repository excludes row-level data and executed previews.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python src/notebook.py
python src/verify.py
~~~

The notebook builder rebuilds the notebook from the Python modules and executes a separate .executed.ipynb copy. Save any manual notebook edits elsewhere before rebuilding. Alternatively open the checked-in notebook in VS Code with the Python and Jupyter extensions, select the installed environment and run all cells. To regenerate the data and reports without Jupyter, run the following in order.

~~~powershell
python src/data_preprocessing.py
python src/eda.py
~~~

The verification script expects the executed copy. Run with standard Python assertions enabled. Fix schema, parsing or validation errors before using outputs from an earlier run.

## Inputs and relationships

Source | Raw size | Role | Clean rows
---|---:|---|---:
Books.csv | 271,360 × 8 | ISBN, title, credit, year, publisher and three cover links | 270,928
Users.csv | 278,858 × 3 | Reader ID, location and reported age | 278,858
Ratings.csv | 1,149,780 × 3 | Reader–edition activity and score | 1,134,401

Each rating looks up one catalog row by ISBN and then one reader by User-ID. Left joins with many-to-one validation expose unmatched keys before removing unmatched rows from the linked view. The first join found 103,415 unmatched records, the second zero. Each eligible pair and score is checked against the input. Never join on title.

## Cleaning and feature choices

- Keep ISBNs as strings, including when reloading CSV files with pandas using `dtype={"ISBN": str}`. Remove whitespace and hyphens, uppercase X and verify weighted checksums. This conservative rule can exclude useful nonstandard identifiers. The originals and rejected rows remain available. Different editions stay separate.
- Repair the three displaced records using the author embedded in the title and the shifted URL fields. Trim metadata and use Unknown for blank descriptive labels. Keep the first source row when normalized keys repeat because no update time identifies a preferred row. Metadata differences between duplicates may survive only in the raw files.
- Use 1450 through the review year 2026 as a broad print-edition plausibility window. Blank unsafe years while retaining the books. This rule cannot verify individual dates. Some source text contains damaged characters. Avoid guessing corrections.
- Require positive integer reader IDs. Normalize case, spaces and commas in locations. The last component is a country proxy with a few common aliases standardized. Incomplete locations and alternate spellings limit geographic comparisons.
- Treat whole ages 1–100 as plausible for this analysis. Zero and unusually high ages are uncertain. This choice can exclude genuine older ages from demographic analysis. Keep readers with missing or suspect ages in Unknown. See the [dictionary](reports/Data_Dictionary.csv) for boundaries.
- Keep whole scores 0–10. Prefer an explicit score over implicit feedback for a repeated pair, then the first source score in a tie because timestamps are unavailable. The two repeated normalized pairs had identical scores. Raw duplicate counts and normalized collisions measure different things.
- Keep both feedback types for interaction counts. Average only explicit scores. Store these full-data summaries separately to avoid repeating values and leaking information into future evaluation.

## Results and files

The final table has **1,030,986 unique pairs**, 92,100 readers and 269,726 editions. It contains 383,791 explicit scores and 647,195 implicit interactions. All 12 export checks passed. Wild Animus leads by activity. The Return of the King leads by mean among editions with at least 50 explicit scores.

- **data/raw/** holds unchanged local input files.
- **data/processed/** contains Cleaned_Books.csv, Cleaned_Users.csv and Cleaned_Ratings.csv before reference filtering. Book_Metadata.csv retains cover URLs. Final_Merged_Dataset.csv contains User-ID, ISBN, Book-Rating, Rating-Type and Age-Group. Book_Summary.csv and User_Summary.csv describe linked records only.
- **notebooks/** contains the full analysis and local executed copy. **src/** contains preprocessing, analysis, notebook generation and disk verification.
- **reports/** contains the [cleaning audit](reports/Data_Cleaning_Report.md), field profiles, quality checks, rankings, review notes and 13 charts under figures/. The private subfolder contains local exceptions and active reader IDs.
- **requirements-analysis.txt** lists the analysis dependencies. **.gitignore** excludes local datasets and private outputs.

## Week 2 handoff

The possible matrix has 24,841,764,600 cells and is 99.995850% empty. Keep the interaction table sparse. The 811 users above 200 events and 2,163 editions with at least 50 events are exploratory counts only. All eligible pairs remain. Use [the top 50](reports/Top_50_Popular_Books.csv) for descriptive review. Rebuild popularity statistics within the training split before any future evaluation.

## Week 2 · Hybrid recommendations

[Notebook](notebooks/Week_2_Hybrid_Recommendation.ipynb) · [Model comparison](reports/week2/Results.md)

Use the Week 1 environment and refresh requirements. From the repository root run

~~~powershell
python -m pip install -r requirements-analysis.txt
python src/week2.py
python src/week2_notebook.py
python src/recommend.py 276725
~~~

The training script needs only Final_Merged_Dataset.csv and Book_Metadata.csv under data/processed. It produces the split audit, model comparisons, selected weights by name and a local models/hybrid.joblib file. Load only artifacts you generated yourself. The notebook builder recreates the notebook from source and executes it using the saved model when available. The notebook also supports direct training with RETRAIN set to True. Regenerate after changing data or model code.

Replace the example number with a User-ID. The command returns ten unseen editions with estimated scores. New IDs get popular books. The recommendation order is based on ranking scores, while the displayed ratings come from a separate predictor. Different editions of one title may appear. No web application is required.

### Tutorial title lookup and Pickle exports

Run `python src/title_models.py` to rebuild the title benchmarks and four files in models/. The Week 2 notebook generates these if missing. The full catalog is books.pkl, the top 50 are in popular.pkl, the filtered pivot is pt.pkl and the pairwise cosine matrix is similarity_scores.pkl. Load only your own trusted exports. These files stay local, along with the hybrid artifact. From the project root try

~~~powershell
python -c "import sys; sys.path.insert(0,'src'); from title_models import recommend; print(recommend('1984'))"
~~~

Lookup ignores case and accepts a unique title before a series label or colon. Missing or ambiguous matches return an empty list. Source cover URLs are preserved without checking the remote image servers.
