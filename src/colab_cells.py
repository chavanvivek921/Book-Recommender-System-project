"""Notebook build helpers. The generated cells run without this file."""

import nbformat as nb


def setup(week):
    packages = ["numpy>=1.24", "pandas>=2.1", "matplotlib>=3.8", "pillow>=10"]
    packages += (
        ["seaborn>=0.13"]
        if week == 1
        else ["scipy>=1.11", "scikit-learn>=1.4", "joblib>=1.3", "threadpoolctl>=3.2"]
    )
    folder, files = (
        ("raw", ["Books.csv", "Users.csv", "Ratings.csv"])
        if week == 1
        else ("processed", ["Final_Merged_Dataset.csv", "Book_Metadata.csv"])
    )
    return [
        nb.v4.new_markdown_cell(
            "## Connect Google Drive and prepare the runtime\nChoose **Runtime → Run all** and authorize Drive. This notebook installs missing dependencies, mounts Drive and uses `MyDrive/Project_735/` when present, otherwise your existing `MyDrive/Project_708/`. The notebook can stay in `ipynb/`. The required inputs under `data/"
            + folder
            + "/` are "
            + ", ".join(files)
            + "."
        ),
        nb.v4.new_code_cell(
            """from pathlib import Path
import sys, subprocess
from importlib.metadata import version
from IPython.display import display, Image, Markdown

try:
    from google.colab import drive
except ImportError:
    # Local Jupyter fallback for running the same file outside Colab.
    ROOT = Path.cwd()
    if ROOT.name in ('ipynb', 'notebooks'):
        ROOT = ROOT.parent
else:
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/Project_735/')
    if not ROOT.is_dir():
        ROOT = ROOT.with_name('Project_708')

inputs = [ROOT / 'data' / %r / name for name in %r]
missing = [str(p) for p in inputs if not p.is_file()]
if missing:
    raise FileNotFoundError('Missing input files: ' + ', '.join(missing))
requirements = %r
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', *requirements], check=True)
print('Project folder:', ROOT)
print({p.split('>')[0]: version(p.split('>')[0]) for p in requirements})"""
            % (folder, files, packages)
        ),
    ]


def prepare_week1(doc):
    doc.cells[
        0
    ].source = """# P735 Book Recommendation · Week 1 | Data cleaning and exploration
Start here to regenerate the seven processed CSVs from the original files. Existing processed exports and reports will be refreshed. Raw files remain unchanged. The outputs include individual reader examples, so keep executed copies private."""
    first = doc.cells[1]
    first.source = (
        "import re\nimport pandas as pd\nimport numpy as np\n\n"
        + first.source[first.source.index("RAW = ") :]
    )
    doc.cells.insert(
        20,
        nb.v4.new_markdown_cell(
            "## Prepare the figures\nUse a noninteractive plotting backend to write PNG files to reports/figures. The charts are displayed below with their interpretations."
        ),
    )
    doc.cells[1:1] = setup(1) + [
        nb.v4.new_markdown_cell(
            "## Define validation helpers\nRead ISBNs as text, check their digits, validate numeric reader IDs and collect quality statistics."
        )
    ]


def prepare_week2(doc):
    from pathlib import Path
    import re

    def source(name):
        return (
            Path(__file__)
            .with_name(name + ".py")
            .read_text(encoding="utf8")
            .split("if __name__")[0]
            .strip()
        )

    model = (
        source("week2")
        .split("from pathlib import Path")[1]
        .replace("ROOT = Path(__file__).resolve().parents[1]", "")
    )
    user = "def recommend_user(" + source("recommend").split("def recommend(")[1]
    title = source("title_models").split("import pickle")[1]
    title = "import pickle\n" + re.sub(r"from week2 import .*", "", title).replace(
        "recommend(", "similar_titles("
    )
    old = doc.cells
    doc.cells = []

    def md(s):
        doc.cells.append(nb.v4.new_markdown_cell(s))

    def code(s):
        doc.cells.append(nb.v4.new_code_cell(s.strip()))

    def original(i):
        return re.sub(r"\bw\.", "", old[i].source)

    def parts(text, markers):
        for i, (marker, heading) in enumerate(markers):
            end = text.index(markers[i + 1][0]) if i + 1 < len(markers) else len(text)
            md("### " + heading)
            code(text[text.index(marker) : end])

    md(
        old[0].source
        + "\n\nOnly load model files generated in your own trusted Drive folder. Outputs are stored in models/ and reports/week2/. No Python source folder is required."
    )
    doc.cells.extend(setup(2))
    md(
        "## Inspect the inputs and set model parameters\nKeep ISBNs as text. The first table records feedback and the second supplies book descriptions. The model weights below define the validation candidates."
    )
    code(model[: model.index("def load()")] + """
RETRAIN = False
LOCAL.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
model_path = LOCAL / 'hybrid.joblib'
for path in inputs:
    print(path.name)
    display(pd.read_csv(path,dtype={'ISBN':str},nrows=3))""")
    md(original(2))
    code(model[model.index("def load()") : model.index("def features(")])
    code(original(3))
    md(original(4))
    parts(
        model,
        [
            (
                "def features(",
                "Build weighted text vectors, factorize sparse matrices and regularize sparse estimates",
            ),
            ("def fit(", "Fit engagement and explicit score models separately"),
            (
                "def predict(",
                "Estimate explicit scores and calculate error and accuracy",
            ),
            (
                "def neighbors(",
                "Compute cosine neighbors and combine the five ranking signals",
            ),
            (
                "def rank_metrics(",
                "Measure top-ten quality and edition coverage for sampled readers",
            ),
            (
                "def evaluate(",
                "Select on validation, score the test set and refit for future readers",
            ),
        ],
    )
    md(
        "### Save or reuse compatible model files\nThe first run trains the models. Subsequent sessions check the CSV contents, Python and package versions, and saved file checksums. Missing or incompatible artifacts trigger a rebuild. Set RETRAIN to True above after editing model logic."
    )
    code(
        """import hashlib

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

signature = dict(schema=1,python=list(sys.version_info[:2]),
                 packages={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','joblib']},
                 inputs={p.name:digest(p) for p in inputs},
                 settings=json.dumps([SEED,K,SAMPLE,BLENDS,RATING]))

def restore_or_build(key,files,train_fn,read_fn):
    manifest=LOCAL/(key+'.json')
    def state():
        return dict(runtime=signature,files={p.name:digest(p) for p in files})
    if not RETRAIN and manifest.is_file() and all(p.is_file() for p in files):
        try:
            if json.loads(manifest.read_text())==state():
                loaded=read_fn()
                print('Reused saved',key)
                return loaded
        except Exception as exc:
            print('Saved files could not be loaded. Rebuilding.', exc)
    print('Training',key,flush=True)
    with threadpool_limits(1):
        train_fn()
    loaded=read_fn()
    manifest.write_text(json.dumps(state(),indent=2))
    return loaded

hybrid_files=[model_path]+[OUT/name for name in ['split.csv','selected.json','validation_ratings.csv',
    'validation_ranking.csv','test_ratings.csv','test_ranking.csv']]
bundle=restore_or_build('hybrid',hybrid_files,evaluate,lambda: joblib.load(model_path))"""
    )
    code(
        original(5).split("if RETRAIN")[0]
        + "\ndef report("
        + original(5).split("def report(")[1]
    )
    for i in [6, 7, 8, 9]:
        doc.cells.append(old[i] if i % 2 == 0 else nb.v4.new_code_cell(original(i)))
    md(
        "### Compare models visually\nSave the test comparison chart alongside the metric tables in Drive."
    )
    code(original(10))
    md(original(11))
    code(user)
    code(original(12).split("\n", 1)[1].replace("recommend(", "recommend_user("))
    md(original(13))
    parts(
        title,
        [
            ("import pickle", "Rank titles and construct the filtered reader matrix"),
            (
                "def load_models(",
                "Reload local exports and search for four similar titles",
            ),
            (
                "def score(",
                "Evaluate recommendations against unseen high-scoring titles",
            ),
            ("def run(", "Fit title models and verify all four Pickle exports"),
        ],
    )
    md(
        "### Review the two popularity lists\nThe first uses all feedback. The second averages explicit scores only."
    )
    code("""title_files=[LOCAL/(n+'.pkl') for n in FILES]+[OUT/n for n in
    ['title_test.csv','Top_50_Tutorial.csv','Top_50_Explicit.csv','Examples.csv']]
title_bundle=restore_or_build('titles',title_files,run,load_models)
popular,pt,catalog,similarity=title_bundle
assert popular.shape==(50,5) and popular.num_ratings.min()>=250
display(popular,pd.read_csv(OUT/'Top_50_Explicit.csv').head(10))""")
    md(original(15))
    code(
        original(16).split("print(inspect")[0]
        + "def recommend(book_name):\n    return similar_titles(book_name,title_bundle)\n"
        + original(16).split("title_bundle)\n")[1]
    )
    md(original(17))
    code(original(18).replace("tm.FILES", "FILES"))
    md(
        "## Try your own recommendations\nChange the reader ID or title in this cell. The reader function falls back to popular books for a new ID. Ambiguous or missing titles return an empty list."
    )
    code("""def recommend_reader(user_id):
    with threadpool_limits(1):
        return recommend_user(bundle,int(user_id))

display(recommend_reader(reader))
display(pd.DataFrame(recommend('The Hobbit')))
print('Saved models:', LOCAL)
print('Evaluation and charts:', OUT)""")
