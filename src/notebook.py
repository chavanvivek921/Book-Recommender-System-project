"""Build a standalone notebook from the same analysis used by the scripts."""

from pathlib import Path
from textwrap import dedent
import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / "notebooks/Week_1_EDA_and_Data_Cleaning.ipynb"
doc = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
    }
)


def md(s):
    doc.cells.append(nb.v4.new_markdown_cell(s))


def code(s):
    doc.cells.append(nb.v4.new_code_cell(s.strip()))


def sections(body, markers):
    for i, (marker, title) in enumerate(markers):
        md("## " + title)
        end = body.index(markers[i + 1][0]) if i + 1 < len(markers) else len(body)
        code(body[body.index(marker) : end])


def load(name):
    head, body = (
        (root / "src" / f"{name}.py").read_text(encoding="utf8").split("def main():")
    )
    return head, dedent(body.split("if __name__")[0])


md(
    "# Project 708 · Book recommendations\n## Week 1 | From raw records to linked interactions\nRun all cells in order from the project or notebooks directory. Place Books.csv, Users.csv and Ratings.csv in data/raw. Outputs contain reader data. Keep the executed version local.\n\nWe measure engagement at edition level. Only scores from 1 through 10 measure stated preference."
)
head, body = load("data_preprocessing")
code(
    "from IPython.display import display, Image, Markdown\n"
    + head.replace(
        "Path(__file__).resolve().parents[1]",
        "Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()",
    )
)
md(
    "## Inspect the original files\nCheck structure, sample records, missing values, repeated keys and numeric extremes before changing values."
)
code(body[: body.index("stats =")])
code("""for label, frame, key in [('Books',b,I),('Users',u,U),('Ratings',r,keys)]:
    display(Markdown(f'### {label} · {frame.shape[0]:,} rows × {frame.shape[1]} fields'))
    display(frame.head(),frame.tail(),frame.describe(include='all').T)
    display(pd.DataFrame({'Type':frame.dtypes,'Missing':frame.isna().sum(),'Missing %':100*frame.isna().mean()}))
    print('Repeated rows',frame.duplicated().sum(),'Repeated keys',frame.duplicated(key).sum())
display(pd.to_numeric(b[Y], errors='coerce').describe(),b.loc[~b[Y].str.isnumeric()],r[R].value_counts())
del frame""")
sections(
    body,
    [
        ("stats =", "Record baseline quality"),
        ("# Normalize", "Check ISBN-10 and ISBN-13 digits before joining"),
        ("# Detect", "Repair shifted metadata and keep one row per normalized key"),
        ("age = pd", "Group ages without imputing missing demographic data"),
        ("score =", "Keep zero feedback and reconcile repeated pairs"),
        ("profiles +=", "Join the catalog and reader register with cardinality checks"),
        ("expected =", "Validate eligible pairs before export"),
    ],
)
code(
    """display(read(REP/'Quality.csv'),read(REP/'Fields.csv'),Markdown((REP/'Data_Validation_Report.md').read_text(encoding='utf8')),final.head())
del final, expected, r, meta, m, b, u, d, dim, norm, good, values"""
)
head, body = load("eda")
code(head[head.index("import numpy") :])
sections(
    body,
    [
        ("m, b, u =", "Summarize linked interactions and explicit scores separately"),
        ("q = read", "Measure sparsity and define chart styles"),
        ("missing =", "Compare cleaning outcomes"),
        ("ratings =", "Compare activity, preference and age bands"),
        ("years =", "Explore publication years and long tails"),
    ],
)
code("""for section in report:
    display(Markdown(section.split('![')[0]))
    if '![' in section:
        display(Image(filename=str(REP/section.split('](')[-1][:-1]),width=850))""")
md(
    "## Ranking details and consistency checks\nThe 50-score cutoff applies only to the highest means. All activity levels remain available for Week 2. Recompute aggregates within future training splits."
)
code(
    """display(popular.head(50),best.head(20),authors,pubs,age,agebooks.sort_values(G),countries.head(20),users.nlargest(20,'Interactions'))
assert len(m)==users.Interactions.sum()==books.Interactions.sum()
assert len(x)==books.Explicit.sum()
assert not m.duplicated(keys).any()
print('All linked counts reconcile.')"""
)
from colab_cells import prepare_week1

prepare_week1(doc)
nb.validate(doc)
nb.write(doc, path)
import sys

if "--build-only" in sys.argv:
    sys.exit(0)
NotebookClient(
    doc,
    timeout=600,
    kernel_name="python3",
    resources={"metadata": {"path": str(path.parent)}},
).execute()
nb.validate(doc)
nb.write(doc, path.with_suffix(".executed.ipynb"))
print("Executed", len(doc.cells), "cells")
