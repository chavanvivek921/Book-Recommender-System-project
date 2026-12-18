"""Check the on-disk deliverables after running the notebook."""

from data_preprocessing import read, OUT, REP, ROOT, RAW, I, U, R, G, F, keys
import nbformat
from PIL import Image
from hashlib import sha256

for path in RAW.glob("*.csv"):
    original = ROOT.parent / path.name
    if original.exists():
        assert (
            sha256(original.read_bytes()).digest() == sha256(path.read_bytes()).digest()
        )
m = read(OUT / "Final_Merged_Dataset.csv")
assert not m.isna().any().any() and not m.duplicated(keys).any()
assert m[R].between(0, 10).all() and (m[F].eq("Explicit") == m[R].gt(0)).all()
b = read(OUT / "Cleaned_Books.csv")
u = read(OUT / "Cleaned_Users.csv")
assert m[I].isin(b[I]).all() and m[U].map(u.set_index(U)[G]).eq(m[G]).all()
assert read(OUT / "Book_Metadata.csv")[I].equals(b[I])
r = read(OUT / "Cleaned_Ratings.csv")
assert m[keys + [R, F]].equals(
    r[r[I].isin(b[I]) & r[U].isin(u[U])].reset_index(drop=True)
)
for name, k in [("Book", I), ("User", U)]:
    counts = read(OUT / f"{name}_Summary.csv").set_index(k)
    assert counts.Interactions.sort_index().equals(m.groupby(k).size().sort_index())
    if k == I:
        assert (
            counts.Mean.fillna(0)
            - m[m[R] > 0].groupby(I)[R].mean().reindex(counts.index, fill_value=0)
        ).abs().max() < 1e-10
for path in REP.glob("*.csv"):
    assert not read(path).empty, path
assert len(read(REP / "Top_50_Popular_Books.csv")) == 50
assert len(read(REP / "Highest_Rated.csv")) == 20
for name in [
    "Data_Cleaning_Report",
    "Data_Validation_Report",
    "EDA_Report",
    "Week_1_Review_Notes",
]:
    assert (REP / f"{name}.md").stat().st_size > 100
assert "FAIL" not in (REP / "Data_Validation_Report.md").read_text(encoding="utf8")
images = list((REP / "figures").glob("*.png"))
assert len(images) == 13
for p in images:
    with Image.open(p) as im:
        assert im.width > 1000 and im.info["dpi"][0] > 299
        im.verify()
doc = nbformat.read(next((ROOT / "notebooks").glob("*.executed.ipynb")), 4)
nbformat.validate(doc)
cells = [c for c in doc.cells if c.cell_type == "code"]
assert all(c.execution_count for c in cells)
assert not any(o.output_type == "error" for c in cells for o in c.outputs)
assert sum("image/png" in o.get("data", {}) for c in cells for o in c.outputs) == 13
print(
    "Verified",
    len(m),
    "pairs,",
    len(cells),
    "executed code cells and",
    len(images),
    "figures.",
)
