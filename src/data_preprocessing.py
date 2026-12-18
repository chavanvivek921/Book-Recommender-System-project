"""Week 1. Run from any directory with Python 3.14."""

from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
REP = ROOT / "reports"
PRIVATE = REP / "private"
for folder in OUT, PRIVATE, REP / "figures":
    folder.mkdir(parents=True, exist_ok=True)
I, U, R, T, A, Y, P, G, F = (
    "ISBN",
    "User-ID",
    "Book-Rating",
    "Book-Title",
    "Book-Author",
    "Year-Of-Publication",
    "Publisher",
    "Age-Group",
    "Rating-Type",
)
keys = [U, I]
groups = ["Children", "Adolescents", "Adults", "Seniors", "Unknown"]


def read(path):
    return pd.read_csv(
        path, dtype={I: "str"}, keep_default_na=False, na_values=[""], low_memory=False
    )


def valid(s):
    if re.fullmatch("[0-9]{9}[0-9X]", s):
        return (
            sum((10 - j) * int(c if c != "X" else 10) for j, c in enumerate(s)) % 11
            == 0
        )
    return (
        bool(re.fullmatch("97[89][0-9]{10}", s))
        and sum(int(c) * (1 + 2 * (j % 2)) for j, c in enumerate(s)) % 10 == 0
    )


def ids(d):
    n = pd.to_numeric(d[U], errors="coerce")
    ok = n.gt(0) & n.mod(1).eq(0)
    d = d.loc[ok].copy()
    d[U] = n[ok].astype("int64")
    return d


def profile(name, d, key, stage, stats):
    stats.append(
        [
            name,
            stage,
            len(d),
            len(d.columns),
            d.duplicated().sum(),
            d.duplicated(key).sum(),
            d.isna().sum().sum(),
        ]
    )
    return pd.DataFrame(
        dict(
            Table=name,
            Stage=stage,
            Field=d.columns,
            Type=d.dtypes.astype(str).values,
            Missing=d.isna().sum().values,
            Percent=d.isna().mean().values * 100,
        )
    )


def main():
    b, u, r = [read(RAW / f"{n}.csv") for n in ["Books", "Users", "Ratings"]]
    stats = []

    def audit(stage, b, u, r):
        return [
            profile(n, d, k, stage, stats)
            for n, d, k in [("Books", b, I), ("Users", u, U), ("Ratings", r, keys)]
        ]

    profiles = audit("Raw", b, u, r)
    notes = []

    def note(line):
        notes.append(line)
        print(line, flush=True)

    note(
        f"Raw ratings without exact ISBN match { (~r[I].isin(b[I])).sum():,}. Missing user references { (~r[U].isin(u[U])).sum():,}."
    )
    # Normalize each distinct identifier once.
    values = pd.unique(pd.concat([b[I], r[I]]).dropna())
    norm = {v: re.sub(r"[\s-]", "", v.upper()) for v in values}
    good = {s for s in norm.values() if valid(s)}
    for name, d in [("Books", b), ("Ratings", r)]:
        s = d[I].map(norm)
        bad = ~s.isin(good)
        note(
            f"{name} changed keys {s.ne(d[I]).sum():,}, rejected format or checksum {bad.sum():,}."
        )
        d[bad].to_csv(PRIVATE / f"{name}_invalid_ISBN.csv", index=False)
        d[I] = s
    b = b[b[I].isin(good)].copy()
    # Detect the displaced fields by their contents.
    shifted = (
        b[P].str.startswith("http", na=False)
        & b[A].str.fullmatch("[0-9]{4}", na=False)
        & b.iloc[:, -1].isna()
    )
    for j in b.index[shifted]:
        title, author = b.at[j, T].rsplit(";", 1)
        b.loc[j, b.columns[1:]] = [
            title.rstrip('\\"'),
            author.strip('"'),
            *b.loc[j].iloc[2:7].tolist(),
        ]
    note(
        f"Repaired {shifted.sum()} shifted title/author and cover rows by splitting the embedded author and moving remaining fields right."
    )
    for c in [T, A, P]:
        b[c] = b[c].str.strip().replace("", np.nan)
        note(f"{c} placeholders {b[c].isna().sum():,}.")
        b[c] = b[c].fillna("Unknown")
    year = pd.to_numeric(b[Y], errors="coerce")
    b[Y] = year.where(year.between(1450, 2026) & year.mod(1).eq(0)).astype("Int16")
    note(
        f"Publication years unavailable after applying 1450–2026 print edition bounds {b[Y].isna().sum():,}."
    )
    u0, r0 = len(u), len(r)
    u = ids(u)
    r = ids(r)
    note(f"Invalid IDs removed from users {u0-len(u):,} and ratings {r0-len(r):,}.")
    for d, k in [(b, I), (u, U)]:
        note(f"{k} repeated keys after normalization {d.duplicated(k).sum():,}.")
    b = b.drop_duplicates(I)
    u = u.drop_duplicates(U)
    age = pd.to_numeric(u.Age, errors="coerce")
    u["Age"] = age.where(age.between(1, 100) & age.mod(1).eq(0)).astype("Int16")
    note(
        f"Newly unknown ages {u.Age.isna().sum()-age.isna().sum():,}. Total unknown {u.Age.isna().sum():,}."
    )
    u[G] = (
        pd.cut(u.Age, [0, 12, 18, 59, 100], labels=groups[:-1])
        .cat.add_categories(["Unknown"])
        .fillna("Unknown")
    )
    u["Location"] = (
        u.Location.str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"\s*,\s*", ", ", regex=True)
        .str.strip(" ,")
        .replace("", "Unknown")
        .fillna("Unknown")
    )
    u["Country"] = (
        u.Location.str.extract(r", ([^,]+)$", expand=False)
        .replace(
            {
                "us": "usa",
                "united states": "usa",
                "u.s.a.": "usa",
                "united kingdom": "uk",
                "n/a": "Unknown",
            }
        )
        .fillna("Unknown")
    )
    score = pd.to_numeric(r[R], errors="coerce")
    ok = score.between(0, 10) & score.mod(1).eq(0)
    note(f"Invalid ratings { (~ok).sum():,}.")
    r = r[ok & r[I].isin(good)].copy()
    r[R] = score.loc[r.index].astype("int8")
    dup = r.duplicated(keys, False)
    conflicts = r[dup].groupby(keys)[R].nunique()
    note(
        f"Normalized repeated pairs {len(conflicts):,}, conflicting pairs {conflicts.gt(1).sum():,}."
    )
    r[dup].to_csv(PRIVATE / "Repeated.csv", index=False)
    r = (
        r.sort_values(R, kind="stable", key=lambda x: x.eq(0))
        .drop_duplicates(keys)
        .sort_index()
    )
    r[F] = pd.Categorical(np.where(r[R].eq(0), "Implicit", "Explicit"))
    profiles += audit("Clean", b, u, r)
    meta = b.copy()
    b = b.iloc[:, :5].copy()
    m = r
    for dim, k in [(b, I), (u, U)]:
        before = len(m)
        m = m.merge(dim, on=k, how="left", validate="many_to_one", indicator=True)
        missing = m.pop("_merge").eq("left_only")
        note(
            f"{k} join {before:,} to {len(m):,} left rows. Unmatched {missing.sum():,} rows across {m.loc[missing,k].nunique():,} keys. Retained {len(m)-missing.sum():,}."
        )
        m.loc[missing, keys + [R]].to_csv(PRIVATE / f"Unmatched_{k}.csv", index=False)
        m = m[~missing].copy()
    final = m[keys + [R, F, G]]
    profiles.append(profile("Merged", final, keys, "Final", stats))
    pd.concat(profiles).to_csv(REP / "Fields.csv", index=False)
    pd.DataFrame(
        stats,
        columns=[
            "Table",
            "Stage",
            "Rows",
            "Columns",
            "Duplicates",
            "RepeatedKeys",
            "Missing",
        ],
    ).to_csv(REP / "Quality.csv", index=False)
    expected = r[r[I].isin(b[I]) & r[U].isin(u[U])]
    age = u.Age.fillna(-1).to_numpy(dtype=int)
    checks = {
        "Unique dimension keys": b[I].is_unique and u[U].is_unique,
        "Unique interactions": not final.duplicated(keys).any(),
        "Essential fields complete": not final.isna().any().any(),
        "Integer rating range": final[R].between(0, 10).all()
        and final[R].dtype == "int8",
        "Positive integer users": final[U].gt(0).all() and final[U].dtype == "int64",
        "ISBN validity and catalog membership": b[I].map(valid).all()
        and final[I].isin(b[I]).all(),
        "User membership": final[U].isin(u[U]).all(),
        "Age bands": (
            u[G]
            == np.select(
                [age < 1, age <= 12, age <= 18, age <= 59],
                [groups[-1], *groups[:3]],
                default="Seniors",
            )
        ).all()
        and m[G].eq(m[U].map(u.set_index(U)[G])).all(),
        "Both joins preserve eligible records": len(final) > 0
        and final[keys + [R]]
        .reset_index(drop=True)
        .equals(expected[keys + [R]].reset_index(drop=True))
        and m[T].eq(m[I].map(b.set_index(I)[T])).all(),
        "Feedback semantics": final[F].nunique() == 2
        and final[F].eq("Implicit").equals(final[R].eq(0)),
        "Model schema and no URLs": list(final) == [U, I, R, F, G]
        and pd.api.types.is_string_dtype(final[I].dtype)
        and all(str(final[c].dtype) == "category" for c in [F, G]),
        "Cover mapping": meta[I].equals(b[I])
        and meta.iloc[:, 5:]
        .apply(lambda s: s.str.startswith(("http://", "https://"), na=False))
        .all()
        .all(),
    }
    (REP / "Data_Validation_Report.md").write_text(
        "# Pre-export checks\n\nCheck | Result\n---|---\n"
        + "\n".join(f'{k} | {"PASS" if v else "FAIL"}' for k, v in checks.items()),
        encoding="utf8",
    )
    (REP / "Data_Cleaning_Report.md").write_text(
        "# Cleaning audit\n\n" + "\n\n".join(notes), encoding="utf8"
    )
    if not all(checks.values()):
        raise ValueError([k for k, v in checks.items() if not v])
    for name, d in [
        ("Cleaned_Books", b),
        ("Cleaned_Users", u),
        ("Cleaned_Ratings", r),
        ("Book_Metadata", meta),
        ("Final_Merged_Dataset", final),
    ]:
        d.to_csv(OUT / f"{name}.csv", index=False)
    print("Validated and exported", flush=True)


if __name__ == "__main__":
    main()
