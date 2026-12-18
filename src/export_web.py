"""Compile reader-free serving data from trusted local Week 2 artifacts."""

import html
import json
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits
from week2 import LOCAL, ROOT, OUT, T, I, A, BLENDS, components, transposes


def export():
    m, text, _, books, choice = joblib.load(LOCAL / "hybrid.joblib")
    pivot = pd.read_pickle(LOCAL / "pt.pkl")
    sim = pd.read_pickle(LOCAL / "similarity_scores.pkl")
    pop = pd.read_csv(OUT / "Top_50_Tutorial.csv")
    rated = pd.read_csv(OUT / "Top_50_Explicit.csv")
    titles = list(dict.fromkeys([*pivot.index, *pop[T], *rated[T]]))
    # Choose the most frequently observed edition as the seed for each title.
    first = (
        books.assign(n=m["pop"])
        .sort_values("n", ascending=False, kind="stable")
        .drop_duplicates(T)
    )
    lookup = dict(zip(first[T], map(int, first.index)))
    seeds = np.array([lookup[t] for t in titles])
    catalog = {}

    def record(idx):
        row = books.iloc[idx]
        key = row[I]
        if key not in catalog:
            author = html.unescape(row[A])
            catalog[key] = dict(
                title=html.unescape(row[T]),
                author=author.title() if author.isupper() else author,
            )
        return key

    keys = [record(i) for i in seeds]
    for j in range(len(pivot)):
        catalog[keys[j]]["similar"] = [
            keys[i] for i in np.argsort(-sim[j], kind="stable") if i != j
        ][:4]
    # A single virtual reader likes one book. Project that row into the trained
    # SVD space and query the original training population for user neighbors.
    tr = transposes(m, text)
    base = m["x"].shape[0]
    virtual = sp.csr_matrix(
        (np.ones(len(seeds), dtype="f"), (np.arange(len(seeds)), seeds)),
        shape=(len(seeds), len(books)),
    )
    m["xu"] = sp.vstack([m["xu"], virtual], format="csr")
    m["left"] = np.vstack([m["left"], virtual @ m["right"].T])
    original = m["x"]
    m["x"] = sp.vstack([original, virtual], format="csr")
    tr = (
        sp.hstack([tr[0], sp.csr_matrix(virtual.T.shape, dtype="f")], format="csr"),
        *tr[1:],
    )
    weights = BLENDS[choice["ranking"]]
    for start in range(0, len(seeds), 8):
        batch = np.arange(start, min(start + 8, len(seeds)))
        signals = components(m, text, base + batch, tr)
        score = np.zeros_like(signals[0])
        for part, weight in zip(signals, weights):
            part[np.arange(len(batch)), seeds[batch]] = 0
            np.maximum(part, 0, out=part)
            part /= np.maximum(part.max(axis=1, keepdims=True), 1e-8)
            score += weight * part
        for j, row in zip(batch, score):
            picks = []
            used = {catalog[keys[j]]["title"].casefold()}
            pool = np.argpartition(-row, 100)[:100]
            for i in pool[np.argsort(-row[pool])]:
                title = html.unescape(books.at[i, T]).casefold()
                if title not in used:
                    used.add(title)
                    picks.append(record(i))
                if len(picks) == 4:
                    break
            assert len(picks) == 4
            catalog[keys[j]]["hybrid"] = picks
    for df, metric, count, out in [
        (pop, "avg_rating", "num_ratings", "activity"),
        (rated, "explicit_mean", "explicit_count", "rated"),
    ]:
        for _, row in df.iterrows():
            catalog[record(lookup[row[T]])][out] = [
                round(row[metric], 2),
                int(row[count]),
            ]
    data = dict(
        books=catalog,
        search=keys,
        activity=[record(lookup[t]) for t in pop[T]],
        rated=[record(lookup[t]) for t in rated[T]],
    )
    (ROOT / "catalog.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8"
    )
    print(len(keys), len(catalog), choice)


if __name__ == "__main__":
    with threadpool_limits(1):
        export()
