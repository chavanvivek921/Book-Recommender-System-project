"""Train and evaluate a two-head book recommender, then refit for local use."""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "reports/week2"
LOCAL = ROOT / "models"
SEED = 708
K = 10
SAMPLE = 500
U, I, R = "User-ID", "ISBN", "Book-Rating"
T, A, P = "Book-Title", "Book-Author", "Publisher"
# Component weights follow popularity, latent factors, user KNN, item KNN, text.
BLENDS = {
    "Popularity": [1, 0, 0, 0, 0],
    "SVD": [0, 1, 0, 0, 0],
    "User KNN": [0, 0, 1, 0, 0],
    "Item KNN": [0, 0, 0, 1, 0],
    "Content": [0, 0, 0, 0, 1],
    "Hybrid balanced": [0.1, 0.15, 0.25, 0.25, 0.25],
    "Hybrid collaborative": [0.05, 0.1, 0.35, 0.4, 0.1],
    "Hybrid content": [0.05, 0.1, 0.15, 0.2, 0.5],
}
RATING = {
    "Mean": None,
    "Bias": (0, 0),
    "Residual SVD": (1, 0),
    "Author + bias": (0, 1),
    "Hybrid light": (0.25, 0.5),
    "Hybrid full": (1, 1),
    "Hybrid author": (0.05, 1),
}


def load():
    books = pd.read_csv(
        DATA / "Book_Metadata.csv",
        usecols=[I, T, A, P],
        dtype=str,
        keep_default_na=False,
    )
    d = pd.read_csv(
        DATA / "Final_Merged_Dataset.csv",
        usecols=[U, I, R],
        dtype={I: str, U: "int32", R: "int8"},
    )
    assert (
        books[I].is_unique
        and not d.duplicated([U, I]).any()
        and d[R].between(0, 10).all()
    )
    users = np.sort(d[U].unique())
    items = pd.Index(books[I]).get_indexer(d[I]).astype("int32")
    assert items.min() >= 0
    return (
        books,
        users,
        np.column_stack([np.searchsorted(users, d[U]).astype("int32"), items, d[R]]),
    )


def split(rows):
    ix = np.random.default_rng(SEED).permutation(len(rows))
    assert np.unique(ix).size == len(rows)
    return np.split(rows[ix], [len(ix) * 7 // 10, len(ix) * 9 // 10])


def features(books):
    def tokens():
        for title, author, publisher in books[[T, A, P]].itertuples(
            index=False, name=None
        ):
            v = {
                "t:" + word: 1
                for word in re.findall(r"\w{3,}", title.casefold())
                if word
                not in {"the", "and", "for", "with", "from", "book", "novel", "unknown"}
            }
            if author != "Unknown":
                v["a:" + author.casefold()] = 3
            if publisher != "Unknown":
                v["p:" + publisher.casefold()] = 0.4
            yield v

    x = FeatureHasher(
        n_features=2**20, alternate_sign=False, dtype=np.float32
    ).transform(tokens())
    idf = (
        np.log((1 + x.shape[0]) / (1 + np.bincount(x.indices, minlength=x.shape[1])))
        + 1
    )
    x.data *= idf[x.indices]
    return normalize(x, copy=False)


def factors(x, rank=16):
    left, s, right = randomized_svd(x, n_components=rank, n_iter=3, random_state=SEED)
    return (left * s).copy(), right.copy()


def shrink(index, values, n, reg):
    return (
        np.bincount(index, weights=values, minlength=n)
        / (np.bincount(index, minlength=n) + reg)
    ).astype("f")


def fit(rows, shape, author):
    u, i, r = rows.T
    # Track all exposures separately, even low explicit scores.
    seen = sp.csr_matrix((np.ones(len(i), dtype="int8"), (u, i)), shape=shape)
    w = np.where(r == 0, 0.35, np.clip((r - 4) / 6, 0, 1)).astype("f")
    x = sp.csr_matrix((w, (u, i)), shape=shape)
    x.eliminate_zeros()
    xu = normalize(x)
    xi = normalize(x.T.tocsr())
    popularity = np.log1p(np.bincount(i, minlength=shape[1])).astype("f")
    left, right = factors(xu)
    mask = r > 0
    u, i, r = u[mask], i[mask], r[mask].astype("f")
    mu = float(r.mean())
    ub = np.zeros(shape[0], dtype="f")
    for _ in range(5):
        ib = shrink(i, r - mu - ub[u], shape[1], 15)
        ub = shrink(u, r - mu - ib[i], shape[0], 6)
    err = r - mu - ub[u] - ib[i]
    ru, ri = factors(sp.csr_matrix((err, (u, i)), shape=shape))
    # Shrink reader-specific author residuals towards zero.
    ua = sp.csr_matrix((err, (u, author[i])), shape=(shape[0], int(author.max()) + 1))
    counts = sp.csr_matrix((np.ones_like(err), (u, author[i])), shape=ua.shape)
    ua.data /= counts.data + 3
    return dict(
        seen=seen,
        x=x,
        xu=xu,
        xi=xi,
        pop=popularity,
        left=left,
        right=right,
        mu=mu,
        ub=ub,
        ib=ib,
        ru=ru,
        ri=ri,
        ua=ua,
        author=author,
    )


def predict(model, u, i, name):
    weights = RATING[name]
    if weights is None:
        return np.full(len(u), model["mu"])
    base = model["mu"] + model["ub"][u] + model["ib"][i]
    latent = np.einsum("ij,ji->i", model["ru"][u], model["ri"][:, i])
    a = model["author"][i]
    content = np.asarray(model["ua"][u, a]).ravel() if len(u) else np.array([])
    return np.clip(
        base + weights[0] * latent + weights[1] * np.where(a == 0, 0, content), 1, 10
    )


def rating_metrics(model, rows, names):
    u, i, y = rows[rows[:, 2] > 0].T
    result = []
    for name in names:
        p = predict(model, u, i, name)
        delta = p - y
        result.append(
            [
                name,
                len(y),
                np.sqrt(np.mean(delta**2)),
                np.abs(delta).mean(),
                (np.abs(delta) <= 1).mean(),
                (np.rint(p) == y).mean(),
            ]
        )
    return pd.DataFrame(
        result,
        columns=["Model", "Ratings", "RMSE", "MAE", "Within1", "RoundedAccuracy"],
    ).set_index("Model")


def neighbors(matrix, transpose, ids, k):
    sim = (matrix[ids] @ transpose).tocsr()
    for j, idx in enumerate(ids):
        sl = slice(sim.indptr[j], sim.indptr[j + 1])
        vals = sim.data[sl]
        vals[sim.indices[sl] == idx] = 0
        if len(vals) > k:
            vals[np.argpartition(vals, -k)[:-k]] = 0
    sim.eliminate_zeros()
    return sim


def components(m, text, ids, transposes):
    x = m["x"][ids]
    ut, it, tt = transposes
    user = (neighbors(m["xu"], ut, ids, 40) @ m["x"]).toarray()
    # Limit item-neighbor expansion to ten strongest seeds per reader.
    seeds = []
    for j in range(len(ids)):
        row = x[j]
        seeds.append(row.indices[np.argsort(-row.data, kind="stable")[:10]])
    unique = np.unique(np.concatenate(seeds))
    item = np.zeros_like(user)
    if len(unique):
        links = neighbors(m["xi"], it, unique, 60)
        item = (x[:, unique] @ links).toarray()
    content = (normalize(x @ text) @ tt).toarray()
    svd = m["left"][ids] @ m["right"]
    return [np.broadcast_to(m["pop"], user.shape).copy(), svd, user, item, content]


def rankings(m, text, ids, names, transposes):
    parts = components(m, text, ids, transposes)
    seen = m["seen"][ids].nonzero()
    for part in parts:
        part[seen] = 0
        np.maximum(part, 0, out=part)
        part /= np.maximum(part.max(axis=1, keepdims=True), 1e-8)
    result = {}
    for name in names:
        # A tiny popularity tie-break also supplies the fallback for empty histories.
        score = parts[0] * 1e-6
        for weight, part in zip(BLENDS[name], parts):
            if weight:
                score += weight * part
        score[seen] = -np.inf
        top = np.argpartition(score, -K, axis=1)[:, -K:]
        order = np.argsort(-np.take_along_axis(score, top, axis=1), axis=1)
        result[name] = np.take_along_axis(top, order, axis=1)
        assert np.isfinite(np.take_along_axis(score, result[name], axis=1)).all()
        assert all(
            not np.intersect1d(m["seen"][u].indices, items).size
            for u, items in zip(ids, result[name])
        )
    return result


def transposes(m, text):
    return tuple(t.T.tocsr() for t in [m["xu"], m["xi"], text])


def rank_metrics(m, text, rows, names, seed):
    relevant = rows[rows[:, 2] >= 8]
    eligible = np.unique(relevant[:, 0])
    sample = np.random.default_rng(seed).choice(
        eligible, min(SAMPLE, len(eligible)), replace=False
    )
    truth = {int(u): set() for u in sample}
    for u, i, _ in relevant:
        if u in truth:
            truth[u].add(i)
    discounts = 1 / np.log2(np.arange(K) + 2)
    scores = {name: [] for name in names}
    coverage = {name: set() for name in names}
    tr = transposes(m, text)
    for start in range(0, len(sample), 8):
        ids = sample[start : start + 8]
        for name, top in rankings(m, text, ids, names, tr).items():
            for u, items in zip(ids, top):
                coverage[name].update(items)
                targets = truth[u]
                hits = np.array([i in targets for i in items])
                scores[name].append(
                    [
                        hits.mean(),
                        hits.sum() / len(targets),
                        hits @ discounts / discounts[: len(targets)].sum(),
                        hits.any(),
                        2 * hits.sum() / (K + len(targets)),
                    ]
                )
    cold = (m["seen"][sample].getnnz(axis=1) == 0).sum()
    print(
        "Eligible, sampled, cold readers", len(eligible), len(sample), cold, flush=True
    )
    df = pd.DataFrame(
        {n: np.mean(v, axis=0) for n, v in scores.items()},
        index=["Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "F1@10"],
    ).T
    df.index.name = "Model"
    df["Coverage"] = [len(coverage[n]) / text.shape[0] for n in df.index]
    return df.assign(Eligible=len(eligible), Sample=len(sample), Cold=cold)


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    books, users, rows = load()
    train, val, test = split(rows)
    shape = len(users), len(books)
    author = pd.factorize(books[A].str.casefold().replace("unknown", np.nan))[0] + 1
    text = features(books)
    print("Fitting", shape, flush=True)
    m = fit(train, shape, author)
    summary = []
    for name, z in zip(["train", "validation", "test"], [train, val, test]):
        summary.append(
            [
                name,
                len(z),
                (z[:, 2] > 0).sum(),
                (z[:, 2] >= 8).sum(),
                np.unique(z[:, 0]).size,
                (m["seen"].getnnz(axis=1)[z[:, 0]] == 0).sum(),
                (m["seen"].getnnz(axis=0)[z[:, 1]] == 0).sum(),
            ]
        )
    pd.DataFrame(
        summary,
        columns=[
            "Split",
            "Rows",
            "Explicit",
            "Relevant",
            "Users",
            "ColdUserRows",
            "ColdItemRows",
        ],
    ).to_csv(OUT / "split.csv", index=False)
    chosen = {}
    for stage, z, seed in [("validation", val, 709), ("test", test, 710)]:
        ratings = rating_metrics(
            m,
            z,
            (
                list(RATING)
                if not chosen
                else ["Mean", "Bias", "Residual SVD", "Author + bias", chosen["rating"]]
            ),
        )
        ratings.to_csv(OUT / f"{stage}_ratings.csv")
        print(ratings, flush=True)
        ranking = rank_metrics(
            m,
            text,
            z,
            list(BLENDS) if not chosen else [*list(BLENDS)[:5], chosen["ranking"]],
            seed,
        )
        ranking.to_csv(OUT / f"{stage}_ranking.csv")
        print(ranking, flush=True)
        if stage == "validation":
            chosen["rating"] = ratings.loc[
                ratings.index.str.startswith("Hybrid"), "RMSE"
            ].idxmin()
            chosen["ranking"] = ranking.loc[
                ranking.index.str.startswith("Hybrid"), "NDCG@10"
            ].idxmax()
            (OUT / "selected.json").write_text(json.dumps(chosen, indent=2))
    del m
    # Only after final scoring, rebuild using all available activity.
    final = fit(rows, shape, author)
    joblib.dump(
        (final, text, users, books, chosen), LOCAL / "hybrid.joblib", compress=1
    )
    print("Saved full-data model", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        evaluate()
