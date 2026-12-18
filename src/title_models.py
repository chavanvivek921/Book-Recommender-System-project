"""Title-level tutorial models. Fit independently of the ISBN-level hybrid."""

import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits
from week2 import DATA, LOCAL, OUT, U, I, R, T, A, SEED

C = "Image-URL-M"
FILES = ["popular", "pt", "books", "similarity_scores"]


def build(d, books):
    stats = d.groupby(T, observed=True)[R].agg(num_ratings="size", avg_rating="mean")
    explicit = (
        d[d[R] > 0]
        .groupby(T, observed=True)[R]
        .agg(explicit_count="size", explicit_mean="mean")
    )
    stats = stats.join(explicit)
    eligible = stats[stats.num_ratings >= 250]

    def top(col):
        return (
            eligible.sort_values([col, "num_ratings"], ascending=False)
            .head(50)
            .reset_index()
            .merge(books[[T, A, C]], on=T, validate="one_to_one")
        )

    popular = top("avg_rating")[[T, A, C, "num_ratings", "avg_rating"]]
    active = d.groupby(U).size()
    sub = d[d[U].isin(active[active > 200].index)]
    freq = sub.groupby(T, observed=True).size()
    sub = sub[sub[T].isin(freq[freq >= 50].index)]
    pt = sub.pivot_table(
        index=T, columns=U, values=R, aggfunc="mean", observed=True, fill_value=0
    ).astype("float32")
    pt.index = pt.index.astype(str)
    sim = cosine_similarity(pt)
    assert (
        len(popular) == 50
        and popular.num_ratings.ge(250).all()
        and popular.avg_rating.is_monotonic_decreasing
    )
    assert np.allclose(sim, sim.T, atol=1e-5) and np.isfinite(sim).all()
    print(
        "Active users, eligible popular titles, pivot, similarity",
        (active > 200).sum(),
        len(eligible),
        pt.shape,
        sim.shape,
        flush=True,
    )
    return (popular, pt, books, sim), top("explicit_mean")


def load_models():
    # Never unpickle files from an untrusted source.
    return tuple(pd.read_pickle(LOCAL / f"{name}.pkl") for name in FILES)


def recommend(book_name, bundle=None):
    _, pt, books, sim = load_models() if bundle is None else bundle
    query = book_name.strip().casefold()
    names = pt.index.str.casefold()
    matches = np.flatnonzero(names == query)
    if query and not len(matches):
        matches = np.flatnonzero(
            names.str.startswith((query + " (", query + " :", query + ": "))
        )
    if len(matches) != 1:
        return []
    j = int(matches[0])
    order = [i for i in np.argsort(-sim[j], kind="stable") if i != j][:4]
    info = (
        books.drop_duplicates(T).set_index(T).loc[pt.index[order], [A, C]].reset_index()
    )
    info["Cosine"] = sim[j, order]
    return info.to_dict("records")


def score(bundle, train, test):
    pop, pt, books, sim = bundle
    # Test on readers with a liked seed in the training pivot and a new liked title.
    seeds = (
        train[(train[R] >= 8) & train[T].isin(pt.index)]
        .sort_values([R, I], ascending=[False, True])
        .drop_duplicates(U)
    )
    truth = (
        test[(test[R] >= 8) & test[U].isin(seeds[U])].groupby(U)[T].agg(set).to_dict()
    )
    seen = train[train[U].isin(truth)].groupby(U)[T].agg(set).to_dict()
    ranked = pt.index.to_numpy()[np.argsort(-sim, axis=1, kind="stable")]
    result = []
    for name in ["Popularity", "Cosine"]:
        values = []
        shown = set()
        for user, title in seeds[[U, T]].itertuples(index=False, name=None):
            if user not in truth:
                continue
            target = truth[user] - seen[user]
            if not target:
                continue
            pool = pop[T] if name == "Popularity" else ranked[pt.index.get_loc(title)]
            picks = []
            for t in pool:
                if t not in seen[user]:
                    picks.append(t)
                if len(picks) == 4:
                    break
            shown.update(picks)
            hits = np.array([t in target for t in picks])
            disc = 1 / np.log2(np.arange(4) + 2)
            h = hits.sum()
            values.append(
                [
                    h / 4,
                    h / len(target),
                    2 * h / (4 + len(target)),
                    hits @ disc[: len(picks)] / disc[: len(target)].sum(),
                    h > 0,
                ]
            )
        result.append(
            [
                name,
                len(values),
                *np.mean(values, axis=0),
                len(shown),
                len(shown) / len(books),
            ]
        )
    return pd.DataFrame(
        result,
        columns=[
            "Model",
            "Readers",
            "Precision@4",
            "Recall@4",
            "F1@4",
            "NDCG@4",
            "HitRate@4",
            "TitlesShown",
            "Coverage",
        ],
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    LOCAL.mkdir(exist_ok=True)
    books = pd.read_csv(DATA / "Book_Metadata.csv", dtype=str, keep_default_na=False)
    d = pd.read_csv(
        DATA / "Final_Merged_Dataset.csv",
        usecols=[U, I, R],
        dtype={I: str, U: "int32", R: "int8"},
    )
    d[T] = d[I].map(books.set_index(I)[T]).astype("category")
    assert d[T].notna().all()
    # First catalog edition is a stable display representative, independent of ratings.
    display = books.drop_duplicates(T)
    ix = np.random.default_rng(SEED).permutation(len(d))
    train = d.iloc[ix[: len(d) * 7 // 10]]
    test = d.iloc[ix[len(d) * 9 // 10 :]]
    bundle, _ = build(train, display)
    report = score(bundle, train, test)
    print(report.to_string(index=False), flush=True)
    report.to_csv(OUT / "title_test.csv", index=False)
    del train, test, bundle
    bundle, alternative = build(d, display)
    bundle[0].to_csv(OUT / "Top_50_Tutorial.csv", index=False)
    alternative.to_csv(OUT / "Top_50_Explicit.csv", index=False)
    for name, value in zip(FILES, [bundle[0], bundle[1], books, bundle[3]]):
        with (LOCAL / f"{name}.pkl").open("wb") as f:
            pickle.dump(value, f, protocol=5)
    check = load_models()
    assert (
        check[0].equals(bundle[0])
        and check[1].equals(bundle[1])
        and check[2].equals(books)
        and np.array_equal(check[3], bundle[3])
    )
    assert recommend("unmatched book xyz", check) == []
    for title in check[1].index:
        j = check[1].index.get_loc(title)
        assert np.count_nonzero(check[3][j] > 0) >= 5
    examples = []
    for title in [
        "1984",
        "Animal Farm",
        "The Da Vinci Code",
        "Message in a Bottle",
        "The Hobbit",
        "Harry Potter and the Chamber of Secrets",
    ]:
        recs = recommend(title, check)
        print(title, [r[T] for r in recs])
        if recs:
            assert len(recs) == 4 and title not in [r[T] for r in recs]
            examples.extend([dict(Input=title, **r) for r in recs])
    pd.DataFrame(examples).to_csv(OUT / "Examples.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
