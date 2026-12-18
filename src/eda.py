"""Aggregate only linked records. Never construct the dense user by book grid."""

from data_preprocessing import (
    OUT,
    REP,
    PRIVATE,
    read,
    I,
    U,
    R,
    T,
    A,
    P,
    Y,
    F,
    G,
    groups,
)
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from textwrap import shorten


def main():
    m, b, u = [
        read(OUT / f"{n}.csv")
        for n in ["Final_Merged_Dataset", "Cleaned_Books", "Cleaned_Users"]
    ]
    x = m[m[R] > 0]
    books = (
        m.groupby(I)
        .size()
        .rename("Interactions")
        .to_frame()
        .join(x.groupby(I)[R].agg(Explicit="size", Mean="mean"))
        .join(b.set_index(I))
    )
    books["Explicit"] = books.Explicit.fillna(0).astype(int)
    users = (
        m.groupby(U)
        .size()
        .rename("Interactions")
        .to_frame()
        .join(u.set_index(U)[[G, "Country"]])
    )
    popular = books.sort_values("Interactions", ascending=False, kind="stable")
    best = books[books.Explicit >= 50].sort_values(
        ["Mean", "Explicit"], ascending=False
    )
    for name, d in [("Book_Summary", books), ("User_Summary", users)]:
        d.to_csv(OUT / f"{name}.csv")
    popular.head(50).to_csv(REP / "Top_50_Popular_Books.csv")
    best.head(20).to_csv(REP / "Highest_Rated.csv")
    agebooks = (
        m.groupby([G, I])
        .size()
        .rename("Interactions")
        .reset_index()
        .sort_values("Interactions", ascending=False)
        .groupby(G)
        .head(5)
        .merge(b[[I, T]], on=I, validate="many_to_one")
    )
    agebooks.sort_values(G, kind="stable").to_csv(
        REP / "Age_Favorites.csv", index=False
    )
    age = x.groupby(G)[R].agg(["mean", "size"]).reindex(groups)
    age["Users"] = users[G].value_counts()
    age.to_csv(REP / "Age.csv")
    countries = users.Country.value_counts()
    countries.head(20).to_csv(REP / "Countries.csv")
    authors = books.groupby(A).Interactions.sum().nlargest(15)
    pubs = books.groupby(P).Interactions.sum().nlargest(15)
    pubs.to_csv(REP / "Publishers.csv")
    users.Interactions.nlargest(20).to_csv(PRIVATE / "Active.csv")
    q = read(REP / "Quality.csv")
    fields = read(REP / "Fields.csv")
    sns.set_theme(style="whitegrid", font_scale=0.94)
    report = [
        "# Week 1 | Linked readers and editions",
        f"{len(users):,} users × {len(books):,} editions give {len(users)*len(books):,} possible pairs. With {len(m):,} unique interactions the matrix is {1-len(m)/(len(users)*len(books)):.6%} empty. An absent pair carries no observed feedback.",
        f"{(users.Interactions>200).sum():,} users exceed 200 interactions and {(books.Interactions>=50).sum():,} editions reach 50. Both counts use all linked data. Neither rule filters the export.",
        f"{len(u)-len(users):,} registered users and {len(b)-len(books):,} catalog editions have no linked history. Another {(books.Explicit==0).sum():,} linked editions lack explicit scores. Plan a popularity fallback for new readers and metadata discovery for unseen editions.",
    ]

    def save(ax, name, title, xlabel, ylabel, caption):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.title.set_fontweight("bold")
        ax.set_title(title, pad=14)
        sns.despine()
        plt.tight_layout()
        plt.savefig(REP / "figures" / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close()
        report.append(f"## {title}\n\n{caption}\n\n![{title}](figures/{name}.png)")

    def bars(s, name, title, label, caption, h=False):
        _, ax = plt.subplots(figsize=(11, max(4, len(s) * 0.38 + 1) if h else 5))
        args = dict(ax=ax, color="#147d80", legend=False)
        labels = s.index.astype(str)
        if h:
            sns.barplot(x=s.values, y=labels, orient="h", **args)
        else:
            sns.barplot(x=labels, y=s.values, **args)
        ax.bar_label(
            ax.containers[0],
            fmt=lambda v: f"{v:,.2f}" if name == "means" else f"{v:,.0f}",
            padding=3,
            fontsize=9,
        )
        ax.margins(x=0.22 if h else 0.02, y=0.14)
        save(
            ax,
            name,
            title,
            label if h else s.index.name or "",
            "" if h else label,
            caption,
        )

    def comparison(d, name, title, caption):
        ax = d.plot.barh(figsize=(9, 5), color=["#d38730", "#126672"])
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(ax, name, title, "Count", "", caption)

    missing = (
        fields[fields.Stage != "Final"]
        .pivot_table(aggfunc="sum", index="Field", columns="Stage", values="Missing")[
            ["Raw", "Clean"]
        ]
        .fillna(0)
    )
    comparison(
        missing[missing.max(axis=1) > 0],
        "missing",
        "Missing cells by field (log + linear scale)".replace(
            " (log + linear scale)", ""
        ),
        "Age dominates missingness. Invalid years and ages become blank. Metadata placeholders and shifted field repairs account for the decreases.",
    )
    comparison(
        q[q.Stage != "Final"].pivot(index="Table", columns="Stage", values="Rows")[
            ["Raw", "Clean"]
        ],
        "cleaning",
        "Rows before reference checks",
        "User coverage is unchanged. Ratings lose invalid codes and repeated pairs before joining. See Quality.csv for exact counts and Fields.csv for null percentages.",
    )
    ratings = m[R].value_counts().sort_index()
    bars(
        ratings,
        "scores",
        "Recorded scores including implicit zeros",
        "Interactions",
        f"The most frequent explicit score is {ratings.iloc[1:].idxmax()}. Zero records activity without a preference score.",
    )
    bars(
        m[F].value_counts(),
        "feedback",
        "Feedback by type",
        "Interactions",
        f"{len(x):,} explicit and {len(m)-len(x):,} implicit records. Including zeros in a mean would depress scores for highly browsed editions.",
    )
    bars(
        age.Users,
        "ages",
        "Age bands of distinct linked readers",
        "Readers",
        f"{age.Users.Unknown/len(users):.1%} of readers have unknown age. Avoid generalizing from reported ages to all readers.",
    )
    bars(
        age["mean"],
        "means",
        "Explicit scores by reader age",
        "Mean score (1–10)",
        "Each explicit score has equal weight, so prolific readers influence the means more. See Age.csv for sample sizes.",
    )
    for df, col, name, title, caption in [
        (
            popular,
            "Interactions",
            "popular",
            "20 most frequently recorded editions",
            f"{popular.iloc[0][T]} leads with {popular.iloc[0].Interactions:,} interactions. Activity alone does not imply approval.",
        ),
        (
            best,
            "Mean",
            "best",
            "20 highest means among editions with 50+ explicit ratings",
            f"{best.iloc[0][T]} leads at {best.iloc[0].Mean:.2f} across {best.iloc[0].Explicit:,} scores. Fifty votes limit the influence of isolated perfect scores. Ties favor larger samples.",
        ),
    ]:
        s = df.head(20)[col].copy()
        s.index = [
            shorten(t, 42, placeholder="...") + " / " + i
            for i, t in df.head(20)[T].items()
        ]
        bars(s, name, title, col, caption, True)
    bars(
        authors,
        "authors",
        "Authors with the most interactions",
        "Interactions",
        f"{authors.index[0]} leads. Publisher leader is {pubs.index[0]}. Credits use source spelling so aliases may split totals.",
        True,
    )
    years = books[Y].dropna().astype(int)
    ax = sns.histplot(years, bins=60, color="#147d80")
    ax.set_yscale("log")
    save(
        ax,
        "years",
        "Publication years of linked editions",
        "Year",
        "Editions (log scale)",
        f"The modal year is {years.mode()[0]}. {books[Y].isna().sum():,} unknown years are excluded.",
    )
    active = users.Interactions.nlargest(15).copy()
    active.index = ["Rank " + str(i + 1) for i in range(len(active))]
    bars(
        active,
        "active",
        "15 most active readers by rank",
        "Interactions",
        f"The busiest reader accounts for {active.max():,} records. User IDs stay in the local Active.csv.",
        True,
    )
    for table, name in [(books, "book"), (users, "user")]:
        s = table.Interactions
        ax = sns.histplot(x=s, log_scale=True, bins=32, color="#147d80")
        ax.set_yscale("log")
        save(
            ax,
            name,
            "Interactions per " + name,
            "Interactions (log scale)",
            name.title() + " count (log scale)",
            f"Median {s.median():g}, maximum {s.max():,}. {s.eq(1).mean():.1%} have only one interaction, making shared history scarce.",
        )
    report.append(
        f"## Location and age favorites\n\nThe most common reported country label is {countries.index[0]} ({countries.iloc[0]:,} linked users). Country labels are approximate. Countries.csv lists the top 20. Age_Favorites.csv gives five leaders per band by activity.\n\n"
        + "\n".join(
            f"- {row[G]} — {row[T]} ({row.Interactions:,})"
            for _, row in agebooks.drop_duplicates(G).iterrows()
        )
    )
    (REP / "EDA_Report.md").write_text("\n\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
