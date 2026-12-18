"""Leafmark | serve a reader-free snapshot of the Week 2 models."""

from pathlib import Path
import json
import os
import re
import unicodedata
from flask import Flask, render_template, request, redirect, url_for, abort

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384
data = json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf8"))
books = data["books"]
seeds = set(data["search"])


def norm(value):
    return " ".join(
        re.findall(
            r"[a-z0-9]+",
            unicodedata.normalize("NFKD", value.casefold())
            .encode("ascii", "ignore")
            .decode(),
        )
    )


index = {k: (norm(books[k]["title"]), norm(books[k]["author"])) for k in data["search"]}


def matches(query):
    q = norm(query[:300])
    if not q:
        return []
    return sorted(
        [k for k, (t, a) in index.items() if q in t or q in a],
        key=lambda k: (
            index[k][0] != q,
            not index[k][0].startswith(q),
            len(index[k][0]),
            k,
        ),
    )


@app.context_processor
def context():
    return dict(books=books, seeds=seeds)


@app.get("/")
def home():
    mode = "activity" if request.args.get("sort") == "activity" else "rated"
    return render_template("index.html", mode=mode, items=data[mode], page="home")


@app.get("/search")
def search():
    return [
        dict(id=k, title=books[k]["title"], author=books[k]["author"])
        for k in matches(request.args.get("q", ""))[:7]
    ]


@app.get("/recommend")
@app.route("/recommend_books", methods=["POST"])
def recommend():
    q = request.values.get("user_input", request.values.get("q", "")).strip()[:300]
    key = request.values.get("id")
    if key is not None and key not in seeds:
        abort(404)
    results = matches(q)
    if not key and results and (len(results) == 1 or index[results[0]][0] == norm(q)):
        return redirect(url_for("recommend", _method="GET", id=results[0]), code=303)
    if key:
        mode = (
            "similar"
            if request.values.get("mode") == "similar" and "similar" in books[key]
            else "hybrid"
        )
        return render_template(
            "index.html", page="results", seed=key, mode=mode, items=books[key][mode]
        )
    return render_template(
        "index.html",
        page="search",
        q=q,
        items=results[:20] if q else data["search"][:10],
    )


@app.get("/saved")
def saved():
    ids = list(
        dict.fromkeys(i for i in request.args.get("ids", "").split(",") if i in books)
    )
    return render_template("index.html", page="saved", items=ids[:100])


@app.get("/health")
def health():
    return {"status": "ok", "searchable": len(seeds)}


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)))
