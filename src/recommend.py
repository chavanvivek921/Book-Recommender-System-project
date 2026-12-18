"""Local top-10 inference. Load only the model you trained yourself."""

import argparse
import numpy as np
import joblib
from week2 import LOCAL, I, T, A, K, rankings, transposes, predict
from threadpoolctl import threadpool_limits


def recommend(bundle, user_id):
    m, text, users, books, choice = bundle
    idx = np.searchsorted(users, user_id)
    if idx == len(users) or users[idx] != user_id:
        top = np.argsort(-m["pop"], kind="stable")[:K]
        estimates = m["mu"] + m["ib"][top]
        source = "Popularity fallback"
    else:
        name = choice["ranking"]
        top = rankings(m, text, np.array([idx]), [name], transposes(m, text))[name][0]
        estimates = predict(m, np.full(K, idx), top, choice["rating"])
        source = name
    result = books.iloc[top][[I, T, A]].copy()
    result["Estimated rating"] = np.clip(estimates, 1, 10).round(2)
    result["Method"] = source
    return result.reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("user_id", type=int)
    args = parser.parse_args()
    with threadpool_limits(1):
        print(
            recommend(joblib.load(LOCAL / "hybrid.joblib"), args.user_id).to_string(
                index=False
            )
        )
