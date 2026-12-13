"""
SocialVec on the accounts of the LLM's k = 12 and k = 25 prompts (the like-for-like columns of Tables 9-11) for the
v3 user sample (results/llm/sample_v3_users.csv), at ranks 81-100 and 1-20. No model calls.

The kept users get the values of run_band_more_users.py (band_per_user*_n200*.csv.gz), which this script recomputes and
checks; the replacement users (make_replacement_users.py) get new values the same way (run_llm_experiments.run_band).

    python make_band_socialvec_v3.py

Writes results/llm/band_socialvec_v3_per_user.csv.gz (user, band, socialvec_k12, n_k12_accounts, socialvec_k25,
n_k25_accounts).
"""
import numpy as np
import pandas as pd

from reproduction.config import RESULTS_DIR
from reproduction.data import load_categories, load_users
from reproduction.embeddings import load_metadata
from reproduction.llm import user_samples
from reproduction.popularity_bands import make_candidates
from run_llm_demographics_v2 import select_users
from run_llm_experiments import band_setup

OUT = RESULTS_DIR / "llm"
BANDS = {"81-100": ((81, 100, "original"), "band_per_user_n200.csv.gz"),
         "1-20": ((1, 20, "original"), "band_per_user_1_20_original_n200_users_81_100_original.csv.gz")}


def main():
    categories = load_categories()
    users = load_users(categories)
    metadata = load_metadata()
    names = dict(zip(metadata["twitter_id"].astype(str), metadata["name"]))
    v3 = select_users(users, categories, "v3")
    parts = []
    for label, (band, old_file) in BANDS.items():
        candidates, exclude, sv = band_setup(users, categories, band)
        sample = v3[[t in candidates and not set(candidates[t]["twitter_user_id"]).isdisjoint(f)
                     for t, f in zip(v3["topic"], v3["friends_ids"])]]
        samples = user_samples(sample, categories, names, exclude=exclude)
        ranker = {t: make_candidates(c, sv) for t, c in candidates.items()}
        res = pd.DataFrame({"user": sample.index, "band": label})
        for k in (12, 25):
            ap = []
            for user_row, user in sample.iterrows():
                cand = ranker[user["topic"]]
                relevant = [cand.position[int(f)] for f in user["friends_ids"] if int(f) in cand.position]
                ap.append(cand.average_precision(sv.average(sv.indices(samples.at[user_row, f"llm_k{k}"])), relevant))
            res[f"socialvec_k{k}"] = ap
            res[f"n_k{k}_accounts"] = samples[f"llm_k{k}"].apply(len).values
        old = pd.read_csv(OUT / old_file, usecols=["user", "socialvec_k12", "n_k12_accounts", "socialvec_k25", "n_k25_accounts"])
        m = res.merge(old, on="user", suffixes=("", "_old"))
        for c in ("socialvec_k12", "n_k12_accounts", "socialvec_k25", "n_k25_accounts"):
            assert np.allclose(m[c], m[f"{c}_old"]), c
        print(f"{label}: {len(res)} users, {len(m)} match the earlier values, {len(res) - len(m)} new")
        parts.append(res)
    pd.concat(parts).to_csv(OUT / "band_socialvec_v3_per_user.csv.gz", index=False)


if __name__ == "__main__":
    main()
