"""
Replacement users for the organizations and likely bots of results/excluded_users.csv (the v3 user sample).

The Section 5 / Tables 9-11 sample (run_band_more_users.py: 200 users per category) is one seeded
random draw of the eligible users of each category (those who follow at least one ranks 81-100
candidate). Each flagged user is replaced by continuing that draw: the next eligible users of the
same category, in the same random order, skipping those that are themselves flagged, by the bot rules
of make_excluded_users.py or as organizations confirmed by reading the bio (REPLACEMENT_ORG_ROWS).
Television station has no further eligible users (198 in all), so its flagged users are not replaced.

    python make_replacement_users.py

Writes results/llm/sample_v3_users.csv (user row, topic, source: kept / replacement); only internal row
ids, the profile data stays in data/.
"""

import pandas as pd

from make_excluded_users import screen
from reproduction.config import RESULTS_DIR, SEED
from reproduction.data import load_categories, load_users
from run_llm_experiments import BAND_USERS_PER_CATEGORY, DEFAULT_BAND, band_setup

REPLACEMENT_ORG_ROWS = {3959: "organization", 5226: "organization", 5254: "possible organization"}
OUT = RESULTS_DIR / "llm" / "sample_v3_users.csv"


def main():
    categories = load_categories()
    users = load_users(categories)
    candidates, _, _ = band_setup(users, categories, DEFAULT_BAND)
    ids = {t: set(c["twitter_user_id"]) for t, c in candidates.items()}
    eligible = users[users["topic"].isin(candidates)]
    eligible = eligible[[not ids[t].isdisjoint(f) for t, f in zip(eligible["topic"], eligible["friends_ids"])]]
    # the draw of run_llm_experiments.band_sample, continued past the 200 users per category
    first = eligible.groupby("topic").sample(n=BAND_USERS_PER_CATEGORY, random_state=SEED)
    order = {t: g.sample(n=len(g), random_state=SEED).index.tolist() for t, g in eligible.drop(first.index).groupby("topic")}
    current = pd.read_csv(RESULTS_DIR / "llm" / "band_per_user_n200.csv.gz", usecols=["user"])["user"]
    flagged = set(pd.read_csv(RESULTS_DIR / "excluded_users.csv")["user"])

    rows = [(u, users.at[u, "topic"], "kept") for u in current if u not in flagged]
    for topic, rest in order.items():
        drawn = [u for u in rest if u in set(current)]
        assert rest[:len(drawn)] == drawn, f"{topic}: the sample is not a prefix of the draw"
        need = sum(users.at[u, "topic"] == topic for u in flagged & set(current))
        pool = rest[len(drawn):]
        reasons = screen(pool)
        picked = [u for u in pool if u not in reasons and u not in REPLACEMENT_ORG_ROWS][:need]
        rows += [(u, topic, "replacement") for u in picked]
        print(f"{topic}: {need} flagged, {len(picked)} replaced")
    out = pd.DataFrame(rows, columns=["user", "topic", "source"])
    out.to_csv(OUT, index=False)
    print(f"{len(out)} users ({(out['source'] == 'replacement').sum()} replacements) -> {OUT}")


if __name__ == "__main__":
    main()
