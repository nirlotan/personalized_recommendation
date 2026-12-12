"""
The candidate entities of ranks 1-20 in the format of the ranks 81-100 candidates table (Table 7 of results_v4:
category, follower range, entity name with its Twitter handle; * no SocialVec embedding).

    python make_head_entities_table.py

Writes to results/paper_assets/:
  table_head_entities_paper.tex      the paper's top-20 lists (Table 1 of the paper; the top-20 control of Section 3)
  table_head_entities_followers.tex  the 20 most-followed entities of each 100-entity sheet (ranks 1-20 of the LLM
                                     experiments, i.e. the "head" panels of Figure 4)
  head_entities.csv                  both lists, one row per entity
"""
import re
import unicodedata

import pandas as pd

from reproduction.config import CATEGORY_LABELS, PAPER_CATEGORY_ORDER, ROOT
from reproduction.data import load_categories
from reproduction.popularity_bands import popularity_band
from reproduction.embeddings import SocialVec
from run_llm_experiments import load_category_sheets

OUT = ROOT / "results" / "paper_assets"
ENTITY_NAMES = pd.read_csv(ROOT / "reproduction" / "entity_names.csv").set_index("twitter_screen_name")["name"].to_dict()
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text):
    return "".join(SPECIAL.get(ch, ch) for ch in text
                   if ord(ch) < 128 or (unicodedata.category(ch).startswith("L") and ord(ch) <= 0x24F))


def entity_name(display, handle):
    """The mapped real name, else the display name without emoji and other symbols, else the handle."""
    if handle in ENTITY_NAMES:
        return ENTITY_NAMES[handle]
    if not isinstance(display, str):
        return handle
    clean = "".join(ch for ch in display if unicodedata.category(ch) not in ("So", "Sk", "Cf") and ch != "️")
    return re.sub(r"\s+", " ", clean).strip() or handle


def table(entities):
    rows = []
    for cat, g in entities.groupby("category", sort=False):
        names = ", ".join(f"{tex(entity_name(n, h))} {{\\textcolor{{gray}}{{(@{tex(h)})}}}}" + ("" if ok else r"\textsuperscript{*}")
                          for n, h, ok in zip(g["twitter_name"], g["twitter_screen_name"], g["in_socialvec"]))
        rng = f"{g['followers_count'].min() / 1e3:,.0f}K -- {g['followers_count'].max() / 1e3:,.0f}K"
        rows.append(f"{CATEGORY_LABELS[cat]} & {rng} & {names} \\\\")
    return ("\\begin{tabular}{lrp{0.75\\linewidth}}\n\\toprule\nCategory & Followers & Entities \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sv = SocialVec("2020")
    paper, sheets = load_categories(), load_category_sheets()
    lists = {"paper": [], "followers": []}
    for cat in PAPER_CATEGORY_ORDER:
        if cat in paper:
            lists["paper"].append(paper[cat].sort_values("followers_count", ascending=False).assign(category=cat))
        if cat in sheets and len(sheets[cat]) >= 100:  # the categories of the ranks 81-100 experiments
            lists["followers"].append(popularity_band(sheets[cat], 1, 20).assign(category=cat))
    frames = []
    for key, parts in lists.items():
        df = pd.concat(parts, ignore_index=True)
        df["in_socialvec"] = [int(i) in sv for i in df["twitter_user_id"]]
        (OUT / f"table_head_entities_{key}.tex").write_text(table(df), encoding="utf-8")
        frames.append(df.assign(list=key, name=[entity_name(n, h) for n, h in zip(df["twitter_name"], df["twitter_screen_name"])]))
        print(key, df.groupby("category", sort=False).size().to_dict(), "without embedding:", int((~df["in_socialvec"]).sum()))
    pd.concat(frames)[["list", "category", "name", "twitter_screen_name", "twitter_name", "followers_count", "in_socialvec"]].to_csv(
        OUT / "head_entities.csv", index=False)


if __name__ == "__main__":
    main()
