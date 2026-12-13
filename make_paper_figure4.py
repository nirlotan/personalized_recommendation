"""
Paper version of Figure 4: overall MAP per method for the head (ranks 1-20) and torso (ranks 81-100) entities,
GPT-6 Luna and Claude Haiku 5.5, with significance markers.

    python make_paper_figure4.py [--version v3|v2]

v3 (default) reads the v3 results: every "50 names" prompt lists 50 named accounts, and the organizations and likely
bots are replaced by other users from the same seeded draw (results/llm/sample_v3_users.csv). v2 reads the v2 results
and leaves those users out (results/excluded_users.csv), as in results_v4.html.

Writes results/paper_assets/figure4_methods.{png,pdf} (2 x 2 panels), one file per panel and figure4_caption.tex.
Markers are paired Wilcoxon tests over users: * vs. the LLM with no user information, † vs. demographics.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from reproduction.config import ROOT

LLM = ROOT / "results" / "llm"
OUT = ROOT / "results" / "paper_assets"
GRAY, PURPLE, ORANGE, GREEN = "#c4c3b8", "#7b68c8", "#d2673a", "#5fb07a"
METHODS = [("random", "Random ranking", GRAY), ("popularity", "Popularity (follower count)", GRAY),
           ("socialvec", "SocialVec", GRAY), ("ap_baseline", "LLM, One-fit-all", PURPLE),
           ("ap_gpt-4o", "LLM, demographic-based", ORANGE), ("ap_k6", "LLM, k=6", GREEN), ("ap_k12", "LLM, k=12", GREEN),
           ("ap_k25", "LLM, k=25", GREEN), ("ap_k50", "LLM, k=50", GREEN)]
BANDS = [("1-20", "Head entities"), ("81-100", "Torso entities")]
MODELS = [("luna", "GPT-6 Luna"), ("haiku", "Claude Haiku 5.5")]
NOTE = ("Markers are paired Wilcoxon tests over users: * vs. the LLM with no user information, † vs. the demographics "
        "condition (*/† p < 0.05, **/†† p < 0.01, ***/††† p < 0.001, n.s. not significant).")


def load(version):
    excluded = set(pd.read_csv(ROOT / "results" / "excluded_users.csv")["user"])
    luna = pd.read_csv(LLM / f"demographics_{version}_per_user.csv.gz")
    haiku = pd.read_csv(LLM / f"demographics_{version}_claude-haiku-5-5_per_user.csv.gz").merge(
        luna[["user", "band", "random", "popularity", "socialvec"]], on=["user", "band"])
    if version == "v3":  # the flagged users were replaced, not just dropped
        assert not (set(luna["user"]) | set(haiku["user"])) & excluded
    return {"luna": luna[~luna["user"].isin(excluded)], "haiku": haiku[~haiku["user"].isin(excluded)]}


def stars(p, sym="*"):
    return sym * 3 if p < 0.001 else sym * 2 if p < 0.01 else sym if p < 0.05 else "n.s."


def panel_data(users, band):
    g = users[users["band"] == band]
    maps = g.groupby("topic")[[c for c, _, _ in METHODS]].mean().mean()  # mean over categories of the per-category MAP
    p = lambda x, y: wilcoxon(g[x] - g[y]).pvalue
    marks = {"ap_gpt-4o": stars(p("ap_gpt-4o", "ap_baseline"))}
    for c in ("ap_k6", "ap_k12", "ap_k25", "ap_k50"):
        marks[c] = f"{stars(p(c, 'ap_baseline'))} {stars(p(c, 'ap_gpt-4o'), '†')}"
    return maps, marks


def draw(ax, maps, marks, title):
    y = np.arange(len(METHODS))[::-1]
    for yi, (c, label, color) in zip(y, METHODS):
        v, llm = maps[c], color != GRAY
        ax.barh(yi, v, 0.62, color=color)
        ax.annotate(f"{v:.3f}", (v, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9,
                    fontweight="bold" if llm else "normal", color="#222222" if llm else "#55534d")
        if c in marks:
            ax.annotate(marks[c], (v, yi), xytext=(42, 0), textcoords="offset points", va="center", fontsize=8.5, color="#333333")
    ax.set_yticks(y, [label for _, label, _ in METHODS])
    for tick, (_, _, color) in zip(ax.get_yticklabels(), METHODS):
        tick.set_fontweight("bold" if color != GRAY else "normal")
    ax.set_xlim(0, 0.95)
    ax.set_xticks(np.arange(0, 0.81, 0.1))
    ax.set_xlabel("MAP")
    ax.set_title(title, loc="left", fontsize=11, pad=8)
    ax.grid(axis="x", color="#e4e2dc")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=("v2", "v3"), default="v3")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    users = load(args.version)
    for m, _ in MODELS:
        print(m, users[m].groupby("band")["user"].nunique().to_dict())
    data = {(b, m): panel_data(users[m], b) for b, _ in BANDS for m, _ in MODELS}

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4))
    for i, (b, btitle) in enumerate(BANDS):
        for j, (m, mtitle) in enumerate(MODELS):
            draw(axes[i, j], *data[(b, m)], f"{btitle} · {mtitle}")
    fig.tight_layout(w_pad=3, h_pad=2.5, rect=(0, 0.035, 1, 1))
    fig.text(0.5, 0.008, NOTE, ha="center", va="bottom", fontsize=8.5, color="#444444")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure4_methods.{ext}", dpi=200)
    plt.close(fig)

    for b, btitle in BANDS:
        for m, mtitle in MODELS:
            fig, ax = plt.subplots(figsize=(6.3, 3.5))
            draw(ax, *data[(b, m)], f"{btitle} · {mtitle}")
            name = f"figure4_{btitle.split()[0].lower()}_{m}"
            for ext in ("png", "pdf"):
                fig.savefig(OUT / f"{name}.{ext}", dpi=200)
            plt.close(fig)

    tex = NOTE.replace("†", r"\textdagger{}").replace("<", "$<$")
    (OUT / "figure4_caption.tex").write_text(tex + "\n", encoding="utf-8")
    for (b, m), (maps, marks) in data.items():
        print(b, m, {c: f"{maps[c]:.3f} {marks.get(c, '')}".strip() for c, _, _ in METHODS})


if __name__ == "__main__":
    main()
