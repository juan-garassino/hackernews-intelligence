"""How much of virality is the content? The same URL posted twice: do both posts get the same outcome?

For every URL posted at least twice, the first and the second post: viral agreement and the rank correlation of their
points. A ceiling for any model that only knows the content at posting time.

    PYTHONPATH=. uv run python -m hnintel.same_link   → reports/same_link.{json,md}
"""
from __future__ import annotations

import json

from scipy.stats import spearmanr

from hnintel.ml_logic.data import ROOT, load


def main() -> None:
    df = load()
    df["u"] = df.url.fillna("").str.replace(r"^https?://(www\.)?", "", regex=True).str.rstrip("/")
    d = df[df.u.ne("")].sort_values("created").copy()
    d["k"] = d.groupby("u").cumcount()
    j = d[d.k == 0].set_index("u")[["viral", "points", "created"]].join(
        d[d.k == 1].set_index("u")[["viral", "points", "created"]].add_suffix("_2"), how="inner")
    once = j[(j.viral == 1) | (j.viral_2 == 1)]
    late = j[(j.created_2 - j.created) > 86400]
    out = {"urls_posted_twice": len(j), "viral_rate_second_post": float(j.viral_2.mean()),
           "second_viral_if_first_viral": float(j.viral_2[j.viral == 1].mean()),
           "second_viral_if_first_not_viral": float(j.viral_2[j.viral == 0].mean()),
           "urls_viral_at_least_once": len(once), "viral_both_times_share": float(((once.viral == 1) & (once.viral_2 == 1)).mean()),
           "spearman_points": float(spearmanr(j.points, j.points_2).statistic),
           "spearman_points_gap_over_1_day": float(spearmanr(late.points, late.points_2).statistic)}
    (ROOT / "reports" / "same_link.json").write_text(json.dumps(out, indent=1))
    md = ["# The same link posted twice", "", f"{out['urls_posted_twice']:,} URLs posted at least twice (first vs second post).", "",
          f"- second post viral: {100 * out['viral_rate_second_post']:.1f}%",
          f"- if the first was viral: {100 * out['second_viral_if_first_viral']:.1f}%; if it flopped: {100 * out['second_viral_if_first_not_viral']:.1f}%",
          f"- of {out['urls_viral_at_least_once']:,} URLs viral at least once, viral both times: {100 * out['viral_both_times_share']:.1f}%",
          f"- Spearman of the two posts' points: {out['spearman_points']:.2f} (more than a day apart: {out['spearman_points_gap_over_1_day']:.2f})"]
    (ROOT / "reports" / "same_link.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
