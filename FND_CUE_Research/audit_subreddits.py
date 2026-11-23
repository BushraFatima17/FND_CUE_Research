"""
In Fakeddit the label is decided by the subreddit, so overall accuracy can hide a model that has
only learned to recognise a few communities. This script joins each prediction back to its
subreddit (used for auditing ONLY, never as a model feature) and prints per-subreddit accuracy.

  python audit_subreddits.py --split val  --tag _nometa     
  python audit_subreddits.py --split test --tag _nometa     
"""
import argparse

import pandas as pd

TSV = {"val": "multimodal_validate.tsv", "test": "multimodal_test_public.tsv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--preds-dir", default="predictions")
    ap.add_argument("--tsv", default=None)
    ap.add_argument("--min-n", type=int, default=10)
    a = ap.parse_args()

    preds = pd.read_csv(f"{a.preds_dir}/{a.split}_preds{a.tag}.csv")
    meta = pd.read_csv(a.tsv or TSV[a.split], sep="\t", usecols=["id", "subreddit"])
    df = preds.merge(meta, on="id", how="left")
    experts = [c[:-5] for c in df.columns if c.endswith("_pred")]
    for e in experts:
        df[e] = (df[f"{e}_pred"] == df["true_label"]).astype(int)

    g = df.groupby("subreddit")
    out = g[experts].mean().round(3)
    out.insert(0, "n", g.size())
    out.insert(1, "label_rate", g["true_label"].mean().round(2))     # 0 = every post fake, 1 = every post real
    out = out[out.n >= a.min_n].sort_values("label_rate")
    pd.set_option("display.width", 200)
    print(f"\nPer-subreddit accuracy ({a.split}, tag '{a.tag}'); label_rate 0.0 = all fake, 1.0 = all real\n")
    print(out.to_string())

    print("\nOverall accuracy:", {e: round(df[e].mean(), 3) for e in experts})
    print("Unweighted mean over subreddits shown:", {e: round(out[e].mean(), 3) for e in experts})
    print("Worst subreddit per expert:", {e: f"{out[e].idxmin()} ({out[e].min():.2f})" for e in experts})


if __name__ == "__main__":
    main()