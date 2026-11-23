import argparse
from pathlib import Path

import pandas as pd

KEEP = ["id", "title", "clean_title", "image_url", "2_way_label", "3_way_label", "6_way_label"]


def save(df, path):
    cols = [c for c in KEEP if c in df.columns]                       # only keep columns that exist in the KEEP list
    df[cols].to_csv(path, index=False)
    print(f"saved {len(df):>6} rows -> {path}")
    print("   2_way_label:", df["2_way_label"].value_counts(normalize=True).round(3).to_dict())                     #value_counts() is used to get the count of each unique value in the 2_way_label column


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--train-n", type=int, default=10000)
    ap.add_argument("--val-n", type=int, default=2000)
    ap.add_argument("--test-n", type=int, default=600, help="balanced; trim to 500 once missing images are dropped")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    d, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(d / "multimodal_train.tsv", sep="\t")
    val = pd.read_csv(d / "multimodal_validate.tsv", sep="\t")
    test = pd.read_csv(d / "multimodal_test_public.tsv", sep="\t")

    train_s = train.sample(a.train_n, random_state=a.seed)
    val_s = val.sample(a.val_n, random_state=a.seed)
    half = a.test_n // 2
    test_s = (
        pd.concat([g.sample(half, random_state=a.seed) for _, g in test.groupby("2_way_label")])
        .sample(frac=1, random_state=a.seed)
        .reset_index(drop=True)
    )

    save(train_s, out / "train.csv")
    save(val_s, out / "val.csv")
    save(test_s, out / "test.csv")


if __name__ == "__main__":
    main()