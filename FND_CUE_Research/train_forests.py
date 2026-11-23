"""
  text expert    : text_*.csv
  visual expert  : image_*.csv (+ clip_*.csv if present)
  baselines      : one forest on all features together, and the average of the two experts

Training
  "--no-image-meta"    -->   exclude image size and file-size features (these leak information about the images leading to poor model learning)"
  "--tag"  -->   suffix for output files, e.g. _nometa

Outputs
  models/rf_text.joblib, rf_visual.joblib, rf_all.joblib, feature_lists.json
  predictions/{val,test}_preds.csv   per-post predictions and confidences
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

LABEL = "2_way_label"
# Image size and file-size features. In Fakeddit these can act as a proxy for which
# subreddit / image host a post came from, and the label comes from the subreddit.
IMAGE_META = ["width", "height", "aspect_ratio", "megapixels", "file_size_kb", "bytes_per_pixel"]
SPLITS = ["train", "val", "test"]


def load(feat_dir, splits_dir):
    feat_dir, splits_dir = Path(feat_dir), Path(splits_dir)
    have_img = all((feat_dir / f"image_{s}.csv").exists() for s in SPLITS)
    have_clip = all((feat_dir / f"clip_{s}.csv").exists() for s in SPLITS)
    data, groups = {}, {"text": [], "visual": []}
    for s in SPLITS:
        df = pd.read_csv(splits_dir / f"{s}.csv", usecols=["id", LABEL])
        for name, group in [("text", "text"), ("image", "visual"), ("clip", "visual")]:
            if name == "image" and not have_img:
                continue
            if name == "clip" and not have_clip:
                continue
            f = pd.read_csv(feat_dir / f"{name}_{s}.csv")
            df = df.merge(f, on="id", how="left", validate="one_to_one")
            cols = [c for c in f.columns if c not in ("id", "image_ok", "clip_ok")]
            if s == "train":
                groups[group] += cols
        data[s] = df
    return data, groups, have_img, have_clip


def fit_eval(name, cols, data, medians, a, preds):
    X = {s: data[s][cols].fillna(medians).values for s in SPLITS}
    y = {s: data[s][LABEL].values for s in SPLITS}
    rf = RandomForestClassifier(n_estimators=a.n_estimators, max_depth=a.max_depth,
                                min_samples_leaf=a.min_leaf, class_weight="balanced",
                                random_state=a.seed, n_jobs=-1)
    rf.fit(X["train"], y["train"])
    print(f"\n=== {name} forest ({len(cols)} features) ===")
    for s in ["val", "test"]:
        p = rf.predict_proba(X[s])
        pred = rf.classes_[p.argmax(1)]
        preds[s][f"{name}_pred"] = pred
        preds[s][f"{name}_p1"] = p[:, list(rf.classes_).index(1)]
        print(f"{s:>4}: accuracy {accuracy_score(y[s], pred):.4f} | macro-F1 {f1_score(y[s], pred, average='macro'):.4f}")
    imp = pd.Series(rf.feature_importances_, index=cols).nlargest(8)
    print("top features:", ", ".join(f"{k} ({v:.3f})" for k, v in imp.items()))
    return rf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--preds-dir", default="predictions")
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=8, help="shallow trees give short, readable paths")
    ap.add_argument("--min-leaf", type=int, default=5)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--drop", default="", help="comma-separated feature names to exclude")
    ap.add_argument("--no-image-meta", action="store_true",
                    help="exclude image size and file-size features (possible dataset shortcuts)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _nometa")
    a = ap.parse_args()
    Path(a.models_dir).mkdir(exist_ok=True)
    Path(a.preds_dir).mkdir(exist_ok=True)

    data, groups, have_img, have_clip = load(a.features_dir, a.splits_dir)
    print("feature sets found: text" + (", image" if have_img else "") + (", clip" if have_clip else ""))

    drop = {c for c in a.drop.split(",") if c}
    if a.no_image_meta:
        drop |= set(IMAGE_META)
    if drop:
        present = sorted(drop & set(groups["text"] + groups["visual"]))
        for g in groups:
            groups[g] = [c for c in groups[g] if c not in drop]
        print("excluded features:", present)

    for s in SPLITS:
        n0 = len(data[s])
        keep = pd.Series(True, index=data[s].index)
        if have_img:
            keep &= data[s]["image_ok"] == 1
        if have_clip:
            keep &= data[s]["clip_ok"] == 1
        data[s] = data[s][keep].reset_index(drop=True)
        print(f"{s}: {len(data[s])} of {n0} posts kept ({n0 - len(data[s])} dropped for unreadable images)")

    all_cols = groups["text"] + groups["visual"]
    medians = data["train"][all_cols].median()
    preds = {s: data[s][["id", LABEL]].rename(columns={LABEL: "true_label"}) for s in ["val", "test"]}

    models = {"text": fit_eval("text", groups["text"], data, medians, a, preds)}
    if groups["visual"]:
        models["visual"] = fit_eval("visual", groups["visual"], data, medians, a, preds)
        models["all"] = fit_eval("all", all_cols, data, medians, a, preds)
        for s in ["val", "test"]:
            avg = (preds[s]["text_p1"] + preds[s]["visual_p1"]) / 2
            preds[s]["avg_pred"] = (avg >= 0.5).astype(int)
            agree = (preds[s]["text_pred"] == preds[s]["visual_pred"]).mean()
            print(f"\n{s}: text-vs-visual experts agree on {agree:.1%} of posts | "
                  f"average-of-experts accuracy {accuracy_score(preds[s]['true_label'], preds[s]['avg_pred']):.4f}")
        print("\nTest report (average of the two experts):")
        print(classification_report(preds["test"]["true_label"], preds["test"]["avg_pred"], digits=3))
    else:
        print("\nNo image features yet: trained the text expert only. Re-run once image_*.csv exist.")

    for name, m in models.items():
        joblib.dump(m, Path(a.models_dir) / f"rf_{name}{a.tag}.joblib")
    Path(a.models_dir, f"feature_lists{a.tag}.json").write_text(json.dumps(
        {"text": groups["text"], "visual": groups["visual"], "all": all_cols}, indent=1))
    pd.Series(medians).to_json(Path(a.models_dir) / f"train_medians{a.tag}.json")
    for s in ["val", "test"]:
        preds[s].to_csv(Path(a.preds_dir) / f"{s}_preds{a.tag}.csv", index=False)
    print(f"\nsaved models -> {a.models_dir}/, predictions -> {a.preds_dir}/")


if __name__ == "__main__":
    main()