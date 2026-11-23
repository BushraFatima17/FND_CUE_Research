"""Evaluate every model in the same way on train, validation and test. Nothing is saved: all results print to the terminal.

Models compared (all scored on exactly the same posts in each split):
  Text expert           random forest on the headline features
  Visual expert         random forest on the image + CLIP features
  All-features forest   one forest on every feature together (combined baseline 1)
  Average of experts    mean of the two experts' probabilities (combined baseline 2)
  LLM runs              every file found in llm/*.jsonl (the LLM was only run on the test posts)

For each model and split it prints: accuracy, macro-F1, precision and recall of the FAKE class, and a confusion matrix.

Fairness notes the script prints for you:
  - train posts were used to fit the forests, so train numbers are optimistic (they show overfitting, nothing else)
  - train and validation are about 60% fake while test is 50% fake, so precision and recall are not comparable across splits;
    compare models inside one split
  - an LLM answer of "uncertain" (or an unreadable answer) counts as wrong, and is shown in its own confusion-matrix column

  python evaluate_models.py                     (uses the models trained with --tag _nometa)
  python evaluate_models.py --tag _nometa --llm llm/some_run.jsonl
"""
import argparse
import glob
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from train_forests import LABEL, SPLITS, load

NO_ANSWER = "no answer"
CLASSES = ["fake", "real"]


def expert_predictions(a, names):
    """Predictions of the forests for every split, on the posts that have a readable image."""
    models_dir = Path(a.models_dir)
    lists = json.loads((models_dir / f"feature_lists{a.tag}.json").read_text())
    medians = pd.read_json(models_dir / f"train_medians{a.tag}.json", typ="series")
    data, _, have_img, have_clip = load(a.features_dir, a.splits_dir)

    out = {}
    for s in SPLITS:
        keep = pd.Series(True, index=data[s].index)
        if have_img:
            keep &= data[s]["image_ok"] == 1
        if have_clip:
            keep &= data[s]["clip_ok"] == 1
        df = data[s][keep].reset_index(drop=True)
        res = {"id": df["id"].astype(str).values, "true": df[LABEL].map(names).values.astype(str)}
        p1 = {}
        for name in ("text", "visual", "all"):
            path = models_dir / f"rf_{name}{a.tag}.joblib"
            if not path.exists() or not lists.get(name):
                continue
            rf = joblib.load(path)
            proba = rf.predict_proba(df[lists[name]].fillna(medians).values)
            res[name] = pd.Series(rf.classes_[proba.argmax(1)]).map(names).values.astype(str)
            p1[name] = proba[:, list(rf.classes_).index(1)]
        if "text" in p1 and "visual" in p1:
            avg = (p1["text"] + p1["visual"]) / 2
            res["avg"] = pd.Series((avg >= 0.5).astype(int)).map(names).values.astype(str)
        out[s] = res
    return out


def load_llm_runs(paths):
    """One entry per LLM result file: {short name: {post id: 'fake' | 'real' | 'no answer'}}."""
    runs = []
    for p in paths:
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if not rows:
            continue
        st = rows[0].get("settings", {})
        verdicts = {str(r["id"]): (r["verdict"] if r.get("verdict") in CLASSES else NO_ANSWER) for r in rows}
        runs.append({"file": p, "model": st.get("model", "?"), "prompt": st.get("prompt", "basic"),
                     "conf": st.get("confidence", "show"), "verdicts": verdicts})
    multi_model = len({r["model"] for r in runs}) > 1
    named, seen = {}, set()
    for r in runs:
        name = f"LLM {r['prompt']}/{r['conf']} conf"
        if multi_model:
            name = f"{r['model']} {name}"
        if name in seen:                                   # same settings twice: tell them apart by file name
            name += f" [{Path(r['file']).stem[-12:]}]"
        seen.add(name)
        named[name] = r["verdicts"]
    return named, sorted({r["model"] for r in runs})


def metrics(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    acc = float(np.mean(true == pred))
    macro = f1_score(true, pred, labels=CLASSES, average="macro", zero_division=0)
    p, r, _, _ = precision_recall_fscore_support(true, pred, labels=["fake"], zero_division=0)
    cm = confusion_matrix(true, pred, labels=CLASSES + [NO_ANSWER])[:2]
    return acc, macro, float(p[0]), float(r[0]), cm


def cm_block(title, cm, width):
    show_na = cm[:, 2].sum() > 0
    ncol = 3 if show_na else 2
    heads = ["fake", "real", "no ans"][:ncol]
    lines = [title[:width],
             " " * 10 + "".join(f"{h:>8}" for h in heads)]
    for i, t in enumerate(CLASSES):
        lines.append(f"{'true ' + t:<10}" + "".join(f"{int(cm[i, j]):>8}" for j in range(ncol)))
    return [ln.ljust(width) for ln in lines]


def show_split(split, results, note, llm_note):
    true = next(iter(results.values()))[0]
    n = len(true)
    share_fake = float(np.mean(np.asarray(true) == "fake"))
    print("\n" + "=" * 92)
    print(f"{split.upper()}  |  {n} posts  |  {share_fake:.1%} fake, {1 - share_fake:.1%} real  |  "
          f"always answering the bigger class = {max(share_fake, 1 - share_fake):.3f} accuracy")
    print("=" * 92)
    for line in note:
        print(f"note: {line}")
    print(f"\n{'model':<28}{'accuracy':>10}{'macro-F1':>10}{'fake precision':>16}{'fake recall':>13}")
    print("-" * 77)
    cms = []
    for name, (t, pred) in results.items():
        acc, macro, prec, rec, cm = metrics(t, pred)
        print(f"{name:<28}{acc:>10.3f}{macro:>10.3f}{prec:>16.3f}{rec:>13.3f}")
        cms.append((name, cm))
    if llm_note:
        print(f"{llm_note}")
    print("\nconfusion matrices (rows = true class, columns = predicted class)")
    width, per_row = 34, 3
    for i in range(0, len(cms), per_row):
        blocks = [cm_block(n_, cm, width) for n_, cm in cms[i:i + per_row]]
        for lines in zip(*blocks):
            print("  ".join(lines).rstrip())
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--tag", default="_nometa", help="suffix used when training (default _nometa, the models in use)")
    ap.add_argument("--fake-label", type=int, default=0, choices=[0, 1],
                    help="which 2_way_label value means FAKE (0, confirmed with check_labels.py)")
    ap.add_argument("--llm", nargs="*", default=None, help="LLM result files (default: every llm/*.jsonl)")
    a = ap.parse_args()

    names = {a.fake_label: "fake", 1 - a.fake_label: "real"}
    print(f"models tag: '{a.tag}' | label {a.fake_label} = fake, label {1 - a.fake_label} = real")

    exp = expert_predictions(a, names)
    paths = a.llm if a.llm is not None else sorted(glob.glob("llm/*.jsonl"))
    llm, llm_models = load_llm_runs(paths)
    if llm:
        print(f"LLM result files used ({', '.join(llm_models)}): {len(llm)}")
        for p in paths:
            print(f"  {p}")
    else:
        print("no LLM result files found, so only the forests are evaluated")

    labels = {"text": "Text expert", "visual": "Visual expert", "all": "All-features forest", "avg": "Average of experts"}
    for split in SPLITS:
        e = exp[split]
        mask = np.ones(len(e["id"]), dtype=bool)
        note, llm_note = [], ""
        if split == "train":
            note.append("the forests were fitted on these posts, so these numbers are optimistic (use them to see overfitting).")
        if split != "test":
            if llm:
                llm_note = "LLM: not run on this split (it was only run on the test posts)."
        else:
            if llm:
                common = set(e["id"])
                for v in llm.values():
                    common &= set(v)
                mask = np.array([i in common for i in e["id"]])
                if mask.sum() < len(e["id"]):
                    note.append(f"only {int(mask.sum())} of {len(e['id'])} test posts were answered by every LLM run; "
                                "all models are scored on those posts only.")
        if split != "test":
            note.append("this split is not balanced, so compare models within the split, not across splits.")
        ids = e["id"][mask]
        results = {labels[k]: (e["true"][mask], e[k][mask]) for k in labels if k in e}
        if split == "test":
            for name, v in llm.items():
                results[name] = (e["true"][mask], np.array([v[i] for i in ids]))
        show_split(split, results, note, llm_note)

    print("An LLM answer of 'uncertain' or an unreadable answer is counted as wrong and appears in the 'no ans' column.")


if __name__ == "__main__":
    main()