"""

For every post and every expert (text, visual) it records:
  - the prediction and confidence
  - the top-k TreeSHAP features: what pushed the forest toward its answer (and what pushed against)
  - the decision path of one representative tree: among the trees that vote with the forest,
    the one most confident in the forest's answer
  - a plain-language summary built only from those facts

"--fake-label 0  --> checked by checked by check_labels.py
"--tag _nometa (as used in the traing script)
"--split default="test"

command: python evidence_extract.py --fake-label 0 --tag _nometa
Output: evidence/<split>_evidence<tag>.jsonl   (one JSON object per post)
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from train_forests import LABEL, load

BIN_WORDS = {2: ["low", "high"], 3: ["low", "medium", "high"], 4: ["very low", "low", "high", "very high"],
             5: ["very low", "low", "medium", "high", "very high"]}


def fmt(v):
    return f"{v:.3g}"


def make_levels(train_df, cols):
    """Per-feature quintile edges from the training data, so a value can be described in words."""
    edges = {}
    for c in cols:
        e = np.unique(np.quantile(train_df[c].values, [0.2, 0.4, 0.6, 0.8]))
        edges[c] = e
    return edges


def level_word(edges, feat, v):
    e = edges[feat]
    n_bins = len(e) + 1
    if n_bins == 1:
        return "constant"
    return BIN_WORDS[min(n_bins, 5)][int(np.searchsorted(e, v, side="left")) if n_bins <= 5 else 0]


def shap_for_class1(explainer, X, class_index):
    sv = explainer.shap_values(X)
    if isinstance(sv, list):                 # older shap: one array per class
        return np.asarray(sv[class_index])
    sv = np.asarray(sv)                      # newer shap: (rows, features, classes)
    return sv[:, :, class_index] if sv.ndim == 3 else sv


def representative_tree_path(rf, X, forest_pred_idx):
    """For each row pick the tree (among those voting with the forest) most confident in the forest's answer."""
    probs = np.stack([t.predict_proba(X) for t in rf.estimators_])      # (trees, rows, classes)
    votes = probs.argmax(-1)                                            # (trees, rows)
    conf = probs[:, np.arange(X.shape[0]), forest_pred_idx]             # (trees, rows)
    conf = np.where(votes == forest_pred_idx[None, :], conf, -1.0)
    return conf.argmax(0), (votes == forest_pred_idx[None, :]).mean(0)


def tree_path(tree, x, cols, edges):
    t = tree.tree_
    node_ids = tree.decision_path(x.reshape(1, -1)).indices
    steps = []
    for nid in node_ids:
        f = t.feature[nid]
        if f < 0:
            continue
        feat, thr, v = cols[f], float(t.threshold[nid]), float(x[f])
        steps.append({"feature": feat, "op": "<=" if v <= thr else ">", "threshold": thr, "value": v,
                      "level": level_word(edges, feat, v)})
    return steps


def expert_evidence(name, rf, cols, X, edges, desc, label_name, a):
    proba = rf.predict_proba(X)
    pred_idx = proba.argmax(1)
    class1 = list(rf.classes_).index(a.positive_class)
    sv1 = shap_for_class1(shap.TreeExplainer(rf), X, class1)
    tree_idx, vote_share = representative_tree_path(rf, X, pred_idx)

    out = []
    for i in range(X.shape[0]):
        pred = int(rf.classes_[pred_idx[i]])
        sign = 1.0 if pred == a.positive_class else -1.0
        toward = sv1[i] * sign                          # positive = pushes toward the predicted label
        total = np.abs(toward).sum() + 1e-12
        order = np.argsort(-np.abs(toward))[:a.top_k]
        top = [{"feature": cols[j], "description": desc.get(cols[j], cols[j]), "value": float(X[i, j]),
                "level": level_word(edges, cols[j], X[i, j]),
                "effect": "supports" if toward[j] > 0 else "contradicts",
                "share_of_evidence": float(abs(toward[j]) / total)} for j in order]
        path = tree_path(rf.estimators_[tree_idx[i]], X[i], cols, edges)
        path_feats = {s["feature"] for s in path}
        overlap = float(np.mean([t["feature"] in path_feats for t in top])) if top else 0.0
        out.append({"prediction": pred, "prediction_name": label_name[pred],
                    "confidence": float(proba[i, pred_idx[i]]), "p_positive": float(proba[i, class1]),
                    "tree_vote_share": float(vote_share[i]), "top_features": top, "path": path, "path_conditions": merge_conditions(path),
                    "shap_path_overlap": overlap})
    return out


def merge_conditions(path):
    """One readable condition per feature: a tree often tests the same feature several times."""
    order, lo, hi, val, lev = [], {}, {}, {}, {}
    for st in path:
        f = st["feature"]
        if f not in val:
            order.append(f)
            val[f], lev[f] = st["value"], st["level"]
        if st["op"] == ">":
            lo[f] = max(lo.get(f, -np.inf), st["threshold"])
        else:
            hi[f] = min(hi.get(f, np.inf), st["threshold"])
    out = []
    for f in order:
        l, h = lo.get(f), hi.get(f)
        cond = f"{f} between {fmt(l)} and {fmt(h)}" if l is not None and h is not None else \
               f"{f} above {fmt(l)}" if l is not None else f"{f} at most {fmt(h)}"
        out.append({"feature": f, "condition": cond, "value": val[f], "level": lev[f]})
    return out


def describe(name, e, desc):
    lines = [f"{name} expert: predicts {e['prediction_name'].upper()} (confidence {e['confidence']:.2f}).",
             "Strongest evidence, most important first:"]
    for t in e["top_features"]:
        verb = "supports" if t["effect"] == "supports" else "argues against"
        lines.append(f"- {t['description']} [{t['feature']}]: {t['level']} (value {fmt(t['value'])}); this {verb} "
                     f"{e['prediction_name'].upper()} and accounts for {t['share_of_evidence']:.0%} of the evidence.")
    steps = " -> ".join(f"{c['condition']} (value {fmt(c['value'])}, {c['level']})" for c in merge_conditions(e["path"]))
    lines.append(f"Decision path of one representative tree: {steps}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out-dir", default="evidence")
    ap.add_argument("--tag", default="", help="same suffix used when training, e.g. _nometa")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--positive-class", type=int, default=1, help="label value of the second class")
    ap.add_argument("--fake-label", type=int, required=True, choices=[0, 1],
                    help="which 2_way_label value means FAKE (check_labels.py to confirm [0--> fake, 1-->real])")
    ap.add_argument("--limit", type=int, default=0, help="only the first N posts (quick test)")
    a = ap.parse_args()

    label_name = {a.fake_label: "fake", 1 - a.fake_label: "real"}
    models, fdir = Path(a.models_dir), Path(a.features_dir)
    lists = json.loads((models / f"feature_lists{a.tag}.json").read_text())
    medians = pd.read_json(models / f"train_medians{a.tag}.json", typ="series")
    desc = {}
    for f in ["text", "image", "clip"]:
        p = fdir / f"{f}_feature_descriptions.json"
        if p.exists():
            desc.update(json.loads(p.read_text()))

    data, _, have_img, have_clip = load(a.features_dir, a.splits_dir)
    for s in data:
        keep = pd.Series(True, index=data[s].index)
        if have_img:
            keep &= data[s]["image_ok"] == 1
        if have_clip:
            keep &= data[s]["clip_ok"] == 1
        data[s] = data[s][keep].reset_index(drop=True)
    df = data[a.split]
    if a.limit:
        df = df.iloc[:a.limit].reset_index(drop=True)
    titles = pd.read_csv(f"{a.splits_dir}/{a.split}.csv").set_index("id")["title"].to_dict()

    ev = {}
    for name in ["text", "visual"]:
        cols = lists[name]
        if not cols:
            continue
        rf = joblib.load(models / f"rf_{name}{a.tag}.joblib")
        train_X = data["train"][cols].fillna(medians).values
        edges = make_levels(pd.DataFrame(train_X, columns=cols), cols)
        X = df[cols].fillna(medians).values
        print(f"{name}: extracting evidence for {len(df)} posts ...", flush=True)
        ev[name] = expert_evidence(name, rf, cols, X, edges, desc, label_name, a)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{a.split}_evidence{a.tag}.jsonl"
    n_disagree = 0
    with open(path, "w") as f:
        for i, row in df.iterrows():
            rec = {"id": row["id"], "true_label": int(row[LABEL]), "true_label_name": label_name[int(row[LABEL])],
                   "title_for_human_review_only": titles.get(row["id"], "")}
            for name in ev:
                rec[name] = ev[name][i]
                rec[f"{name}_summary"] = describe(name.capitalize(), ev[name][i], desc)
            if len(ev) == 2:
                rec["experts_agree"] = ev["text"][i]["prediction"] == ev["visual"][i]["prediction"]
                n_disagree += not rec["experts_agree"]
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(df)} posts -> {path}" + (f" | experts disagree on {n_disagree}" if len(ev) == 2 else ""))
    for name in ev:
        ov = np.mean([e["shap_path_overlap"] for e in ev[name]])
        print(f"{name}: on average {ov:.0%} of the top SHAP features also appear on the representative tree's path")


if __name__ == "__main__":
    main()