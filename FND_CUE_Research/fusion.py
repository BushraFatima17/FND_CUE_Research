"""
Fusion: ONE decision that uses both modalities


How
  1. The two experts' fake-probabilities on the TRAIN posts.
  2. A small stacker is fitted on four inputs:
         text_p_fake          the text expert's probability that the post is fake
         visual_p_fake        the visual expert's probability that the post is fake
         clip_sim             how well the image matches the headline
         clip_sim_vs_others   how much better it matches its own headline than random headlines
     Two stackers   -->   decision tree & logistic regression


  python fusion.py                      (default=test)
  python fusion.py --stacker logistic

Needs only train_forests.py in the same folder, plus models/ and features/ from train_forests.py (--no-image-meta --tag _nometa) and evidence/test_evidence_nometa.jsonl
from evidence_extract.py.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from train_forests import LABEL, SPLITS, load

FUSION_FEATURES = ["text_p_fake", "visual_p_fake", "clip_sim", "clip_sim_vs_others"]
FUSION_DESCRIPTIONS = {
    "text_p_fake": "Text expert's probability that the post is fake",
    "visual_p_fake": "Visual expert's probability that the post is fake",
    "clip_sim": "How well the image matches the headline",
    "clip_sim_vs_others": "How much better the image fits its own headline than random other headlines",
}
BIN_WORDS = {2: ["low", "high"], 3: ["low", "medium", "high"], 4: ["very low", "low", "high", "very high"],
             5: ["very low", "low", "medium", "high", "very high"]}


# ---------------------------------------------------------------- shared helpers (also used by check_explanations.py)
def load_posts(features_dir, splits_dir, models_dir, tag):
    """Posts with readable images for every split, the feature lists and the training medians."""
    lists = json.loads(Path(models_dir, f"feature_lists{tag}.json").read_text())
    medians = pd.read_json(Path(models_dir, f"train_medians{tag}.json"), typ="series")
    data, _, have_img, have_clip = load(features_dir, splits_dir)
    for s in SPLITS:
        keep = pd.Series(True, index=data[s].index)
        if have_img:
            keep &= data[s]["image_ok"] == 1
        if have_clip:
            keep &= data[s]["clip_ok"] == 1
        data[s] = data[s][keep].reset_index(drop=True)
    return data, lists, medians


def p_class(model, X, label):
    """Probability of one class label from any fitted sklearn classifier."""
    return model.predict_proba(X)[:, list(model.classes_).index(label)]


def to_names(p_fake):
    return np.where(np.asarray(p_fake) > 0.5, "fake", "real")


CLASSES = ["fake", "real"]


def metrics(true, pred):
    """accuracy, macro-F1, precision and recall of the FAKE class (same definitions as evaluate_models.py)."""
    true, pred = np.asarray(true), np.asarray(pred)
    acc = float(np.mean(true == pred))
    macro = f1_score(true, pred, labels=CLASSES, average="macro", zero_division=0)
    p, r, _, _ = precision_recall_fscore_support(true, pred, labels=["fake"], zero_division=0)
    return acc, macro, float(p[0]), float(r[0]), None


def fmt(v):
    return f"{v:.3g}"


# ---------------------------------------------------------------- building blocks
def make_forest(a):
    return RandomForestClassifier(n_estimators=a.n_estimators, max_depth=a.max_depth, min_samples_leaf=a.min_leaf,
                                  class_weight="balanced", random_state=a.seed, n_jobs=-1)


def make_stacker(kind, a):
    if kind == "tree":
        return DecisionTreeClassifier(max_depth=a.stack_depth, min_samples_leaf=a.stack_leaf,
                                      class_weight="balanced", random_state=a.seed)
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def oof_p_fake(a, X, y, fake_label):
    """Out-of-fold fake-probability of a forest on the train posts."""
    out = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    for tr, te in skf.split(X, y):
        rf = make_forest(a)
        rf.fit(X[tr], y[tr])
        out[te] = p_class(rf, X[te], fake_label)
    return out


def level_edges(F):
    return {c: np.unique(np.quantile(F[c].values, [0.2, 0.4, 0.6, 0.8])) for c in FUSION_FEATURES}


def level_word(edges, v):
    n = len(edges) + 1
    if n == 1:
        return "constant"
    return BIN_WORDS[min(n, 5)][int(np.searchsorted(edges, v, side="left"))]


def decisive_nodes(tree):
    """True for nodes whose test can change the answer. A split whose two sides end in the same class is left out of the
    rule, so the explanation never names a condition that did not matter."""
    t = tree.tree_
    classes = [None] * t.node_count

    def walk(i):
        if t.children_left[i] == -1:
            classes[i] = {int(np.argmax(t.value[i][0]))}
        else:
            classes[i] = walk(t.children_left[i]) | walk(t.children_right[i])
        return classes[i]

    walk(0)
    return [len(c) > 1 for c in classes]


def tree_steps(tree, x):
    t = tree.tree_
    decisive = decisive_nodes(tree)
    steps = []
    for nid in tree.decision_path(x.reshape(1, -1)).indices:
        f = t.feature[nid]
        if f < 0 or not decisive[nid]:
            continue
        thr, v = float(t.threshold[nid]), float(x[f])
        steps.append({"feature": FUSION_FEATURES[f], "op": "<=" if v <= thr else ">", "threshold": thr, "value": v})
    return steps


def merge_steps(steps, edges):
    """One readable condition per feature (a tree can test the same input twice)."""
    order, lo, hi, val = [], {}, {}, {}
    for s in steps:
        f = s["feature"]
        if f not in val:
            order.append(f)
            val[f] = s["value"]
        if s["op"] == ">":
            lo[f] = max(lo.get(f, -np.inf), s["threshold"])
        else:
            hi[f] = min(hi.get(f, np.inf), s["threshold"])
    out = []
    for f in order:
        l, h = lo.get(f), hi.get(f)
        cond = f"{f} between {fmt(l)} and {fmt(h)}" if l is not None and h is not None else \
               f"{f} above {fmt(l)}" if l is not None else f"{f} at most {fmt(h)}"
        out.append({"feature": f, "condition": cond, "value": val[f], "level": level_word(edges[f], val[f])})
    return out


def logistic_contributions(model, x, fake_label, verdict):
    scaler, lr = model.steps[0][1], model.steps[1][1]
    z = scaler.transform(x.reshape(1, -1))[0]
    toward_fake = lr.coef_[0] * z if lr.classes_[1] == fake_label else -lr.coef_[0] * z
    total = np.abs(toward_fake).sum() + 1e-12
    out = []
    for j in np.argsort(-np.abs(toward_fake)):
        pushes_fake = toward_fake[j] > 0
        supports = pushes_fake == (verdict == "fake")
        out.append({"feature": FUSION_FEATURES[j], "effect": "supports" if supports else "contradicts",
                    "share_of_evidence": float(abs(toward_fake[j]) / total)})
    return out


def fusion_block(kind, model, x, p_fake, fake_label, edges, text_pred, visual_pred):
    verdict = "fake" if p_fake > 0.5 else "real"
    inputs = [{"feature": f, "description": FUSION_DESCRIPTIONS[f], "value": float(x[k]),
               "level": level_word(edges[f], x[k])} for k, f in enumerate(FUSION_FEATURES)]
    block = {"kind": kind, "prediction_name": verdict, "p_fake": float(p_fake),
             "confidence": float(max(p_fake, 1 - p_fake)), "inputs": inputs,
             "agrees_with": {"text": text_pred == verdict, "visual": visual_pred == verdict}}
    if kind == "tree":
        steps = tree_steps(model, x)
        block["rule"] = merge_steps(steps, edges)
    else:
        block["contributions"] = logistic_contributions(model, x, fake_label, verdict)
    return block


def describe_fusion(b):
    v = b["prediction_name"].upper()
    lines = [f"Combined decision from both modalities: {v} (probability {b['confidence']:.2f}).",
             "Inputs to the combined decision:"]
    for i in b["inputs"]:
        lines.append(f"- {i['description']} [{i['feature']}]: {i['level']} (value {fmt(i['value'])}).")
    if b["kind"] == "tree":
        if b["rule"]:
            steps = " -> ".join(f"{c['condition']} (value {fmt(c['value'])}, {c['level']})" for c in b["rule"])
            lines.append(f"Rule followed: {steps} -> {v}.")
        else:
            lines.append(f"Rule followed: the combined model gives {v} for this kind of post whatever the inputs are.")
    else:
        lines.append("What pushed the decision, most important first:")
        for c in b["contributions"]:
            verb = "supports" if c["effect"] == "supports" else "argues against"
            lines.append(f"- [{c['feature']}] {verb} {v} and accounts for {c['share_of_evidence']:.0%} of the push.")
    ag = b["agrees_with"]
    lines.append(f"The text expert {'agrees' if ag['text'] else 'disagrees'} with this decision; "
                 f"the visual expert {'agrees' if ag['visual'] else 'disagrees'}.")
    return "\n".join(lines)


def print_table(title, true_names, preds):
    share = float(np.mean(true_names == "fake"))
    print(f"\n{title}  |  {len(true_names)} posts, {share:.1%} fake")
    print(f"{'model':<30}{'accuracy':>10}{'macro-F1':>10}{'fake precision':>16}{'fake recall':>13}")
    print("-" * 79)
    for name, p in preds.items():
        acc, macro, prec, rec, _ = metrics(true_names, p)
        print(f"{name:<30}{acc:>10.3f}{macro:>10.3f}{prec:>16.3f}{rec:>13.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--evidence-dir", default="evidence")
    ap.add_argument("--preds-dir", default="predictions")
    ap.add_argument("--tag", default="_nometa", help="suffix used when training (default _nometa)")
    ap.add_argument("--fake-label", type=int, default=0, choices=[0, 1], help="2_way_label value meaning FAKE (0)")
    ap.add_argument("--stacker", choices=["tree", "logistic"], default="tree", help="which stacker the LLM will explain")
    ap.add_argument("--split", choices=["val", "test"], default="test", help="split to write the evidence file for")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--min-leaf", type=int, default=5)
    ap.add_argument("--stack-depth", type=int, default=3, help="depth of the tree stacker (short rule)")
    ap.add_argument("--stack-leaf", type=int, default=30, help="minimum posts per leaf of the tree stacker")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    fl = a.fake_label
    names = {fl: "fake", 1 - fl: "real"}
    inv = {v: k for k, v in names.items()}
    models_dir = Path(a.models_dir)

    data, lists, medians = load_posts(a.features_dir, a.splits_dir, a.models_dir, a.tag)
    vis_cols, txt_cols = lists["visual"], lists["text"]
    for c in ("clip_sim", "clip_sim_vs_others"):
        if c not in vis_cols:
            raise SystemExit(f"{c} is not among the visual expert's features; run clip_features.py and train_forests.py first")
    ci, cj = vis_cols.index("clip_sim"), vis_cols.index("clip_sim_vs_others")

    y = {s: data[s][LABEL].values for s in SPLITS}
    Xt = {s: data[s][txt_cols].fillna(medians).values for s in SPLITS}
    Xv = {s: data[s][vis_cols].fillna(medians).values for s in SPLITS}
    true_names = {s: np.array([names[v] for v in y[s]]) for s in SPLITS}
    print(f"posts: " + ", ".join(f"{s} {len(y[s])}" for s in SPLITS) + f" | tag '{a.tag}' | label {fl} = fake")

    rf_t = joblib.load(models_dir / f"rf_text{a.tag}.joblib")
    rf_v = joblib.load(models_dir / f"rf_visual{a.tag}.joblib")
    rf_all_path = models_dir / f"rf_all{a.tag}.joblib"
    rf_a = joblib.load(rf_all_path) if rf_all_path.exists() else None
    Xa = {s: data[s][lists["all"]].fillna(medians).values for s in ("val", "test")} if rf_a is not None else {}

    print(f"making {a.folds}-fold out-of-fold expert predictions on the train posts ...", flush=True)
    p_t = {"train": oof_p_fake(a, Xt["train"], y["train"], fl)}
    p_v = {"train": oof_p_fake(a, Xv["train"], y["train"], fl)}
    for s in ("val", "test"):
        p_t[s] = p_class(rf_t, Xt[s], fl)
        p_v[s] = p_class(rf_v, Xv[s], fl)
    F = {s: pd.DataFrame({"text_p_fake": p_t[s], "visual_p_fake": p_v[s],
                          "clip_sim": Xv[s][:, ci], "clip_sim_vs_others": Xv[s][:, cj]}) for s in SPLITS}

    stackers = {k: make_stacker(k, a).fit(F["train"].values, y["train"]) for k in ("tree", "logistic")}
    print("\nTree stacker (the rule the LLM will explain when --stacker tree):")
    print(export_text(stackers["tree"], feature_names=FUSION_FEATURES))
    lr = stackers["logistic"].steps[1][1]
    sign = 1 if lr.classes_[1] == fl else -1
    print("Logistic stacker weights on standardised inputs (positive = pushes toward FAKE):")
    for f, w in zip(FUSION_FEATURES, lr.coef_[0]):
        print(f"  {f:<20}{sign * w:>8.3f}")

    # ---- results
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    train_preds = {"Text expert (out-of-fold)": to_names(p_t["train"]),
                   "Visual expert (out-of-fold)": to_names(p_v["train"]),
                   "Average of experts": to_names((p_t["train"] + p_v["train"]) / 2)}
    for k, label in (("tree", "Fusion tree (cross-validated)"), ("logistic", "Fusion logistic (cross-validated)")):
        cv = cross_val_predict(make_stacker(k, a), F["train"].values, y["train"], cv=skf)
        train_preds[label] = np.array([names[v] for v in cv])
    print_table("TRAIN, honest 5-fold estimates", true_names["train"], train_preds)

    fused_p = {}
    for s in ("val", "test"):
        fused_p[s] = {k: p_class(m, F[s].values, fl) for k, m in stackers.items()}
        preds = {"Text expert": to_names(p_t[s]), "Visual expert": to_names(p_v[s])}
        if rf_a is not None:
            preds["All-features forest"] = to_names(p_class(rf_a, Xa[s], fl))
        preds["Average of experts"] = to_names((p_t[s] + p_v[s]) / 2)
        preds[f"Fusion tree (depth {a.stack_depth})"] = to_names(fused_p[s]["tree"])
        preds["Fusion logistic"] = to_names(fused_p[s]["logistic"])
        print_table(s.upper(), true_names[s], preds)
    print("\nThe stackers were trained only on the out-of-fold train predictions; val and test were never used to fit them.")

    # ---- save predictions (same layout as train_forests.py, so audit_subreddits.py works with --tag _fusion<tag>)
    Path(a.preds_dir).mkdir(exist_ok=True)
    for s in ("val", "test"):
        out = pd.DataFrame({"id": data[s]["id"].values, "true_label": y[s],
                            "text_pred": [inv[n] for n in to_names(p_t[s])], "visual_pred": [inv[n] for n in to_names(p_v[s])],
                            "avg_pred": [inv[n] for n in to_names((p_t[s] + p_v[s]) / 2)],
                            "tree_pred": [inv[n] for n in to_names(fused_p[s]["tree"])],
                            "logistic_pred": [inv[n] for n in to_names(fused_p[s]["logistic"])],
                            "text_p_fake": p_t[s], "visual_p_fake": p_v[s],
                            "tree_p_fake": fused_p[s]["tree"], "logistic_p_fake": fused_p[s]["logistic"]})
        if rf_a is not None:
            out["all_pred"] = [inv[n] for n in to_names(p_class(rf_a, Xa[s], fl))]
        out.to_csv(Path(a.preds_dir) / f"{s}_preds_fusion{a.tag}.csv", index=False)
    for k, m in stackers.items():
        joblib.dump({"kind": k, "model": m, "features": FUSION_FEATURES, "fake_label": fl}, models_dir / f"fusion_{k}{a.tag}.joblib")
    print(f"saved predictions -> {a.preds_dir}/{{val,test}}_preds_fusion{a.tag}.csv and stackers -> {a.models_dir}/fusion_*{a.tag}.joblib")

    # ---- evidence file for the LLM
    src = Path(a.evidence_dir) / f"{a.split}_evidence{a.tag}.jsonl"
    if not src.exists():
        print(f"\n{src} not found: run evidence_extract.py --split {a.split} --tag {a.tag} --fake-label {fl} first, then re-run this script.")
        return
    edges = level_edges(F["train"])
    s = a.split
    index = {str(i): k for k, i in enumerate(data[s]["id"].values)}
    stacker = stackers[a.stacker]
    p_fake_all = fused_p[s][a.stacker]
    out_path = Path(a.evidence_dir) / f"{s}_fusion_{a.stacker}{a.tag}.jsonl"
    n, max_diff, missing = 0, 0.0, 0
    with open(src) as fin, open(out_path, "w") as fout:
        for line in fin:
            rec = json.loads(line)
            k = index.get(str(rec["id"]))
            if k is None:
                missing += 1
                continue
            ev_p_text = rec["text"]["p_positive"] if fl == 1 else 1 - rec["text"]["p_positive"]
            ev_p_vis = rec["visual"]["p_positive"] if fl == 1 else 1 - rec["visual"]["p_positive"]
            max_diff = max(max_diff, abs(ev_p_text - p_t[s][k]), abs(ev_p_vis - p_v[s][k]))
            block = fusion_block(a.stacker, stacker, F[s].values[k], p_fake_all[k], fl, edges,
                                 rec["text"]["prediction_name"], rec["visual"]["prediction_name"])
            rec["fusion"] = block
            rec["fusion_summary"] = describe_fusion(block)
            fout.write(json.dumps(rec) + "\n")
            n += 1
    print(f"\nwrote {n} posts -> {out_path}" + (f" ({missing} evidence posts had no fusion row)" if missing else ""))
    print(f"largest difference between the evidence file's expert probabilities and the ones used here: {max_diff:.2e}"
          + ("" if max_diff < 1e-6 else "  <-- the evidence file was made with different models; re-run evidence_extract.py"))
    fused = [json.loads(l) for l in open(out_path)]
    acc = np.mean([r["fusion"]["prediction_name"] == r["true_label_name"] for r in fused])
    dis = [r for r in fused if r["text"]["prediction_name"] != r["visual"]["prediction_name"]]
    acc_d = np.mean([r["fusion"]["prediction_name"] == r["true_label_name"] for r in dis]) if dis else float("nan")
    print(f"fusion verdict accuracy on these posts: {acc:.3f}; on the {len(dis)} posts where the experts disagree: {acc_d:.3f}")


if __name__ == "__main__":
    main()