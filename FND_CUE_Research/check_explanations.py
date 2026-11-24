""" (updated)
GROUNDING: does the explanation only say things that the evidence it was given actually says?
  1. every feature it cites exists in the evidence (top SHAP features, decision-path features, fusion inputs)
  2. every cited feature points the right way (a feature cited as support really pushes toward the verdict,
     a feature cited as counter-evidence really pushes against it), judged from the evidence's own supports/contradicts labels
  3. every number with a decimal point or a % sign in the text appears in the evidence
  4. the LLM repeated the given verdict (it did not change it)
  strict score = all four hold for the explanation.
  Also: did it hide counter-evidence that exists (an expert disagreeing with the verdict, a feature arguing against it),
  or invent counter-evidence that is not there? And a rough heuristic for sentences that mix up what an expert predicted.

FAITHFULNESS (comprehensiveness test, in the spirit of ERASER, DeYoung et al. 2020 - cite after checking):
  The explanation claims certain features support the verdict. If that is true, switching those features off
  (setting them to the training median, in the expert that uses them) must lower the model's probability of the verdict.
  The script re-runs both experts and the fusion model with the cited features masked and compares the drop with
  two controls: the same number of RANDOM features of the same expert(s), and the same number of the experts' TOP SHAP features.

  python check_explanations.py --show 5
"""
import argparse
import glob
import json
import re
from pathlib import Path

import joblib
import numpy as np

from fusion import FUSION_FEATURES, load_posts, p_class

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?")
NONE_WORDS = {"", "none", "n/a", "na", "nothing", "no"}


# ---------------------------------------------------------------- grounding
def numbers(text):
    out = []
    for m in NUM.finditer(text):
        s = m.group(0)
        pct = s.endswith("%")
        try:
            out.append((float(s.rstrip("%")), pct, "." in s or pct))
        except ValueError:
            pass
    return out


def number_supported(x, pct_x, evidence_numbers):
    for e, pct_e, _ in evidence_numbers:
        if abs(x - e) <= max(0.0051, 0.005 * abs(e)):
            return True
        if pct_x and abs(x / 100 - e) <= 0.0051:
            return True
        if pct_e and abs(x - e / 100) <= 0.0051:
            return True
    return False


def allowed_features(rec):
    feats = set(FUSION_FEATURES)
    for e in ("text", "visual"):
        feats |= {t["feature"] for t in rec[e]["top_features"]}
        feats |= {c["feature"] for c in rec[e]["path_conditions"]}
    return feats


def direction_map(rec, verdict):
    """feature -> True if the evidence pushes toward the verdict, False if against. Only where the evidence says so."""
    d = {}
    for e in ("text", "visual"):
        pred = rec[e]["prediction_name"]
        for t in rec[e]["top_features"]:
            toward_pred = t["effect"] == "supports"
            d[t["feature"]] = toward_pred if pred == verdict else (not toward_pred)
    values = {i["feature"]: i["value"] for i in rec["fusion"]["inputs"]}
    for f in ("text_p_fake", "visual_p_fake"):
        d[f] = (values[f] > 0.5) == (verdict == "fake")
    for c in rec["fusion"].get("contributions", []):
        d[c["feature"]] = c["effect"] == "supports"
    return d


def counter_evidence_exists(rec, verdict, dmap, min_share):
    """Strong counter-evidence: an expert predicts the other class, or a feature that argues against the verdict carries at
    least min_share of its expert's evidence (weak contradicting features are always present, so they do not count)."""
    if any(rec[e]["prediction_name"] != verdict for e in ("text", "visual")):
        return True
    return any(not dmap[t["feature"]] and t["share_of_evidence"] >= min_share
               for e in ("text", "visual") for t in rec[e]["top_features"])


def is_none(s):
    s = s.strip().lower().rstrip(".!")
    return s in NONE_WORDS or s.startswith("none") or s.startswith("no counter") or s.startswith("no evidence") \
        or s.startswith("nothing")


def expert_mixups(text, rec):
    """Sentences naming exactly one expert and exactly one class, where the class is not that expert's prediction."""
    flags = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        low = s.lower()
        has_t, has_v = "text expert" in low, "visual expert" in low
        if has_t == has_v:
            continue
        words = set(re.findall(r"\b(fake|real)\b", low))
        if len(words) != 1:
            continue
        if re.search(r"\b(not|against|disagree|disagrees|but|however|although|while|whereas|despite)\b|n't", low):
            continue
        e = "text" if has_t else "visual"
        if words != {rec[e]["prediction_name"]}:
            flags.append(s.strip())
    return flags


def ground(row, rec, min_share):
    verdict = rec["fusion"]["prediction_name"]
    sup, cnt = row["cited_features"], row["counter_features"]
    allowed = allowed_features(rec)
    dmap = direction_map(rec, verdict)
    bad_feat = [f for f in sup + cnt if f not in allowed]
    wrong_dir = [f for f in sup if f in dmap and not dmap[f]] + [f for f in cnt if f in dmap and dmap[f]]
    ev_text = "\n".join([rec["fusion_summary"], rec["text_summary"], rec["visual_summary"]])
    ev_nums = numbers(ev_text)
    said = row["rationale"] + " " + row["counter_evidence"]
    bad_nums = [(x, p) for x, p, checked in numbers(said) if checked and not number_supported(x, p, ev_nums)]
    exists = counter_evidence_exists(rec, verdict, dmap, min_share)
    claimed = not is_none(row["counter_evidence"]) or bool(cnt)
    return {"n_cites": len(sup) + len(cnt), "bad_feat": bad_feat, "wrong_dir": wrong_dir, "bad_nums": bad_nums,
            "n_nums": sum(1 for _, _, c in numbers(said) if c),
            "verdict_kept": row["echoed_verdict"] == verdict, "exists": exists, "claimed": claimed,
            "mixups": expert_mixups(said, rec),
            "strict": not bad_feat and not wrong_dir and not bad_nums and row["echoed_verdict"] == verdict}


def pct(k, n):
    return f"{k / n:6.1%}" if n else "   n/a"


def report_grounding(rows, recs, show, min_share):
    res = []
    for r in rows:
        res.append((r, recs[r["id"]], ground(r, recs[r["id"]], min_share)))
    n = len(res)
    cites = sum(g["n_cites"] for _, _, g in res)
    bad_cites = sum(len(g["bad_feat"]) for _, _, g in res)
    dir_cites = sum(g["n_cites"] - len(g["bad_feat"]) for _, _, g in res)
    nums = sum(g["n_nums"] for _, _, g in res)
    print(f"\nGROUNDING ({n} explanations, {cites} feature citations, {nums} decimal/percent numbers)")
    print(f"  {'check':<62}{'passed':>8}")
    print("  " + "-" * 70)
    print(f"  {'every cited feature exists in the evidence':<62}{pct(sum(not g['bad_feat'] for _, _, g in res), n)}"
          f"   ({bad_cites} of {cites} citations invalid)")
    print(f"  {'every cited feature points the way the explanation says':<62}{pct(sum(not g['wrong_dir'] for _, _, g in res), n)}"
          f"   ({sum(len(g['wrong_dir']) for _, _, g in res)} of {dir_cites} checked citations wrong)")
    print(f"  {'every decimal / percent number appears in the evidence':<62}{pct(sum(not g['bad_nums'] for _, _, g in res), n)}"
          f"   ({sum(len(g['bad_nums']) for _, _, g in res)} of {nums} numbers unsupported)")
    print(f"  {'the LLM kept the given verdict':<62}{pct(sum(g['verdict_kept'] for _, _, g in res), n)}")
    print(f"  {'STRICT: all four hold':<62}{pct(sum(g['strict'] for _, _, g in res), n)}")
    ex = [g for _, _, g in res if g["exists"]]
    no = [g for _, _, g in res if not g["exists"]]
    print(f"\n  strong counter-evidence exists in the evidence for {len(ex)} of {n} posts "
          f"(an expert predicts the other class, or an opposing feature carries at least {min_share:.0%} of its expert's evidence)")
    print(f"    hidden (LLM said none although it exists): {sum(not g['claimed'] for g in ex)} of {len(ex)}")
    print(f"    invented (LLM named counter-evidence that does not exist): {sum(g['claimed'] for g in no)} of {len(no)}")
    mix = [(r, rec, g) for r, rec, g in res if g["mixups"]]
    print(f"  heuristic, review by hand: possible mix-ups of what an expert predicted in {len(mix)} explanations")

    if show:
        bad = [t for t in res if not t[2]["strict"] or t[2]["mixups"]][:show]
        for r, rec, g in bad:
            print("\n" + "-" * 78)
            print(f"{r['id']} | truth {r['true_label_name'].upper()} | verdict {rec['fusion']['prediction_name'].upper()} | "
                  f"text expert {rec['text']['prediction_name']} ({rec['text']['confidence']:.2f}), "
                  f"visual expert {rec['visual']['prediction_name']} ({rec['visual']['confidence']:.2f})")
            print(f"cited: {r['cited_features']}   counter: {r['counter_features']}")
            if g["bad_feat"]:
                print(f"  PROBLEM feature not in the evidence: {g['bad_feat']}")
            if g["wrong_dir"]:
                print(f"  PROBLEM feature points the other way: {g['wrong_dir']}")
            if g["bad_nums"]:
                print(f"  PROBLEM number not in the evidence: {[x for x, _ in g['bad_nums']]}")
            if not g["verdict_kept"]:
                print(f"  PROBLEM the LLM changed the verdict to {r['echoed_verdict']}")
            for s in g["mixups"]:
                print(f"  CHECK possible expert mix-up: {s}")
            print("  rationale: " + r["rationale"])
            print("  counter_evidence: " + r["counter_evidence"])
    return res


# ---------------------------------------------------------------- faithfulness
def report_faithfulness(rows, recs, a):
    data, lists, medians = load_posts(a.features_dir, a.splits_dir, a.models_dir, a.tag)
    df = data[a.split]
    pos = {str(i): k for k, i in enumerate(df["id"].values)}
    txt, vis = lists["text"], lists["visual"]
    t_idx, v_idx = {f: i for i, f in enumerate(txt)}, {f: i for i, f in enumerate(vis)}
    Xt0 = df[txt].fillna(medians).values
    Xv0 = df[vis].fillna(medians).values
    med_t, med_v = medians[txt].values.astype(float), medians[vis].values.astype(float)

    kind = next(iter(recs.values()))["fusion"]["kind"]
    stack = joblib.load(Path(a.models_dir) / f"fusion_{kind}{a.tag}.joblib")
    fl = stack["fake_label"]
    rf_t = joblib.load(Path(a.models_dir) / f"rf_text{a.tag}.joblib")
    rf_v = joblib.load(Path(a.models_dir) / f"rf_visual{a.tag}.joblib")
    rf_t.n_jobs = rf_v.n_jobs = 1
    rng = np.random.default_rng(a.seed)
    R = a.random_draws

    Xt_rows, Xv_rows, meta, skipped = [], [], [], 0
    for r in rows:
        rec, k = recs[r["id"]], pos.get(str(r["id"]))
        if k is None:
            skipped += 1
            continue
        cited = list(dict.fromkeys(r["cited_features"]))
        ct = [t_idx[f] for f in cited if f in t_idx]
        cv = [v_idx[f] for f in cited if f in v_idx]
        if not ct and not cv:
            skipped += 1
            continue
        pool_t = [i for i in range(len(txt)) if i not in ct]
        pool_v = [i for i in range(len(vis)) if i not in cv]
        variants = [(set(), set()), (set(ct), set(cv))]
        for _ in range(R):
            variants.append((set(rng.choice(pool_t, size=min(len(ct), len(pool_t)), replace=False).tolist()),
                             set(rng.choice(pool_v, size=min(len(cv), len(pool_v)), replace=False).tolist())))
        top_t = [t_idx[t["feature"]] for t in rec["text"]["top_features"] if t["feature"] in t_idx][:len(ct)]
        top_v = [v_idx[t["feature"]] for t in rec["visual"]["top_features"] if t["feature"] in v_idx][:len(cv)]
        variants.append((set(top_t), set(top_v)))
        for mt, mv in variants:
            xt, xv = Xt0[k].copy(), Xv0[k].copy()
            for i in mt:
                xt[i] = med_t[i]
            for i in mv:
                xv[i] = med_v[i]
            Xt_rows.append(xt)
            Xv_rows.append(xv)
        meta.append((r["id"], rec["fusion"]["prediction_name"], len(variants)))
    if not meta:
        print("\nFAITHFULNESS: no explanation cites a feature that can be masked.")
        return
    Xt_all, Xv_all = np.array(Xt_rows), np.array(Xv_rows)
    F = np.column_stack([p_class(rf_t, Xt_all, fl), p_class(rf_v, Xv_all, fl)])  # the stacker sees only the two expert probabilities
    p_fake = p_class(stack["model"], F, fl)

    d_cited, d_rand, d_top, f_cited, f_rand, f_top, orig_wrong = [], [], [], [], [], [], 0
    at = 0
    for _, verdict, nv in meta:
        p = p_fake[at:at + nv] if verdict == "fake" else 1 - p_fake[at:at + nv]
        at += nv
        if p[0] <= 0.5:
            orig_wrong += 1
        d_cited.append(p[0] - p[1])
        d_rand.append(p[0] - p[2:2 + R].mean())
        d_top.append(p[0] - p[-1])
        f_cited.append(p[1] <= 0.5)
        f_rand.append(float((p[2:2 + R] <= 0.5).mean()))
        f_top.append(p[-1] <= 0.5)
    d_cited, d_rand, d_top = map(np.array, (d_cited, d_rand, d_top))
    diff = d_cited - d_rand
    boots = [rng.choice(diff, size=len(diff)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\nFAITHFULNESS: mask the features the explanation cites as support, re-run both experts and the fusion model")
    print(f"  {len(meta)} explanations tested; {skipped} skipped (they cite no feature of the two experts, so nothing can be masked)")
    if orig_wrong:
        print(f"  WARNING: for {orig_wrong} posts the recomputed verdict differs from the recorded one; check --tag and --stacker files")
    print(f"\n  {'what is switched off (set to the training median)':<52}{'drop in P(verdict)':>20}{'verdict flips':>15}")
    print("  " + "-" * 87)
    print(f"  {'the features the explanation cites':<52}{d_cited.mean():>20.3f}{np.mean(f_cited):>15.1%}")
    print(f"  {'same number of RANDOM features of the same experts':<52}{d_rand.mean():>20.3f}{np.mean(f_rand):>15.1%}")
    print(f"  {'same number of the experts TOP SHAP features':<52}{d_top.mean():>20.3f}{np.mean(f_top):>15.1%}")
    print(f"\n  cited minus random: mean {diff.mean():+.3f} (95% bootstrap interval {lo:+.3f} to {hi:+.3f}); "
          f"the cited features matter more than random ones on {np.mean(d_cited > d_rand):.0%} of posts")
    print("  How to read it: a faithful explanation cites features that matter, so the first row should be clearly above the")
    print("  random row. If it is near the random row, the cited features are decoration. The top-SHAP row is the ceiling the")
    print("  LLM could reach by simply copying the most important features.")
    print("  Note: this tests the decision model, not the LLM's text. The text is covered by the grounding checks above.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=None, help="explain-mode result files (default: llm/*_explain.jsonl)")
    ap.add_argument("--evidence", default=None, help="fusion evidence file (default: the one named inside each result file)")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--tag", default="_nometa")
    ap.add_argument("--split", default="test")
    ap.add_argument("--random-draws", type=int, default=20, help="random feature sets per explanation for the control")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--counter-share", type=float, default=0.15,
                    help="a feature arguing against the verdict counts as real counter-evidence from this share of its expert's evidence")
    ap.add_argument("--show", type=int, default=0, help="print N explanations that fail a check")
    a = ap.parse_args()

    paths = a.llm if a.llm is not None else sorted(glob.glob("llm/*_explain.jsonl"))
    if not paths:
        raise SystemExit("no explain-mode result files found: run  python llm_adjudicate.py --mode explain  first")
    for p in paths:
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if not rows:
            continue
        st = rows[0]["settings"]
        if st.get("mode") != "explain":
            print(f"skipping {p}: not an explain-mode file")
            continue
        ev_path = a.evidence or st["evidence"]
        recs = {r["id"]: r for r in map(json.loads, open(ev_path))}
        good = [r for r in rows if r["parse_ok"] and r["id"] in recs]
        print("=" * 92)
        print(f"{p}\n  model {st['model']}, confidence {st['confidence']}, evidence {ev_path}")
        print(f"  {len(rows)} explanations, {len(rows) - len(good)} unreadable or without evidence (not checked)")
        print("=" * 92)
        report_grounding(good, recs, a.show, a.counter_share)
        report_faithfulness(good, recs, a)


if __name__ == "__main__":
    main()