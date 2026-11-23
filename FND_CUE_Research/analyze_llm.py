"""Does the LLM add anything over the two experts, and does it behave consistently?

When the two experts disagree on a two-class task, exactly one of them is right. So on those posts the
LLM's job is simply to pick the right expert. This script measures that against simple rules
(always text, always visual, the more confident expert, the average of the two probabilities),
and checks basic consistency (does the verdict match the expert the model says it trusted? does it
just copy whichever expert is listed first?).

  python analyze_llm.py --llm llm/<your file>.jsonl --show 5
"""
import argparse
import json
import textwrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="evidence/test_evidence_nometa.jsonl")
    ap.add_argument("--llm", required=True)
    ap.add_argument("--show", type=int, default=0, help="print N disagreement cases with the LLM's rationale")
    a = ap.parse_args()

    ev = {r["id"]: r for r in map(json.loads, open(a.evidence))}
    rows = [json.loads(l) for l in open(a.llm)]
    name = {}
    for r in ev.values():
        for e in ("text", "visual"):
            name[r[e]["prediction"]] = r[e]["prediction_name"]

    recs = []
    for r in rows:
        x = ev[r["id"]]
        t, v = x["text"], x["visual"]
        truth = r["true_label_name"]
        avg = name[1] if (t["p_positive"] + v["p_positive"]) / 2 >= 0.5 else name[0]
        recs.append({"id": r["id"], "truth": truth, "agree": t["prediction_name"] == v["prediction_name"],
                     "llm": r["verdict"], "text": t["prediction_name"], "visual": v["prediction_name"],
                     "more_conf": t["prediction_name"] if t["confidence"] >= v["confidence"] else v["prediction_name"],
                     "avg": avg, "first": r["order"][0], "order": r["order"], "trusted": r["trusted_expert"],
                     "row": r, "x": x})

    def acc(sub, key):
        return sum(q[key] == q["truth"] for q in sub) / len(sub) if sub else float("nan")

    print(f"{'subset':<22}{'n':>5}{'LLM':>8}{'text':>8}{'visual':>8}{'more-conf':>11}{'average':>9}")
    for label, sub in [("all posts", recs), ("experts agree", [q for q in recs if q["agree"]]),
                       ("experts disagree", [q for q in recs if not q["agree"]])]:
        print(f"{label:<22}{len(sub):>5}" + "".join(f"{acc(sub, k):>{w}.3f}" for k, w in
              [("llm", 8), ("text", 8), ("visual", 8), ("more_conf", 11), ("avg", 9)]))

    dis = [q for q in recs if not q["agree"]]
    ans = [q for q in dis if q["llm"] in ("fake", "real")]
    print("\nOn posts where the experts disagree:")
    if dis:
        print(f"  LLM did not answer (uncertain or unparsed): {len(dis) - len(ans)} of {len(dis)}")
    if ans:
        pick_first = sum(q["llm"] == q[q["first"]] for q in ans) / len(ans)
        pick_text = sum(q["llm"] == q["text"] for q in ans) / len(ans)
        print(f"  LLM sided with the expert listed first: {pick_first:.0%} (50% would mean no order effect)")
        print(f"  LLM sided with the text expert: {pick_text:.0%}, with the visual expert: {1 - pick_text:.0%}")
        claimed = [q for q in ans if q["trusted"] in ("text", "visual")]
        if claimed:
            ok = sum(q["llm"] == q[q["trusted"]] for q in claimed) / len(claimed)
            print(f"  verdict matches the expert it says it trusted: {ok:.0%} of {len(claimed)}")
    overrides = [q for q in recs if q["agree"] and q["llm"] in ("fake", "real") and q["llm"] != q["text"]]
    print(f"\nOn posts where the experts agree, the LLM overrode both: {len(overrides)} of {sum(q['agree'] for q in recs)}")
    print(f"Not answered overall: {sum(q['llm'] not in ('fake', 'real') for q in recs)} of {len(recs)}")

    for q in dis[:a.show]:
        t, v, r = q["x"]["text"], q["x"]["visual"], q["row"]
        print("\n" + "-" * 78)
        print(f"{q['id']} | truth {q['truth'].upper()} | headline: {q['x'].get('title_for_human_review_only', '')[:110]}")
        print(f"text expert  : {t['prediction_name']} ({t['confidence']:.2f})   visual expert: {v['prediction_name']} ({v['confidence']:.2f})")
        print(f"listed order : {q['order']}   LLM verdict: {r['verdict']} | trusted: {r['trusted_expert']} | cited: {r['cited_features']}")
        print(textwrap.fill("rationale: " + r["rationale"], 100, subsequent_indent="    "))


if __name__ == "__main__":
    main()