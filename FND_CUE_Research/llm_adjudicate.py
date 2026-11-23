"""LLM adjudicator / explainer (local Ollama model).

Two modes:

  --mode adjudicate   (default) the LLM reads both experts' evidence, DECIDES real or fake, and explains.
  --mode explain      the verdict is already fixed by the fusion model (fusion.py). The LLM must not change it:
                      it only explains it, using the fusion rule and both experts' evidence, and must say which
                      evidence argues against the verdict.

The model never sees the headline or the image, only the evidence file.

# A). LLM as judge (pilot)
python llm_adjudicate.py
python llm_adjudicate.py --confidence hide
python llm_adjudicate.py --prompt calibrated
python analyze_llm.py --llm llm/<each pilot file>.jsonl

# B) LLM explains the fused verdicts, both stackers
python llm_adjudicate.py --mode explain
python llm_adjudicate.py --mode explain --evidence evidence/test_fusion_logistic_nometa.jsonl

"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

SYSTEM_PROMPT = (
    "You are an expert analyst of online misinformation. You will receive evidence from two machine-learning "
    "experts that each looked at a different part of one social-media post: one expert analysed the writing style "
    "of the headline, the other analysed the image and how well it matches the headline. You never see the post "
    "itself, only their evidence.\n\n"
    "Decide whether the post is FAKE or REAL. In this dataset FAKE covers satire or parody, misleading content, "
    "imposter content, a false connection (the image does not match the headline) and manipulated content. "
    "REAL means an ordinary, unaltered post.\n\n"
    "Rules:\n"
    "- Use ONLY the evidence provided. Do not invent facts about the post or features that are not listed.\n"
    "- The experts can disagree. Weigh how strong and how relevant each expert's evidence is, and say which "
    "expert you trusted more. A confident expert is not automatically the right one.\n"
    "- Cite features by the exact code name in square brackets, for example [clip_sim].\n"
    "- If the evidence is too weak or conflicting, answer \"uncertain\".\n\n"
    "Reply with a single JSON object and nothing else, in exactly this form:\n"
    "{\"verdict\": \"fake\" | \"real\" | \"uncertain\", "
    "\"trusted_expert\": \"text\" | \"visual\" | \"neither\", "
    "\"cited_features\": [\"feature_code_name\", ...], "
    "\"rationale\": \"two to four sentences explaining the decision using only the evidence\"}"
)

CALIBRATED_RULES = (
    "\n\nYou are also given the experts' track record on 1,000+ held-out validation posts (never the post in "
    "front of you). These are facts about how reliable each expert has been, not about this post. Use them "
    "to weigh the two experts. When both experts agree they are usually right, so do not override them "
    "unless the evidence clearly contradicts them. You may cite the track record in your rationale."
)

EXPLAIN_SYSTEM_PROMPT = (
    "You are an expert analyst of online misinformation. A social-media post (a headline plus an image) has already "
    "been classified as FAKE or REAL by a combined model that uses both the text and the image. That verdict is "
    "FINAL: you must not change it, doubt it or argue for the other class. Your job is to explain it to a reader who "
    "cannot see the post.\n\n"
    "You are given (1) the combined decision with the simple rule or weights that produced it, and (2) the evidence of "
    "two experts: a text expert (headline writing style) and a visual expert (image appearance and how well the image "
    "matches the headline). You never see the post itself. In this dataset FAKE covers satire or parody, misleading "
    "content, imposter content, a false connection (the image does not match the headline) and manipulated content; "
    "REAL means an ordinary, unaltered post.\n\n"
    "Rules:\n"
    "- Use ONLY the evidence provided. Never invent facts, numbers or features. Every number you quote must appear in "
    "the evidence.\n"
    "- Cite features by the exact code name in square brackets, for example [clip_sim], and only features that appear "
    "in the evidence.\n"
    "- List in supporting_features the features whose evidence supports the verdict.\n"
    "- Be honest about evidence that argues against the verdict: an expert that disagrees with it, a feature marked "
    "as arguing against it, or a probability close to 0.5. List those features in counter_features and describe them "
    "in counter_evidence. If nothing in the evidence argues against the verdict, write \"none\".\n"
    "- If the verdict is low-confidence (probability close to 0.5), say so in the rationale.\n\n"
    "Reply with a single JSON object and nothing else, in exactly this form:\n"
    "{\"verdict\": \"fake\" | \"real\" (repeat the given verdict), "
    "\"supporting_features\": [\"feature_code_name\", ...], "
    "\"counter_features\": [\"feature_code_name\", ...], "
    "\"counter_evidence\": \"one or two sentences, or none\", "
    "\"rationale\": \"two to four sentences explaining why the verdict is what it is, using only the evidence\"}"
)


def reliability_text(val_preds_path):
    """Track record of each expert, computed from validation predictions only."""
    d = pd.read_csv(val_preds_path)
    y = d["true_label"].values
    info = {}
    lines = [f"Track record on {len(d)} validation posts:"]
    for e in ("text", "visual"):
        p1 = d[f"{e}_p1"].values
        conf = pd.Series([max(p, 1 - p) for p in p1])
        ok = pd.Series(d[f"{e}_pred"].values == y)
        info[e] = (conf, ok)
        parts = []
        for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
            m = (conf >= lo) & (conf < hi)
            if m.sum() >= 20:
                parts.append(f"confidence {lo:.1f}-{min(hi, 1.0):.1f}: right {ok[m].mean():.0%}")
        lines.append(f"- {e.capitalize()} expert: right {ok.mean():.0%} overall; " + "; ".join(parts) + ".")
    t_pred, v_pred = d["text_pred"].values, d["visual_pred"].values
    agree = pd.Series(t_pred == v_pred)
    lines.append(f"- When the two experts agree ({agree.mean():.0%} of posts) they are right {pd.Series(t_pred == y)[agree].mean():.0%} of the time.")
    dis = ~agree
    more_text = (info["text"][0] >= info["visual"][0]).values
    more_pred = pd.Series([t if mt else v for t, v, mt in zip(t_pred, v_pred, more_text)])
    lines.append(f"- When they disagree, the more confident expert is right {(more_pred.values == y)[dis.values].mean():.0%} of the time "
                 f"and the less confident one {1 - (more_pred.values == y)[dis.values].mean():.0%}.")
    return "\n".join(lines)


VERDICTS = {"fake", "real", "uncertain"}
TRUSTED = {"text", "visual", "neither"}
CONF_RE = r" \((?:confidence|probability) [0-9.]+\)"


def order_for(post_id, seed):
    h = int(hashlib.sha256(f"{seed}:{post_id}".encode()).hexdigest(), 16)
    return ["text", "visual"] if h % 2 == 0 else ["visual", "text"]


def build_user_prompt(rec, order, show_confidence):
    parts = []
    for k, name in enumerate(order, 1):
        s = rec[f"{name}_summary"]
        if not show_confidence:
            s = re.sub(CONF_RE, "", s)
        parts.append(f"=== Evidence {k} ===\n{s}")
    return "\n\n".join(parts) + "\n\nGive your JSON answer now."


def build_explain_prompt(rec, order, show_confidence):
    verdict = rec["fusion"]["prediction_name"].upper()
    fusion = rec["fusion_summary"]
    if not show_confidence:
        fusion = re.sub(CONF_RE, "", fusion)
    parts = [f"=== Combined decision (final, do not change) ===\n{fusion}"]
    for k, name in enumerate(order, 1):
        s = rec[f"{name}_summary"]
        if not show_confidence:
            s = re.sub(CONF_RE, "", s)
        parts.append(f"=== Expert evidence {k} ===\n{s}")
    return "\n\n".join(parts) + f"\n\nThe verdict is {verdict}. Explain it. Give your JSON answer now."


def _json_candidates(text):
    cands = [text.strip()]
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        cands.append(m.group(0))
    for c in cands:
        c = re.sub(r"^```(?:json)?|```$", "", c.strip(), flags=re.M).strip()
        try:
            d = json.loads(c)
        except Exception:
            continue
        if isinstance(d, dict):
            yield d


def _clean_features(feats):
    return [re.sub(r"^\[|\]$", "", str(f).strip()) for f in feats]


def parse(text):
    """Adjudicate mode. Return (dict, ok). Accepts bare JSON, fenced JSON, or JSON embedded in other text."""
    for d in _json_candidates(text):
        v = str(d.get("verdict", "")).strip().lower()
        t = str(d.get("trusted_expert", "")).strip().lower()
        feats = d.get("cited_features", [])
        if v in VERDICTS and isinstance(feats, list):
            return {"verdict": v, "trusted_expert": t if t in TRUSTED else "neither",
                    "cited_features": _clean_features(feats), "rationale": str(d.get("rationale", "")).strip()}, True
    return {"verdict": "unparsed", "trusted_expert": "", "cited_features": [], "rationale": ""}, False


def parse_explain(text):
    """Explain mode. Return (dict, ok)."""
    for d in _json_candidates(text):
        v = str(d.get("verdict", "")).strip().lower()
        sup = d.get("supporting_features", d.get("cited_features", []))
        cnt = d.get("counter_features", [])
        if v in ("fake", "real") and isinstance(sup, list) and isinstance(cnt, list):
            return {"echoed_verdict": v, "cited_features": _clean_features(sup), "counter_features": _clean_features(cnt),
                    "counter_evidence": str(d.get("counter_evidence", "")).strip(),
                    "rationale": str(d.get("rationale", "")).strip()}, True
    return {"echoed_verdict": "", "cited_features": [], "counter_features": [], "counter_evidence": "", "rationale": ""}, False


def chat(url, model, messages, temperature, timeout):
    body = {"model": model, "messages": messages, "temperature": temperature,
            "response_format": {"type": "json_object"}}
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=timeout)
    if r.status_code >= 400 and "response_format" in r.text:      # server without JSON mode
        body.pop("response_format")
        r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if "choices" not in data:
        raise RuntimeError(f"LLM returned: {data}")
    return data["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["adjudicate", "explain"], default="adjudicate")
    ap.add_argument("--evidence", default=None,
                    help="default: evidence/test_evidence_nometa.jsonl (adjudicate) or evidence/test_fusion_tree_nometa.jsonl (explain)")
    ap.add_argument("--out", default=None, help="default: llm/<evidence name>_<confidence>_<model>.jsonl")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--confidence", choices=["show", "hide"], default="show")
    ap.add_argument("--prompt", choices=["basic", "calibrated"], default="basic",
                    help="adjudicate mode only: calibrated adds each expert's validation track record to the system prompt")
    ap.add_argument("--val-preds", default="predictions/val_preds_nometa.csv")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    explain = a.mode == "explain"
    if a.evidence is None:
        a.evidence = "evidence/test_fusion_tree_nometa.jsonl" if explain else "evidence/test_evidence_nometa.jsonl"
    if explain and a.prompt == "calibrated":
        raise SystemExit("--prompt calibrated only applies to --mode adjudicate")

    system_prompt = EXPLAIN_SYSTEM_PROMPT if explain else SYSTEM_PROMPT
    if a.prompt == "calibrated":
        if a.confidence == "hide":
            raise SystemExit("--prompt calibrated needs the experts' confidence; use --confidence show")
        block = reliability_text(a.val_preds)
        system_prompt = SYSTEM_PROMPT + CALIBRATED_RULES + "\n\n" + block
        print(block + "\n")

    recs = [json.loads(l) for l in open(a.evidence)]
    if explain and recs and "fusion" not in recs[0]:
        raise SystemExit(f"{a.evidence} has no fusion verdicts: run fusion.py first, or use --mode adjudicate")
    if a.limit:
        recs = recs[:a.limit]
    suffix = "_explain" if explain else ("" if a.prompt == "basic" else "_" + a.prompt)
    out = Path(a.out or f"llm/{Path(a.evidence).stem}_{a.confidence}conf_{a.model.replace(':', '-')}_t{a.temperature}{suffix}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [r for r in recs if r["id"] not in done]
    print(f"[{a.mode}] {len(recs)} posts, {len(done)} already done, {len(todo)} to run -> {out}")

    parser = parse_explain if explain else parse
    build = build_explain_prompt if explain else build_user_prompt
    t0 = time.time()
    with open(out, "a") as f:
        for k, rec in enumerate(todo, 1):
            order = order_for(rec["id"], a.seed)
            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": build(rec, order, a.confidence == "show")}]
            raw, ans, ok = "", None, False
            for attempt in range(2):
                try:
                    raw = chat(a.url, a.model, messages, a.temperature, a.timeout)
                except Exception as e:
                    raw = f"REQUEST_ERROR: {e}"
                    break
                ans, ok = parser(raw)
                if ok:
                    break
                messages = messages[:2] + [{"role": "assistant", "content": raw},
                                           {"role": "user", "content": "That was not valid. Reply with the JSON object only."}]
            ans = ans or parser("")[0]
            settings = {"model": a.model, "confidence": a.confidence, "temperature": a.temperature, "seed": a.seed,
                        "prompt": a.prompt, "mode": a.mode, "evidence": a.evidence}
            row = {"id": rec["id"], "true_label_name": rec["true_label_name"], "order": order,
                   "text_pred": rec["text"]["prediction_name"], "visual_pred": rec["visual"]["prediction_name"]}
            if explain:
                row["fusion_verdict"] = rec["fusion"]["prediction_name"]
                row["verdict"] = rec["fusion"]["prediction_name"]          # fixed by the fusion model, not by the LLM
            row.update(ans)
            row.update({"parse_ok": ok, "raw": raw, "settings": settings})
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} done, {(time.time() - t0) / k:.1f}s per post", flush=True)

    rows = [json.loads(l) for l in open(out)]
    n = len(rows)
    parsed = [r for r in rows if r["parse_ok"]]
    if explain:
        kept = sum(r["echoed_verdict"] == r["verdict"] for r in parsed)
        correct = sum(r["verdict"] == r["true_label_name"] for r in rows)
        cites = sum(bool(r["cited_features"]) for r in parsed)
        print(f"\nposts: {n} | unparsed: {n - len(parsed)} | LLM repeated the given verdict: {kept}/{len(parsed)} | "
              f"explanations citing at least one feature: {cites}/{len(parsed)}")
        print(f"accuracy of the fusion verdict (fixed, not chosen by the LLM): {correct / n:.3f}")
        print("next: python check_explanations.py   (grounding and faithfulness)")
        return
    answered = [r for r in parsed if r["verdict"] in ("fake", "real")]
    correct = sum(r["verdict"] == r["true_label_name"] for r in answered)
    print(f"\nposts: {n} | unparsed: {n - len(parsed)} | uncertain: {len(parsed) - len(answered)} | answered: {len(answered)}")
    if answered:
        print(f"accuracy on answered posts: {correct / len(answered):.3f} ({correct}/{len(answered)})")
        print(f"accuracy counting uncertain/unparsed as wrong: {correct / n:.3f}")
        for e in ("text", "visual"):
            print(f"{e} expert accuracy on the same posts: {sum(r[f'{e}_pred'] == r['true_label_name'] for r in rows) / n:.3f}")


if __name__ == "__main__":
    main()