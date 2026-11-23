import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FEATURE_DESCRIPTIONS = {
    "n_words": "Number of words in the headline",
    "avg_word_len": "Average word length in the headline",
    "type_token_ratio": "Share of distinct words in the headline",
    "caps_word_ratio": "Share of words written in ALL CAPS",
    "upper_char_ratio": "Share of letters that are uppercase",
    "exclaim_count": "Number of exclamation marks",
    "question_count": "Number of question marks",
    "quote_count": "Number of quotation marks",
    "punct_ratio": "Share of characters that are punctuation",
    "digit_ratio": "Share of characters that are digits",
    "has_number": "Whether the headline contains a number",
    "flesch_reading_ease": "Reading ease of the headline (higher is easier)",
    "sent_compound": "Overall sentiment of the headline (negative to positive)",
    "sent_pos": "Share of positive sentiment",
    "sent_neg": "Share of negative sentiment",
    "first_person_ratio": "Share of first-person pronouns (I, me, my, we, our)",
    "second_person_ratio": "Share of second-person pronouns (you, your)",
    "negation_count": "Number of negation words (not, no, never, nobody, ...)",
    "absolutist_count": "Number of absolutist or superlative words (always, everyone, worst, ...)",
}

FIRST = {"i", "me", "my", "mine", "we", "us", "our", "ours", "myself"}
SECOND = {"you", "your", "yours", "yourself"}
NEG = {"not", "no", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "cannot", "without"}
ABS = {"always", "never", "all", "every", "everyone", "everybody", "everything", "nobody", "nothing",
       "only", "best", "worst", "completely", "totally", "entire", "absolutely", "ever", "most"}

WORD = re.compile(r"[A-Za-z']+")
vader = SentimentIntensityAnalyzer()


def syllables(word):
    """Rough English syllable count (vowel groups, minus a silent final e)."""
    w = word.lower().strip("'")
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def flesch(words):
    """Flesch reading ease for a one-sentence headline."""
    if not words:
        return 0.0
    return 206.835 - 1.015 * len(words) - 84.6 * sum(syllables(w) for w in words) / len(words)


def features(text):
    text = "" if pd.isna(text) else str(text)
    words = WORD.findall(text)
    low = [w.lower() for w in words]
    n = len(words)
    letters = [c for c in text if c.isalpha()]
    nchar = max(len(text), 1)
    div = max(n, 1)
    v = vader.polarity_scores(text)
    neg_count = sum(w in NEG for w in low) + len(re.findall(r"n't\b", text.lower()))
    return {
        "n_words": n,
        "avg_word_len": float(np.mean([len(w) for w in words])) if n else 0.0,
        "type_token_ratio": len(set(low)) / div,
        "caps_word_ratio": sum(w.isupper() and len(w) > 1 for w in words) / div,
        "upper_char_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "exclaim_count": text.count("!"),
        "question_count": text.count("?"),
        "quote_count": sum(text.count(q) for q in ['"', "“", "”"]),
        "punct_ratio": sum(not c.isalnum() and not c.isspace() for c in text) / nchar,
        "digit_ratio": sum(c.isdigit() for c in text) / nchar,
        "has_number": int(any(c.isdigit() for c in text)),
        "flesch_reading_ease": flesch(words),
        "sent_compound": v["compound"],
        "sent_pos": v["pos"],
        "sent_neg": v["neg"],
        "first_person_ratio": sum(w in FIRST for w in low) / div,
        "second_person_ratio": sum(w in SECOND for w in low) / div,
        "negation_count": neg_count,
        "absolutist_count": sum(w in ABS for w in low),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--out-dir", default="features")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"{a.splits_dir}/{split}.csv")
        col = "title" if "title" in df.columns else "clean_title"
        if col == "clean_title":
            print("WARNING: no raw `title` column; case/punctuation features will be uninformative")
        feats = pd.DataFrame([features(t) for t in df[col]])
        feats.insert(0, "id", df["id"].values)
        feats.to_csv(out / f"text_{split}.csv", index=False)
        print(f"{split}: {feats.shape} -> {out / f'text_{split}.csv'}")

    (out / "text_feature_descriptions.json").write_text(json.dumps(FEATURE_DESCRIPTIONS, indent=1))


if __name__ == "__main__":
    main()