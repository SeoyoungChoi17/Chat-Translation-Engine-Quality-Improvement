#!/usr/bin/env python3
"""Heuristic error analysis for translation experiment outputs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import sacrebleu


ENGLISH_RE = re.compile(r"[A-Za-z]{2,}")
KOREAN_RE = re.compile(r"[가-힣]")
GAME_TERMS = {
    "heal": ["힐", "치료"],
    "ult": ["궁", "궁극", "ultimate"],
    "lag": ["렉", "지연"],
    "mid": ["미드", "중앙"],
    "top": ["탑", "상단"],
    "cooldown": ["쿨", "재사용"],
}


def categorize(row: pd.Series) -> list[str]:
    source = str(row["source"])
    reference = str(row["reference"])
    prediction = str(row["prediction"])
    categories: list[str] = []

    if ENGLISH_RE.search(prediction):
        categories.append("untranslated_english")
    if not KOREAN_RE.search(prediction):
        categories.append("non_korean_output")
    if len(prediction) < max(4, len(reference) * 0.45):
        categories.append("under_translation")
    if len(prediction) > max(20, len(reference) * 1.8):
        categories.append("over_translation")
    if re.search(r"\s+(은|는|이|가|을|를|의|에|에서|으로|로|와|과)\b", prediction):
        categories.append("korean_spacing_particle")
    if any(term in source.lower() for term in GAME_TERMS):
        matched = False
        for term, ko_terms in GAME_TERMS.items():
            if term in source.lower() and any(ko in prediction.lower() for ko in ko_terms):
                matched = True
        if not matched:
            categories.append("game_term_mistranslation")
    if not categories:
        categories.append("acceptable_or_needs_human_review")
    return categories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="translations.csv path")
    parser.add_argument("--output", required=True, help="analysis json path")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["categories"] = df.apply(categorize, axis=1)
    counter = Counter(category for categories in df["categories"] for category in categories)

    predictions = df["prediction"].fillna("").astype(str).tolist()
    references = [df["reference"].fillna("").astype(str).tolist()]
    summary = {
        "input": args.input,
        "num_examples": len(df),
        "bleu": sacrebleu.corpus_bleu(predictions, references).score,
        "chrf": sacrebleu.corpus_chrf(predictions, references).score,
        "error_counts": dict(counter.most_common()),
        "examples": df[["source", "reference", "prediction", "categories"]]
        .head(10)
        .to_dict("records"),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
