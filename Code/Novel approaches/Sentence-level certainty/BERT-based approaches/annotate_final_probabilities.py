"""
append_fields.py  —  for each article (which has exactly one evidence sentence),
appends two fields after publication_date:
  - polarity        : the "polarity" value of the evidence sentence
  - final_certainty : certainty-weighted score using anchors
                      Certain=0.95, Probable=0.75, Doubtful=0.25

Usage:
    python append_fields.py <input_file> [output_file]
"""

import json
import sys
from pathlib import Path

CERTAINTY_ANCHORS = {
    "certain":  0.95,
    "probable": 0.75,
    "doubtful": 0.25,
}


def compute_final_certainty(scores: dict) -> float | None:
    if not scores:
        return None
    total = sum(
        CERTAINTY_ANCHORS[label.lower()] * weight
        for label, weight in scores.items()
        if label.lower() in CERTAINTY_ANCHORS
    )
    return round(total, 4)


def append_fields(data: list) -> tuple[list, int]:
    updated = 0
    for entry in data:
        for article in entry.get("articles") or []:
            sentences = article.get("evidence_sentences") or []
            if not sentences:
                continue

            sentence = sentences[0]
            polarity          = sentence.get("polarity")
            certainty_scores  = sentence.get("certainty_scores")

            final_certainty = compute_final_certainty(certainty_scores)

            # Rebuild article dict with new fields inserted after publication_date
            new_article = {}
            for key, value in article.items():
                new_article[key] = value
                if key == "publication_date":
                    new_article["polarity"]         = polarity
                    new_article["final_certainty"]  = final_certainty

            article.clear()
            article.update(new_article)
            updated += 1

    return data, updated


def main():
    if len(sys.argv) < 2:
        print("Usage: python append_fields.py <input_file> [output_file]")
        sys.exit(1)

    input_path  = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else input_path.with_stem(input_path.stem + "_appended")

    print(f"Reading {input_path} ...")
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    data, updated = append_fields(data)

    print(f"Writing {output_path} ...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\n  Articles updated : {updated:,}")
    print(f"\nDone! Saved to: {output_path}")


if __name__ == "__main__":
    main()