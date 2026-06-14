"""
union_matches.py
----------------
Takes the union of two match files:

  FILE_A  — summary_matches_genia_UMLS_full_clue.json
  FILE_B  — mapped_relations.json

Records present in both (by key) are kept once, using A's version.
Records only in A or only in B are included as-is.

Before inclusion, FILE_A records are checked against
mapped_relations_ambiguous.json — any A record whose
(article_id, ikraph_relation_key) appears there is dropped,
since its factuality label is contested.

Match key: (article_id, ikraph_relation_key, factuality_label, clue_text)
"""

import json

FILE_A     = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\FINAL_relation_matchings_found\\iKraph-Factuality\\summary_matches_factuality_UMLS_lexical_full.json"
FILE_B     = "matched_relations_factuality.json"
AMBIGUOUS  = "matched_relations_ambiguous.json"
OUT_PATH   = "union_matches.json"


def make_key(record: dict) -> tuple:
    return (
        str(record.get("article_id", "")).strip(),
        str(record.get("ikraph_relation_key", "")).strip(),
        str(record.get("factuality_label", "")).strip(),
        str(record.get("clue_text", "")).strip(),
    )


def make_pair_key(record: dict) -> tuple:
    """Broader key used for the ambiguity check."""
    return (
        str(record.get("article_id", "")).strip(),
        str(record.get("ikraph_relation_key", "")).strip(),
    )


def main():
    with open(FILE_A, encoding="utf-8") as f:
        data_a = json.load(f)
    with open(FILE_B, encoding="utf-8") as f:
        data_b = json.load(f)
    try:
        with open(AMBIGUOUS, encoding="utf-8") as f:
            data_amb = json.load(f)
    except FileNotFoundError:
        data_amb = []
        print(f"  (no {AMBIGUOUS} found — skipping ambiguity filter)")

    print(f"File A ({FILE_A}):    {len(data_a):,} records")
    print(f"File B ({FILE_B}):    {len(data_b):,} records")
    print(f"Ambiguous ({AMBIGUOUS}): {len(data_amb):,} records")

    # Build set of ambiguous (article_id, relation_key) pairs
    ambiguous_pairs = {make_pair_key(r) for r in data_amb}

    # Filter A: remove records whose (article, key) is ambiguous
    a_clean = []
    a_ambiguous_count = 0
    for r in data_a:
        if make_pair_key(r) in ambiguous_pairs:
            a_ambiguous_count += 1
        else:
            a_clean.append(r)

    # Index clean A by full key
    seen_keys: set[tuple] = set()
    union: list[dict] = []

    for r in a_clean:
        k = make_key(r)
        if k not in seen_keys:
            seen_keys.add(k)
            union.append(r)

    # Add B records whose key is not already covered by A
    b_new = 0
    b_duplicate = 0
    for r in data_b:
        k = make_key(r)
        if k not in seen_keys:
            seen_keys.add(k)
            union.append(r)
            b_new += 1
        else:
            b_duplicate += 1

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(union, f, indent=2, ensure_ascii=False)

    print(f"""
Results:
  File A records removed as ambiguous : {a_ambiguous_count:,}
  File A records kept                 : {len(a_clean):,}
  File B records added (new)          : {b_new:,}
  File B records already in A (skip)  : {b_duplicate:,}
  Union total                         : {len(union):,} → {OUT_PATH}
""")


if __name__ == "__main__":
    main()