"""
validate_relations.py
---------------------
For each row in genia_relations.csv, finds matching relation keys in
Aggregated_PubMedRelList.json via biokdeid mappings and emits a
structured JSON record for every confirmed or candidate match.

Relation key format:  ent1_bid.ent2_bid.corrType.corrDirection
  corrType  : 2 → positive,  0 → negative
  corrDirection : 12 (ent1→ent2)  or  21 (ent2→ent1)

Usage:
    python validate_relations.py \\
        --relations  genia_relations.csv \\
        --mapping    term_biokdeid_mapping.csv \\
        --pubmed     Aggregated_PubMedRelList.json \\
        --out        validation_results.json

Lexical matching
----------------
Term lookup proceeds in three tiers, stopping at the first hit:

  1. Exact match           – original string, as before.
  2. Canonical match       – both sides reduced to a canonical form:
       • lowercase
       • hyphens and whitespace removed
       • Unicode Greek letters expanded to ASCII (α→alpha, κ→kappa, …)
       • trailing plural suffix stripped  (s / es / ies)
  3. Similarity match      – SequenceMatcher ratio on a lightly normalised
       form (lowercase, separators→space, non-alphanumeric stripped).
       Only the single highest-scoring mapping key is accepted, and only
       when its ratio meets SIMILARITY_THRESHOLD (default 0.85).
       This catches e.g. OxLDL ↔ OxLDLs, TNFalpha ↔ TNF-alpha while
       avoiding the false-positive risk of open-ended prefix matching.

Every match record carries a "match_method" field
("exact" | "canonical" | "similarity") for traceability.
"""

import csv
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Canonical normalisation helpers
# ---------------------------------------------------------------------------

# Map Unicode Greek letters *and* their common ASCII spellings to a single
# normalised ASCII token so that both sides of a comparison end up identical.
_GREEK = {
    # Unicode → ASCII
    "α": "alpha", "β": "beta",  "γ": "gamma", "δ": "delta",
    "ε": "epsilon","ζ": "zeta", "η": "eta",   "θ": "theta",
    "ι": "iota",  "κ": "kappa", "λ": "lambda","μ": "mu",
    "ν": "nu",    "ξ": "xi",    "ο": "omicron","π": "pi",
    "ρ": "rho",   "σ": "sigma", "τ": "tau",   "υ": "upsilon",
    "φ": "phi",   "χ": "chi",   "ψ": "psi",   "ω": "omega",
    # Uppercase variants
    "Α": "alpha", "Β": "beta",  "Γ": "gamma", "Δ": "delta",
    "Ε": "epsilon","Ζ": "zeta", "Η": "eta",   "Θ": "theta",
    "Ι": "iota",  "Κ": "kappa", "Λ": "lambda","Μ": "mu",
    "Ν": "nu",    "Ξ": "xi",    "Ο": "omicron","Π": "pi",
    "Ρ": "rho",   "Σ": "sigma", "Τ": "tau",   "Υ": "upsilon",
    "Φ": "phi",   "Χ": "chi",   "Ψ": "psi",   "Ω": "omega",
}

# Build a regex that matches any single Unicode Greek character.
_GREEK_RE = re.compile("|".join(re.escape(c) for c in _GREEK))

# Plural suffixes to strip (longest first so 'ies' beats 'es' etc.)
_PLURAL_SUFFIXES = ("ies", "ses", "es", "s")

# Minimum canonical-form length before similarity matching is attempted.
# Keeps very short abbreviations (e.g. "IL") from matching anything.
_SIM_MIN_LEN = 4

# Minimum SequenceMatcher ratio to accept a similarity match.
# 0.85 is tight enough to avoid cross-entity false positives while still
# catching common biomedical spelling variations (hyphens, Greek, plurals).
SIMILARITY_THRESHOLD = 0.85


def canonicalize(term: str) -> str:
    """
    Return the canonical form of *term* used for hash-based fuzzy lookup.

    Steps (applied in order):
      1. Replace Unicode Greek letters with their ASCII names.
      2. Lowercase everything.
      3. Remove all hyphens and whitespace.
      4. Strip a single trailing plural suffix.
    """
    # 1. Greek substitution
    t = _GREEK_RE.sub(lambda m: _GREEK[m.group()], term)
    # 2. Lowercase
    t = t.lower()
    # 3. Remove hyphens and whitespace
    t = re.sub(r"[-\s]", "", t)
    # 4. Strip plural suffix (only one pass so we don't over-strip)
    for suffix in _PLURAL_SUFFIXES:
        if t.endswith(suffix) and len(t) - len(suffix) >= _SIM_MIN_LEN:
            t = t[: -len(suffix)]
            break
    return t


def normalize(term: str) -> str:
    """
    Return a lightly normalised form of *term* for SequenceMatcher comparison.

    Unlike canonicalize(), separators are collapsed to a single space rather
    than removed entirely.  This preserves word-boundary information so that
    the sequence matcher can align sub-tokens correctly (e.g. "NF kappa B"
    aligns better against "NF kappaB" than "nfkappab" does against "nfkappab").

    Steps:
      1. Replace Unicode Greek letters with their ASCII names.
      2. Lowercase.
      3. Collapse runs of whitespace / hyphens / underscores / slashes → " ".
      4. Remove any remaining non-alphanumeric, non-space characters.
      5. Strip leading/trailing whitespace.
    """
    t = _GREEK_RE.sub(lambda m: _GREEK[m.group()], term)
    t = t.lower()
    t = re.sub(r"[\s\-_/]+", " ", t)
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Load mapping  →  {term: [{biokdeid, official_name, common_name, score}]}
#               →  {biokdeid: {official_name, common_name}}
#               →  {canonical_term: [entries]}   (tier-2 hash lookup)
#               →  {normalized_term: [entries]}  (tier-3 similarity lookup)
# ---------------------------------------------------------------------------

def load_term_mapping(path: str):
    term_map:  dict[str, list[dict]] = defaultdict(list)
    canon_map: dict[str, list[dict]] = defaultdict(list)
    norm_map:  dict[str, list[dict]] = defaultdict(list)
    bid_names: dict[str, dict]       = {}

    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            term = row["term"].strip()
            bid  = row["biokdeid"].strip()
            if not (term and bid):
                continue
            entry = {
                "biokdeid":      bid,
                "official_name": row.get("official_name", "").strip(),
                "common_name":   row.get("common_name",   "").strip(),
                "score":         float(row["score"]) if row.get("score") else 0.0,
            }
            term_map[term].append(entry)
            canon_map[canonicalize(term)].append(entry)
            norm_map[normalize(term)].append(entry)
            if bid not in bid_names:
                bid_names[bid] = {
                    "official_name": entry["official_name"],
                    "common_name":   entry["common_name"],
                }

    return dict(term_map), dict(canon_map), dict(norm_map), bid_names


# ---------------------------------------------------------------------------
# Three-tier term lookup
# Returns (entries, match_method) where match_method is one of:
#   "exact" | "canonical" | "similarity" | None (no match)
# ---------------------------------------------------------------------------

def lookup_term(
    term: str,
    term_map: dict,
    canon_map: dict,
    norm_map: dict,
) -> tuple[list[dict], str | None]:
    """
    Try to resolve *term* to a list of mapping entries.

    Tier 1 – exact match (unchanged behaviour).
    Tier 2 – canonical match: lowercase + remove separators + Greek + deplural.
              Fast O(1) hash lookup; handles the majority of fuzzy cases.
    Tier 3 – similarity match via SequenceMatcher on the normalised form
              (separators→space, Greek expanded, non-alphanum removed).
              Finds the single mapping key with the highest ratio; accepts it
              only when ratio >= SIMILARITY_THRESHOLD.  Conservative by design:
              one best hit rather than all hits above the threshold.
    """
    # Tier 1: exact
    if term in term_map:
        return term_map[term], "exact"

    # Tier 2: canonical (hash — O(1))
    c = canonicalize(term)
    if c in canon_map:
        return canon_map[c], "canonical"

    # Tier 3: similarity (linear scan over norm_map keys)
    n = normalize(term)
    if len(n) >= _SIM_MIN_LEN:
        best_ratio = 0.0
        best_key   = None
        for key in norm_map:
            ratio = SequenceMatcher(None, n, key).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_key   = key
        if best_ratio >= SIMILARITY_THRESHOLD and best_key is not None:
            return norm_map[best_key], "similarity"

    return [], None


# ---------------------------------------------------------------------------
# Load PubMed relations + build pair index
# pair_index: frozenset({bid_a, bid_b}) → [full_key, ...]
# ---------------------------------------------------------------------------

def load_pubmed_relations(path: str):
    print(f"  Loading {path} …", flush=True)
    with open(path, encoding="utf-8") as f:
        relations: dict = json.load(f)
    print(f"  {len(relations):,} keys. Building pair index …", flush=True)

    pair_index: dict[frozenset, list[str]] = defaultdict(list)
    for key in relations:
        parts = key.split(".")
        if len(parts) >= 2:
            pair_index[frozenset([parts[0], parts[1]])].append(key)

    print(f"  {len(pair_index):,} unique entity pairs indexed.", flush=True)
    return relations, pair_index


# ---------------------------------------------------------------------------
# Parse a relation key into its components
# ---------------------------------------------------------------------------

CORR_TYPE_LABEL = {"2": "positive", "0": "negative"}

# Incompatible (correlation_type, Relation_type) pairs:
# A positive iKraph correlation cannot be a Negative_regulation in GENIA
# and vice versa.  Other Relation_types (Regulation, Gene_expression,
# Binding, Transcription, …) are allowed with either.
_INCOMPATIBLE = {
    ("positive", "Negative_regulation"),
    ("negative", "Positive_regulation"),
}


def parse_key(key: str) -> dict:
    parts = key.split(".")
    ent1      = parts[0] if len(parts) > 0 else ""
    ent2      = parts[1] if len(parts) > 1 else ""
    corr_raw  = parts[2] if len(parts) > 2 else ""
    direction = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
    return {
        "ent1":               ent1,
        "ent2":               ent2,
        "corr_type_raw":      corr_raw,
        "correlation_type":   CORR_TYPE_LABEL.get(corr_raw, corr_raw),
        "relation_direction": direction,
    }


# ---------------------------------------------------------------------------
# Build one output record
# ---------------------------------------------------------------------------

def build_record(
    *,
    genia_row:          dict,
    rel_key:            str,
    relations:          dict,
    bid_names:          dict,
    cause_entry:        dict,
    theme_entry:        dict,
    cause_match_method: str,
    theme_match_method: str,
) -> dict:

    parsed    = parse_key(rel_key)
    ent1      = parsed["ent1"]
    ent2      = parsed["ent2"]
    direction = parsed["relation_direction"]
    corr_type = parsed["correlation_type"]

    ent1_common = bid_names.get(ent1, {}).get("common_name", ent1)
    ent2_common = bid_names.get(ent2, {}).get("common_name", ent2)

    # direction=12  →  ent1→ent2 ;  direction=21  →  ent2→ent1
    if direction == 21:
        label = f"{ent2_common}  --[{corr_type}]-->  {ent1_common}"
    else:
        label = f"{ent1_common}  --[{corr_type}]-->  {ent2_common}"

    # Look up article-specific probability and score from PubMed list
    article_id   = genia_row.get("Article_id", "").strip()
    ikraph_prob  = None
    ikraph_score = None
    for entry in relations.get(rel_key, []):
        if entry and str(entry[0]) == article_id:
            ikraph_prob  = entry[1] if len(entry) > 1 else None
            ikraph_score = entry[2] if len(entry) > 2 else None
            break

    match_score = min(cause_entry["score"], theme_entry["score"])

    return {
        "article_id":            article_id,
        "ikraph_relation_key":   rel_key,
        "ikraph_relation_label": label,
        "correlation_type":      corr_type,
        "relation_direction":    direction,
        "ikraph_probability":    ikraph_prob,
        "ikraph_score":          ikraph_score,
        "genia_cause_name":      genia_row.get("Cause",         "").strip(),
        "genia_theme_name":      genia_row.get("Theme",         "").strip(),
        "genia_relation_type":   genia_row.get("Relation_type", "").strip(),
        "genia_KT":              genia_row.get("KT",            "").strip(),
        "genia_polarity":        genia_row.get("Polarity",      "").strip(),
        "genia_CL":              genia_row.get("CL",            "").strip(),
        "genia_uncertainty":     genia_row.get("Uncertainty",   "").strip(),
        "factuality_label":      genia_row.get("Factuality",    "").strip(),
        "genia_trigger":         genia_row.get("Trigger",       "").strip(),
        "genia_cause_matched_to": {
            "biokdeid":      cause_entry["biokdeid"],
            "official_name": cause_entry["official_name"],
            "common_name":   cause_entry["common_name"],
        },
        "genia_theme_matched_to": {
            "biokdeid":      theme_entry["biokdeid"],
            "official_name": theme_entry["official_name"],
            "common_name":   theme_entry["common_name"],
        },
        "match_score":           match_score,
        # ── NEW: how each side was resolved ──────────────────────────────
        "cause_match_method":    cause_match_method,
        "theme_match_method":    theme_match_method,
        # ─────────────────────────────────────────────────────────────────
        "clue_xml":              genia_row.get("clue_xml",  "").strip(),
        "clue_text":             genia_row.get("clue_text", "").strip(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    GENIA_MAPPING_PATH    = "genia_mappings.csv"
    GENIA_RELATIONS_PATH  = "../results/genia_relations_all.csv"
    IKRAPH_RELATIONS_PATH = "../Aggregated_PubMedRelList.json"
    OUTPUT_PATH           = "matched_relations.json"

    print("[1/4] Loading term→biokdeid mapping …", flush=True)
    term_map, canon_map, norm_map, bid_names = load_term_mapping(GENIA_MAPPING_PATH)
    print(f"      {len(term_map):,} exact terms / "
          f"{len(canon_map):,} canonical keys / "
          f"{len(norm_map):,} normalised keys loaded.", flush=True)

    print("[2/4] Loading PubMed relations …", flush=True)
    relations, pair_index = load_pubmed_relations(IKRAPH_RELATIONS_PATH)

    print(f"[3/4] Processing {GENIA_RELATIONS_PATH} …", flush=True)

    output_records = []
    seen: set[tuple[str, str, str]] = set()   # (ikraph_relation_key, article_id, clue_text)
    stats = {
        "total":                  0,
        "no_theme_map":           0,
        "no_cause_map":           0,
        "no_pair_match":          0,
        "rows_matched":           0,
        "article_confirmed":      0,
        "duplicates_skipped":     0,
        "direction_incompatible": 0,
        # match-method counters
        "theme_exact":            0,
        "theme_canonical":        0,
        "theme_similarity":       0,
        "cause_exact":            0,
        "cause_canonical":        0,
        "cause_similarity":       0,
    }

    with open(GENIA_RELATIONS_PATH, newline="", encoding="utf-8") as f:
        total = sum(1 for _ in f) - 1  # minus header
        f.seek(0)
        
        for row in tqdm(csv.DictReader(f), total=total):
            stats["total"] += 1

            theme_term = (row.get("Theme") or "").strip()
            cause_term = (row.get("Cause") or "").strip()

            theme_entries, theme_method = lookup_term(
                theme_term, term_map, canon_map, norm_map
            )
            cause_entries, cause_method = lookup_term(
                cause_term, term_map, canon_map, norm_map
            )

            if not theme_entries:
                stats["no_theme_map"] += 1
                # print(f"  [no theme map] {theme_term!r}")
            else:
                stats[f"theme_{theme_method}"] += 1

            if not cause_entries:
                stats["no_cause_map"] += 1
                # print(f"  [no cause map] {cause_term!r}")
            else:
                stats[f"cause_{cause_method}"] += 1

            if not theme_entries or not cause_entries:
                continue

            matched_this_row = 0
            for t_entry in theme_entries:
                for c_entry in cause_entries:
                    pair = frozenset([t_entry["biokdeid"], c_entry["biokdeid"]])
                    for rel_key in pair_index.get(pair, []):
                        # --- Compatibility check ---
                        parsed = parse_key(rel_key)
                        genia_rel_type = (row.get("Relation_type") or "").strip()
                        if (parsed["correlation_type"], genia_rel_type) in _INCOMPATIBLE:
                            stats["direction_incompatible"] += 1
                            continue

                        matched_this_row += 1
                        record = build_record(
                            genia_row=row,
                            rel_key=rel_key,
                            relations=relations,
                            bid_names=bid_names,
                            cause_entry=c_entry,
                            theme_entry=t_entry,
                            cause_match_method=cause_method,
                            theme_match_method=theme_method,
                        )
                        if record["ikraph_probability"] is not None:
                            dedup_key = (
                                record["ikraph_relation_key"],
                                record["article_id"],
                                record["clue_text"],
                                record["factuality_label"],
                            )
                            if dedup_key in seen:
                                stats["duplicates_skipped"] += 1
                                continue
                            seen.add(dedup_key)
                            stats["article_confirmed"] += 1
                            output_records.append(record)

            if matched_this_row == 0:
                stats["no_pair_match"] += 1
            else:
                stats["rows_matched"] += 1

    # ------------------------------------------------------------------
    # Post-filter: drop any (article_id, relation_key) pair where the
    # records disagree on factuality_label — this indicates genuine
    # ambiguity.  Pairs with multiple records that all share the same
    # factuality_label are kept (the duplication is harmless).
    # ------------------------------------------------------------------
    pair_key = lambda r: (r["article_id"], r["ikraph_relation_key"])

    # Collect distinct factuality labels per pair
    pair_labels: dict[tuple, set[str]] = defaultdict(set)
    for r in output_records:
        pair_labels[pair_key(r)].add(r["factuality_label"])

    ambiguous_pairs = {k for k, labels in pair_labels.items() if len(labels) > 1}

    filtered_records = [r for r in output_records if pair_key(r) not in ambiguous_pairs]
    ambiguous_records = [r for r in output_records if pair_key(r) in ambiguous_pairs]
    n_ambiguous_records = len(ambiguous_records)

    print(f"[4/4] Writing {len(filtered_records):,} records to {OUTPUT_PATH} …", flush=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered_records, f, indent=2, ensure_ascii=False)

    if ambiguous_records:
        ambiguous_path = OUTPUT_PATH.replace(".json", "_ambiguous.json")
        with open(ambiguous_path, "w", encoding="utf-8") as f:
            json.dump(ambiguous_records, f, indent=2, ensure_ascii=False)
        print(f"      Ambiguous records written to {ambiguous_path}", flush=True)

    print(f"""
Done ✓  ({stats['total']:,} genia rows processed)
─────────────────────────────────────────────────────────────
  Theme term had no biokdeid mapping      : {stats['no_theme_map']:,}
    resolved by exact match               : {stats['theme_exact']:,}
    resolved by canonical match           : {stats['theme_canonical']:,}
    resolved by similarity match          : {stats['theme_similarity']:,}
  Cause term had no biokdeid mapping      : {stats['no_cause_map']:,}
    resolved by exact match               : {stats['cause_exact']:,}
    resolved by canonical match           : {stats['cause_canonical']:,}
    resolved by similarity match          : {stats['cause_similarity']:,}
  No relation key matched                 : {stats['no_pair_match']:,}
  Direction incompatible (skipped)        : {stats['direction_incompatible']:,}
  Genia rows with ≥1 key matched          : {stats['rows_matched']:,}
  Records before filtering                : {len(output_records):,}
    of which article id confirmed         : {stats['article_confirmed']:,}
    duplicates skipped                    : {stats['duplicates_skipped']:,}
  Factuality-conflicting pairs removed    : {len(ambiguous_pairs):,} pairs ({n_ambiguous_records:,} records)
  Final output records                    : {len(filtered_records):,}
  (similarity threshold used             : {SIMILARITY_THRESHOLD})
""")


if __name__ == "__main__":
    main()