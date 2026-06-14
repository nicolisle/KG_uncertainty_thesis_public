"""
find_matches_factuality.py
--------------------------
For each row in factuality_relations.csv, finds matching relation keys in
Aggregated_PubMedRelList.json via biokdeid mappings and emits a
structured JSON record for every confirmed match.

Relation key format:  ent1_bid.ent2_bid.corrType.corrDirection
  corrType  : 2 → positive,  0 → negative
  corrDirection : 12 (ent1→ent2)  or  21 (ent2→ent1)

Compatibility check
-------------------
The iKraph correlation_type (positive/negative) must not contradict the
Factuality Relation_type:

  iKraph positive  ✗  TREATS, INHIBITS, PREVENTS, DISRUPTS
  iKraph negative  ✗  CAUSES, PREDISPOSES, ASSOCIATED_WITH, STIMULATES,
                      PRODUCES, CONVERTS_TO, COMPLICATES, AUGMENTS

Neutral Relation_types (COEXISTS_WITH, AFFECTS, INTERACTS_WITH, etc.)
are allowed with either polarity.

Lexical matching
----------------
Term lookup proceeds in three tiers, stopping at the first hit:
  1. Exact match
  2. Canonical match (lowercase, remove separators, Greek→ASCII, deplural)
  3. Similarity match (SequenceMatcher ≥ 0.85)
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

_GREEK = {
    "α": "alpha", "β": "beta",  "γ": "gamma", "δ": "delta",
    "ε": "epsilon","ζ": "zeta", "η": "eta",   "θ": "theta",
    "ι": "iota",  "κ": "kappa", "λ": "lambda","μ": "mu",
    "ν": "nu",    "ξ": "xi",    "ο": "omicron","π": "pi",
    "ρ": "rho",   "σ": "sigma", "τ": "tau",   "υ": "upsilon",
    "φ": "phi",   "χ": "chi",   "ψ": "psi",   "ω": "omega",
    "Α": "alpha", "Β": "beta",  "Γ": "gamma", "Δ": "delta",
    "Ε": "epsilon","Ζ": "zeta", "Η": "eta",   "Θ": "theta",
    "Ι": "iota",  "Κ": "kappa", "Λ": "lambda","Μ": "mu",
    "Ν": "nu",    "Ξ": "xi",    "Ο": "omicron","Π": "pi",
    "Ρ": "rho",   "Σ": "sigma", "Τ": "tau",   "Υ": "upsilon",
    "Φ": "phi",   "Χ": "chi",   "Ψ": "psi",   "Ω": "omega",
}

_GREEK_RE = re.compile("|".join(re.escape(c) for c in _GREEK))

_PLURAL_SUFFIXES = ("ies", "ses", "es", "s")
_SIM_MIN_LEN = 4
SIMILARITY_THRESHOLD = 0.85


def canonicalize(term: str) -> str:
    t = _GREEK_RE.sub(lambda m: _GREEK[m.group()], term)
    t = t.lower()
    t = re.sub(r"[-\s]", "", t)
    for suffix in _PLURAL_SUFFIXES:
        if t.endswith(suffix) and len(t) - len(suffix) >= _SIM_MIN_LEN:
            t = t[: -len(suffix)]
            break
    return t


def normalize(term: str) -> str:
    t = _GREEK_RE.sub(lambda m: _GREEK[m.group()], term)
    t = t.lower()
    t = re.sub(r"[\s\-_/]+", " ", t)
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Load mapping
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
# ---------------------------------------------------------------------------

def lookup_term(
    term: str,
    term_map: dict,
    canon_map: dict,
    norm_map: dict,
) -> tuple[list[dict], str | None]:
    # Tier 1: exact
    if term in term_map:
        return term_map[term], "exact"

    # Tier 2: canonical
    c = canonicalize(term)
    if c in canon_map:
        return canon_map[c], "canonical"

    # Tier 3: similarity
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
# Relation key parsing
# ---------------------------------------------------------------------------

CORR_TYPE_LABEL = {"2": "positive", "0": "negative"}

# Factuality relation type → polarity categories
FACTUALITY_NEGATIVE = {'TREATS', 'INHIBITS', 'PREVENTS', 'DISRUPTS'}
FACTUALITY_POSITIVE = {'CAUSES', 'PREDISPOSES', 'ASSOCIATED_WITH', 'STIMULATES',
                       'PRODUCES', 'CONVERTS_TO', 'COMPLICATES', 'AUGMENTS'}
FACTUALITY_NEUTRAL  = {'COEXISTS_WITH', 'AFFECTS', 'PART_OF', 'ISA',
                       'LOCATION_OF', 'OCCURS_IN', 'PRECEDES', 'DIAGNOSES',
                       'INTERACTS_WITH', 'METHOD_OF', 'USES', 'PROCESS_OF'}

# Build incompatible pairs:
#   iKraph positive + Factuality negative relation → incompatible
#   iKraph negative + Factuality positive relation → incompatible
_INCOMPATIBLE: set[tuple[str, str]] = set()
for _rel in FACTUALITY_NEGATIVE:
    _INCOMPATIBLE.add(("positive", _rel))
for _rel in FACTUALITY_POSITIVE:
    _INCOMPATIBLE.add(("negative", _rel))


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
    fact_row:              dict,
    rel_key:               str,
    relations:             dict,
    bid_names:             dict,
    subject_entry:         dict,
    object_entry:          dict,
    subject_match_method:  str,
    object_match_method:   str,
) -> dict:

    parsed    = parse_key(rel_key)
    ent1      = parsed["ent1"]
    ent2      = parsed["ent2"]
    direction = parsed["relation_direction"]
    corr_type = parsed["correlation_type"]

    ent1_common = bid_names.get(ent1, {}).get("common_name", ent1)
    ent2_common = bid_names.get(ent2, {}).get("common_name", ent2)

    if direction == 21:
        label = f"{ent2_common}  --[{corr_type}]-->  {ent1_common}"
    else:
        label = f"{ent1_common}  --[{corr_type}]-->  {ent2_common}"

    # Look up article-specific probability and score from PubMed list
    article_id   = fact_row.get("Article_id", "").strip()
    ikraph_prob  = None
    ikraph_score = None
    for entry in relations.get(rel_key, []):
        if entry and str(entry[0]) == article_id:
            ikraph_prob  = entry[1] if len(entry) > 1 else None
            ikraph_score = entry[2] if len(entry) > 2 else None
            break

    match_score = min(subject_entry["score"], object_entry["score"])

    return {
        "article_id":              article_id,
        "ikraph_relation_key":     rel_key,
        "ikraph_relation_label":   label,
        "correlation_type":        corr_type,
        "relation_direction":      direction,
        "ikraph_probability":      ikraph_prob,
        "ikraph_score":            ikraph_score,
        # Factuality relation info
        "fact_subject_name":       fact_row.get("Subject_text",     "").strip(),
        "fact_subject_type":       fact_row.get("Subject_type",     "").strip(),
        "fact_object_name":        fact_row.get("Object_text",      "").strip(),
        "fact_object_type":        fact_row.get("Object_type",      "").strip(),
        "fact_relation_type":      fact_row.get("Relation_type",    "").strip(),
        "fact_correlation_type":   fact_row.get("Correlation_type", "").strip(),
        "fact_trigger_text":       fact_row.get("Trigger_text",     "").strip(),
        "fact_trigger_type":       fact_row.get("Trigger_type",     "").strip(),
        "fact_event_id":           fact_row.get("Event_id",         "").strip(),
        "factuality_label":        fact_row.get("Factuality",       "").strip(),
        # Entity matching details
        "subject_matched_to": {
            "biokdeid":      subject_entry["biokdeid"],
            "official_name": subject_entry["official_name"],
            "common_name":   subject_entry["common_name"],
        },
        "object_matched_to": {
            "biokdeid":      object_entry["biokdeid"],
            "official_name": object_entry["official_name"],
            "common_name":   object_entry["common_name"],
        },
        "match_score":             match_score,
        "subject_match_method":    subject_match_method,
        "object_match_method":     object_match_method,
        "evidence_sentence":       fact_row.get("Evidence_sentence", "").strip(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    MAPPING_PATH          = "factuality_mappings.csv"
    RELATIONS_PATH        = "../results/factuality_relations_all.csv"
    IKRAPH_RELATIONS_PATH = "../Aggregated_PubMedRelList.json"
    OUTPUT_PATH           = "matched_relations_factuality.json"

    print("[1/4] Loading term→biokdeid mapping …", flush=True)
    term_map, canon_map, norm_map, bid_names = load_term_mapping(MAPPING_PATH)
    print(f"      {len(term_map):,} exact terms / "
          f"{len(canon_map):,} canonical keys / "
          f"{len(norm_map):,} normalised keys loaded.", flush=True)

    print("[2/4] Loading PubMed relations …", flush=True)
    relations, pair_index = load_pubmed_relations(IKRAPH_RELATIONS_PATH)

    print(f"[3/4] Processing {RELATIONS_PATH} …", flush=True)

    output_records = []
    seen: set[tuple] = set()
    stats = {
        "total":                  0,
        "no_subject_map":         0,
        "no_object_map":          0,
        "no_pair_match":          0,
        "rows_matched":           0,
        "article_confirmed":      0,
        "duplicates_skipped":     0,
        "direction_incompatible": 0,
        # match-method counters
        "subject_exact":          0,
        "subject_canonical":      0,
        "subject_similarity":     0,
        "object_exact":           0,
        "object_canonical":       0,
        "object_similarity":      0,
    }

    with open(RELATIONS_PATH, newline="", encoding="utf-8") as f:
        total = sum(1 for _ in f) - 1
        f.seek(0)

        for row in tqdm(csv.DictReader(f), total=total):
            stats["total"] += 1

            subj_term = (row.get("Subject_text") or "").strip()
            obj_term  = (row.get("Object_text")  or "").strip()

            subj_entries, subj_method = lookup_term(
                subj_term, term_map, canon_map, norm_map
            )
            obj_entries, obj_method = lookup_term(
                obj_term, term_map, canon_map, norm_map
            )

            if not subj_entries:
                stats["no_subject_map"] += 1
            else:
                stats[f"subject_{subj_method}"] += 1

            if not obj_entries:
                stats["no_object_map"] += 1
            else:
                stats[f"object_{obj_method}"] += 1

            if not subj_entries or not obj_entries:
                continue

            matched_this_row = 0
            for s_entry in subj_entries:
                for o_entry in obj_entries:
                    pair = frozenset([s_entry["biokdeid"], o_entry["biokdeid"]])
                    for rel_key in pair_index.get(pair, []):
                        # --- Compatibility check ---
                        parsed = parse_key(rel_key)
                        fact_rel_type = (row.get("Relation_type") or "").strip()
                        if (parsed["correlation_type"], fact_rel_type) in _INCOMPATIBLE:
                            stats["direction_incompatible"] += 1
                            continue

                        matched_this_row += 1
                        record = build_record(
                            fact_row=row,
                            rel_key=rel_key,
                            relations=relations,
                            bid_names=bid_names,
                            subject_entry=s_entry,
                            object_entry=o_entry,
                            subject_match_method=subj_method,
                            object_match_method=obj_method,
                        )
                        if record["ikraph_probability"] is not None:
                            dedup_key = (
                                record["ikraph_relation_key"],
                                record["article_id"],
                                record["evidence_sentence"],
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
    # Post-filter: drop (article_id, relation_key) pairs where
    # factuality_label disagrees
    # ------------------------------------------------------------------
    pair_key = lambda r: (r["article_id"], r["ikraph_relation_key"])

    pair_labels: dict[tuple, set[str]] = defaultdict(set)
    for r in output_records:
        pair_labels[pair_key(r)].add(r["factuality_label"])

    ambiguous_pairs = {k for k, labels in pair_labels.items() if len(labels) > 1}

    filtered_records  = [r for r in output_records if pair_key(r) not in ambiguous_pairs]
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
Done ✓  ({stats['total']:,} factuality rows processed)
─────────────────────────────────────────────────────────────
  Subject term had no biokdeid mapping    : {stats['no_subject_map']:,}
    resolved by exact match               : {stats['subject_exact']:,}
    resolved by canonical match           : {stats['subject_canonical']:,}
    resolved by similarity match          : {stats['subject_similarity']:,}
  Object term had no biokdeid mapping     : {stats['no_object_map']:,}
    resolved by exact match               : {stats['object_exact']:,}
    resolved by canonical match           : {stats['object_canonical']:,}
    resolved by similarity match          : {stats['object_similarity']:,}
  No relation key matched                 : {stats['no_pair_match']:,}
  Direction incompatible (skipped)        : {stats['direction_incompatible']:,}
  Rows with ≥1 key matched               : {stats['rows_matched']:,}
  Records before filtering                : {len(output_records):,}
    of which article id confirmed         : {stats['article_confirmed']:,}
    duplicates skipped                    : {stats['duplicates_skipped']:,}
  Factuality-conflicting pairs removed    : {len(ambiguous_pairs):,} pairs ({n_ambiguous_records:,} records)
  Final output records                    : {len(filtered_records):,}
  (similarity threshold used             : {SIMILARITY_THRESHOLD})
""")


if __name__ == "__main__":
    main()