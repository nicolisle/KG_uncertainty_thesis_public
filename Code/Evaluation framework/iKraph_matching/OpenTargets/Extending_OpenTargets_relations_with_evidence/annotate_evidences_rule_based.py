"""
annotate_evidences_rule_based_ner.py

Rule-based evidence sentence extractor for drug-disease relations,
enhanced with NER dictionary lookups.

For each relation the two BioKDE entity IDs are parsed from the
relation_key (ent1_id.ent2_id.corrType.corrDirection) and looked up in
NER_dict_cap_final.json.  Both the "official name" and "common name"
from the dictionary, plus the drug_name / disease_name already in the
relation record, are used as aliases when searching for entity mentions
in abstract sentences.

Output: the input JSON with each article entry extended by
  "evidence_sentences": [ {"sentence": "...", "match_type": "..."}, ... ]

  match_type is one of:
    "drug_and_disease"  – sentence contains both entities
    "drug_only"         – sentence contains only the drug/ent1
    "disease_only"      – sentence contains only the disease/ent2

  If the abstract is missing, the key is set to null.
  If the abstract exists but no sentence matches, the list is empty.

Usage:
    python annotate_evidences_rule_based_ner.py \
        --input   ikraph_drug_disease_opentargets_MAXPHASE(4_3_2).json \
        --abstracts pubmed_articles \
        --ner-dict NER_dict_cap_final.json \
        --output  ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_evidence.json

Optional flags:
    --fallback-single / --no-fallback-single
                        include single-entity sentences when no dual match
                        exists (default: on)
    --workers N         parallel worker threads (default: 4)
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# NER dictionary loader
# ---------------------------------------------------------------------------

def load_ner_index(ner_dict_path: Path) -> dict[str, dict]:
    """
    Load NER_dict_cap_final.json and return a dict keyed by biokdeid.

    Each value is the original entry dict, e.g.:
        {
            "type": "Chemical",
            "biokdeid": "50828",
            "official name": "Metoprolol",
            "common name": "metoprolol tartrate",
            ...
        }
    Entries without a "biokdeid" field are silently skipped.
    """
    with open(ner_dict_path, encoding="utf-8") as f:
        entries = json.load(f)

    index: dict[str, dict] = {}
    for entry in entries:
        bkid = entry.get("biokdeid")
        if bkid:
            index[str(bkid)] = entry

    print(f"  NER index loaded: {len(index):,} entries from {ner_dict_path.name}")
    return index


def ner_names_for_id(bkid: str, ner_index: dict[str, dict]) -> list[str]:
    """
    Return [official_name, common_name] for *bkid*, filtering out blanks.
    Returns an empty list when the ID is not in the index.
    """
    entry = ner_index.get(str(bkid))
    if entry is None:
        return []
    names = []
    for key in ("official name", "common name"):
        val = entry.get(key, "")
        if val and val.strip():
            names.append(val.strip())
    return names


def parse_biokde_ids(relation_key: str) -> tuple[str, str]:
    """
    Extract (ent1_biokdeid, ent2_biokdeid) from a relation_key of the form
    'ent1_id.ent2_id.corrType.corrDirection', e.g. '320982.21127.0.12'.
    Returns ('', '') on parse failure.
    """
    parts = relation_key.split(".")
    if len(parts) >= 2:
        return parts[0], parts[1]
    return "", ""


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Simple but robust: split on ". ", "? ", "! " while protecting common
# abbreviations (e.g., "et al.", "vs.", "Fig.", "Dr.", digit-dot-digit).
_ABBREV = re.compile(
    r"\b(?:et al|vs|e\.g|i\.e|Fig|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Vol|No|pp|approx|max|min|cf|al)\.",
    re.IGNORECASE,
)
_PROTECT = "<<<DOT>>>"


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences, returning a list of stripped strings."""
    # Protect known abbreviations
    protected = _ABBREV.sub(lambda m: m.group().replace(".", _PROTECT), text)
    # Protect decimal numbers (3.14 → 3<<<DOT>>>14)
    protected = re.sub(r"(\d)\.(\d)", rf"\1{_PROTECT}\2", protected)
    # Split
    raw = re.split(r"(?<=[.!?])\s+", protected)
    # Restore and clean
    sentences = [s.replace(_PROTECT, ".").strip() for s in raw if s.strip()]
    return sentences


# ---------------------------------------------------------------------------
# Entity matching helpers
# ---------------------------------------------------------------------------

def _make_pattern(name: str) -> re.Pattern:
    """Compile a case-insensitive whole-word regex for *name*."""
    escaped = re.escape(name.strip())
    # Allow word boundary at start/end; handle hyphenated forms loosely
    return re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.IGNORECASE)


def _surface_variants(name: str) -> list[str]:
    """
    Generate surface-form variants for a single name string:
      - the name itself
      - parenthetical-stripped form  ("Cardiomyopathy (CM)" → "Cardiomyopathy")
      - uppercase acronym from initial letters of capitalised words ("TC" for
        "Takotsubo Cardiomyopathy")
    """
    variants = [name]
    stripped = re.sub(r"\s*\(.*?\)", "", name).strip()
    if stripped and stripped != name:
        variants.append(stripped)
    words = [w for w in name.split() if w and w[0].isupper()]
    if len(words) >= 2:
        abbrev = "".join(w[0] for w in words)
        if len(abbrev) >= 2:
            variants.append(abbrev)
    return variants


def _all_aliases(names: list[str]) -> list[str]:
    """
    Given a list of raw name strings (e.g. from the NER dict plus the
    relation's drug_name / disease_name), return a deduplicated flat list
    of all surface variants, filtering out empty strings and single
    characters that would produce too many false positives.
    """
    seen: dict[str, None] = {}
    for name in names:
        if not name or not name.strip():
            continue
        for variant in _surface_variants(name.strip()):
            if len(variant) > 1:          # skip single-char variants
                seen[variant] = None
    return list(seen)


def entity_present(sentence: str, names: list[str]) -> bool:
    """
    Return True if any surface variant of any name in *names* appears
    in *sentence* (case-insensitive, whole-word match).
    """
    for alias in _all_aliases(names):
        if _make_pattern(alias).search(sentence):
            return True
    return False


# ---------------------------------------------------------------------------
# Abstract loader
# ---------------------------------------------------------------------------

_abstract_cache: dict[str, Optional[dict]] = {}


def load_abstract(abstracts_root: Path, pmid: str, pub_date: str) -> Optional[dict]:
    """
    Load abstract JSON using the publication date to build the path directly:
        {abstracts_root}/{year}/{month}/{pmid}.json

    Falls back to a full directory scan only when pub_date is missing/unparseable,
    so the common case is always a single O(1) path check.
    """
    if pmid in _abstract_cache:
        return _abstract_cache[pmid]

    path: Optional[Path] = None

    # --- Primary: use pub_date to construct path directly ---
    if pub_date:
        try:
            year, month, *_ = pub_date.split("-")
            candidate = Path(abstracts_root) / year / month / f"{pmid}.json"
            if candidate.exists():
                path = candidate
            else:
                print(f"  [WARN] Abstract not found at expected path: {candidate}")
        except (ValueError, AttributeError):
            print(f"  [WARN] Cannot parse date '{pub_date}' for article {pmid}")

    # --- Fallback: scan all year/month dirs (slow, only when date is missing) ---
    if path is None:
        abstracts_root_path = Path(abstracts_root)
        for year_dir in sorted(abstracts_root_path.iterdir()):
            if not year_dir.is_dir():
                continue
            for month_dir in sorted(year_dir.iterdir()):
                if not month_dir.is_dir():
                    continue
                candidate = month_dir / f"{pmid}.json"
                if candidate.exists():
                    path = candidate
                    break
            if path:
                break

    if path is None:
        _abstract_cache[pmid] = None
        return None

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [WARN] Could not read {path}: {e}")
        _abstract_cache[pmid] = None
        return None

    _abstract_cache[pmid] = data
    return data


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def extract_evidence(
    pmid: str,
    pub_date: str,
    drug_names: list[str],
    disease_names: list[str],
    abstracts_root: Path,
    fallback_single: bool = True,
) -> Optional[list[dict]]:
    """
    Returns a list of evidence dicts, or None if abstract unavailable.

    *drug_names* and *disease_names* are lists of all known name variants
    for each entity (from the NER dict + the relation record itself).

    Each returned dict:
        {
            "sentence":   "...",
            "match_type": "drug_and_disease" | "drug_only" | "disease_only"
        }
    """
    abstract_data = load_abstract(abstracts_root, pmid, pub_date)
    if abstract_data is None:
        return None

    text_parts = []
    title    = abstract_data.get("title", "")
    abstract = abstract_data.get("abstract", "")
    if title:
        text_parts.append(title)
    if abstract:
        text_parts.append(abstract)
    full_text = " ".join(text_parts)

    if not full_text.strip():
        return []

    sentences = split_sentences(full_text)

    dual_matches = []
    drug_only    = []
    disease_only = []

    for sent in sentences:
        has_drug    = entity_present(sent, drug_names)
        has_disease = entity_present(sent, disease_names)
        if has_drug and has_disease:
            dual_matches.append({"sentence": sent, "match_type": "drug_and_disease"})
        elif has_drug:
            drug_only.append({"sentence": sent, "match_type": "drug_only"})
        elif has_disease:
            disease_only.append({"sentence": sent, "match_type": "disease_only"})

    if dual_matches:
        return dual_matches

    if fallback_single:
        return drug_only + disease_only

    return []


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_relation(
    relation: dict,
    abstracts_root: Path,
    fallback_single: bool,
    ner_index: dict[str, dict],
) -> dict:
    # ent1 = drug, ent2 = disease — positional convention in the relation_key
    ent1_id, ent2_id = parse_biokde_ids(relation.get("relation_key", ""))

    drug_names    = list(dict.fromkeys([relation["drug_name"]]    + ner_names_for_id(ent1_id, ner_index)))
    disease_names = list(dict.fromkeys([relation["disease_name"]] + ner_names_for_id(ent2_id, ner_index)))

    articles = relation.get("articles", [])

    updated_articles = []
    for article in articles:
        pmid     = str(article["article_id"])
        pub_date = article.get("publication_date", "")
        evidence = extract_evidence(
            pmid, pub_date,
            drug_names, disease_names,
            abstracts_root, fallback_single,
        )
        updated = dict(article)
        updated["evidence_sentences"] = evidence  # None = abstract not found
        updated_articles.append(updated)

    updated_relation = dict(relation)
    updated_relation["articles"] = updated_articles
    # Store the resolved aliases so results are inspectable
    updated_relation["_ner_drug_names"]    = drug_names
    updated_relation["_ner_disease_names"] = disease_names
    return updated_relation


def main():
    
    parser = argparse.ArgumentParser(description="Extract evidence sentences for drug-disease relations.")
    OPEN_TARGETS_RELATIONS_PATH = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\FINAL_relation_matchings_found\\iKraph-OpenTargets\\ikraph_drug_disease_opentargets_MAXPHASE(4_3_2).json"
    ABSTRACTS_ROOT_PATH = "C:\\Master_thesis\\ikraph_feature_engineering\\ikraph_feature_engineering\\data\\pubmed_articles"
    NER_DICT_PATH = "NER_ID_dict_cap_final.json"
    OUTPUT_PATH = "./results/ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_evidence.json"

    workers = 4

    input_path    = OPEN_TARGETS_RELATIONS_PATH
    abstracts_root = Path(ABSTRACTS_ROOT_PATH)
    ner_dict_path  = Path(NER_DICT_PATH)
    output_path    = Path(OUTPUT_PATH)

    print(f"Loading {input_path} …")
    with open(input_path, encoding="utf-8") as f:
        relations = json.load(f)

    print(f"Loading NER dictionary from {ner_dict_path} …")
    ner_index = load_ner_index(ner_dict_path)

    total = len(relations)
    print(f"Processing {total} relations with {workers} worker(s) …")

    results = [None] * total
    completed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {
            pool.submit(process_relation, rel, abstracts_root, False, ner_index): i
            for i, rel in enumerate(relations)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                print(f"  WARNING: relation index {idx} failed: {exc}", file=sys.stderr)
                results[idx] = relations[idx]  # keep original on error
            completed += 1
            if completed % 500 == 0 or completed == total:
                print(f"  {completed}/{total} relations processed …")

    print(f"Writing output to {output_path} …")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Summary stats
    total_articles = sum(len(r.get("articles", [])) for r in results)
    articles_with_abstracts = sum(
        1
        for r in results
        for a in r.get("articles", [])
        if a.get("evidence_sentences") is not None
    )
    articles_with_dual = sum(
        1
        for r in results
        for a in r.get("articles", [])
        if any(e["match_type"] == "drug_and_disease"
               for e in (a.get("evidence_sentences") or []))
    )
    articles_no_match = sum(
        1
        for r in results
        for a in r.get("articles", [])
        if a.get("evidence_sentences") == []
    )

    print("\n=== Summary ===")
    print(f"  Relations processed  : {total}")
    print(f"  Total articles       : {total_articles}")
    print(f"  Abstracts found      : {articles_with_abstracts}")
    print(f"  Abstracts missing    : {total_articles - articles_with_abstracts}")
    print(f"  Dual-entity matches  : {articles_with_dual}")
    print(f"  No match found       : {articles_no_match}")
    print("Done.")


if __name__ == "__main__":
    main()