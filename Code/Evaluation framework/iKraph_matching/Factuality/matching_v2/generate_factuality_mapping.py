"""
generate_factuality_mapping.py
-------------------------------
Collects all unique Subject/Object terms from a Factuality relations CSV
and maps each one to matching biokdeids from NER_ID_dict_cap_final.json
using lexical matching and (optionally) UMLS CUI resolution.

Output: a CSV mapping file with one row per (term, match):
    term | biokdeid | official_name | common_name | score | match_method

Matching stages (in order)
--------------------------
  Stage 0  — Exact lexical match on expanded aliases         → score 1.0
  Stage 0.5— UMLS CUI match (only if Stage 0 found nothing)  → score 1.0
             Both the GENIA term and each NER entry are resolved to UMLS CUIs.
             If a CUI matches, the pair is accepted.
  Stage 1  — Jaccard on token sets (always runs after 0/0.5)  → score ≥ threshold
  Stage 2  — SequenceMatcher fallback (only if 0+0.5+1 found nothing)

Improvements over v1
---------------------
* Slash splitting, Unicode→ASCII, parenthesis removal, hyphen normalisation,
  plural stripping, camelCase splitting, noise-word stripping (query-side only),
  space-collapsed variants.
* UMLS CUI matching — maps both GENIA terms and iKraph entries to UMLS concepts
  via the UMLS API (with aggressive caching).  Catches synonyms that share no
  surface tokens (e.g. "cardiac failure" ↔ "Heart Failure" → both C0018801).

Performance optimisations
--------------------------
* Precomputed CUI index at startup (CUI → entry indices).
* Precomputed alias expansions and token sets per entry.
* Pre-filtered fuzzy fallback.
"""

import csv
import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from tqdm import tqdm

# Optional UMLS support
try:
    from umls_mapping import UMLSSession, cui_match_score, cui_match_score_by_id
    _UMLS_AVAILABLE = True
except ImportError:
    _UMLS_AVAILABLE = False
    UMLSSession = None

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
USE_UMLS = True and _UMLS_AVAILABLE
CACHE_SAVE_INTERVAL = 50  # save UMLS cache every N terms

# ---------------------------------------------------------------------------
# Unicode / text normalisation
# ---------------------------------------------------------------------------

_GREEK = {
    "α": "alpha", "β": "beta",  "γ": "gamma", "δ": "delta",
    "ε": "epsilon", "ζ": "zeta", "η": "eta",   "θ": "theta",
    "ι": "iota",  "κ": "kappa", "λ": "lambda", "μ": "mu",
    "ν": "nu",    "ξ": "xi",    "ο": "omicron","π": "pi",
    "ρ": "rho",   "σ": "sigma", "τ": "tau",    "υ": "upsilon",
    "φ": "phi",   "χ": "chi",   "ψ": "psi",    "ω": "omega",
    "ɑ": "alpha", "ɛ": "epsilon", "ɣ": "gamma", "ɸ": "phi",
    "Α": "alpha", "Β": "beta",  "Γ": "gamma", "Δ": "delta",
    "Ε": "epsilon","Ζ": "zeta","Η": "eta",    "Θ": "theta",
    "Ι": "iota",  "Κ": "kappa","Λ": "lambda", "Μ": "mu",
    "Ν": "nu",    "Ξ": "xi",   "Ο": "omicron","Π": "pi",
    "Ρ": "rho",   "Σ": "sigma","Τ": "tau",    "Υ": "upsilon",
    "Φ": "phi",   "Χ": "chi",  "Ψ": "psi",    "Ω": "omega",
}

def _replace_greek(text: str) -> str:
    return "".join(_GREEK.get(ch, ch) for ch in text)


def _strip_parens(text: str) -> str:
    return re.sub(r"[()]", "", text)


_NOISE_WORDS = frozenset({
    "disease", "diseases", "infection", "infections",
    "gene", "genes", "protein", "proteins",
})


def _camel_split(text: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return text


def _collapse_spaces(norm: str) -> str:
    return norm.replace(" ", "")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise_full(text: str) -> str:
    text = _replace_greek(text)
    text = _strip_parens(text)
    return normalise(text)


def tokenise(text: str) -> frozenset:
    return frozenset(normalise_full(text).split())


# ---------------------------------------------------------------------------
# Alias expansion
# ---------------------------------------------------------------------------

def _hyphen_variants(norm: str) -> list[str]:
    tokens = norm.split()
    variants = {norm}
    merged_parts = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and re.fullmatch(r"\d+", tokens[i + 1]):
            merged_parts.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            merged_parts.append(tokens[i])
            i += 1
    merged = " ".join(merged_parts)
    if merged != norm:
        variants.add(merged)
    return list(variants)


def _plural_variants(norm: str) -> list[str]:
    tokens = norm.split()
    if not tokens:
        return [norm]
    last = tokens[-1]
    variants = [norm]
    if last.endswith("s") and len(last) > 2:
        singular = " ".join(tokens[:-1] + [last[:-1]])
        variants.append(singular)
    return variants


def expand_term(raw: str, *, strip_noise: bool = True) -> list[str]:
    """
    Return a deduplicated list of normalised alias strings for a raw term.
    strip_noise=True for queries, False for dictionary entries.
    """
    slash_parts = [p.strip() for p in raw.split("/") if p.strip()]
    all_norms: set[str] = set()

    for part in slash_parts:
        base  = normalise_full(part)
        camel = normalise_full(_camel_split(part))

        for form in {base, camel}:
            if not form:
                continue

            forms = {form}
            if strip_noise:
                tokens = form.split()
                cleaned = " ".join(t for t in tokens if t not in _NOISE_WORDS)
                if cleaned and cleaned != form:
                    forms.add(cleaned)

            for f in forms:
                if not f:
                    continue
                for hv in _hyphen_variants(f):
                    for pv in _plural_variants(hv):
                        all_norms.add(pv)
                        collapsed = _collapse_spaces(pv)
                        if collapsed != pv:
                            all_norms.add(collapsed)

    return [n for n in all_norms if n]


# ---------------------------------------------------------------------------
# Fuzzy (SequenceMatcher) helpers
# ---------------------------------------------------------------------------

def _sm_normalise(text: str) -> str:
    text = _replace_greek(text)
    text = _strip_parens(text)
    text = text.lower()
    text = re.sub(r"[\s\-_/]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return text.strip()


def _best_sm_score(query_norm: str, entry_norms: list[str]) -> float:
    if not entry_norms:
        return 0.0
    return max(
        SequenceMatcher(None, query_norm, en).ratio()
        for en in entry_norms
        if en
    )


# ---------------------------------------------------------------------------
# UMLS CUI index builder
# ---------------------------------------------------------------------------

def build_cui_index(entries: list, umls_session) -> dict[str, set[int]]:
    """
    Build a CUI → {entry indices} mapping from the NER dictionary.

    Uses the UMLS **cache only** — no API calls.  This makes the index
    build near-instant regardless of dictionary size.  Entries whose CUIs
    aren't cached simply won't appear in the index (they'll still be
    reachable via lexical matching).

    Cache keys checked per entry:
      1. "srcid:{SAB}:{CODE}"              — from external_id (MESH, NCBI, …)
      2. "name:{official_name}:{type}"     — official name
      3. "name:{common_name}:{type}"       — common name (if different)
    """
    cui_index: dict[str, set[int]] = defaultdict(set)
    cache    = umls_session._cache
    resolved = 0
    total    = 0

    # Reuse the session's external-ID parser to build srcid cache keys
    _parse_ext = umls_session._parse_external_id

    for idx, entry in enumerate(entries):
        entry_type  = entry.get("type", "")
        external_id = entry.get("id", "NA")
        off_name    = (entry.get("official name") or "").strip()
        com_name    = (entry.get("common name") or "").strip()

        if (not off_name or off_name.upper() == "NA") and \
           (not com_name or com_name.upper() == "NA"):
            continue

        total += 1
        cuis_found: set[str] = set()

        # 1. Source ID cache lookup
        parsed = _parse_ext(external_id)
        if parsed:
            sab, code = parsed
            cache_key = f"srcid:{sab}:{code}"
            cui = cache.get(cache_key)
            if cui:
                cuis_found.add(cui)

        # 2. Official name cache lookup
        if off_name and off_name.upper() != "NA":
            cache_key = f"name:{off_name.lower()}:{entry_type}"
            cui = cache.get(cache_key)
            if cui:
                cuis_found.add(cui)

        # 3. Common name cache lookup (only if different)
        if com_name and com_name.upper() != "NA" and com_name != off_name:
            cache_key = f"name:{com_name.lower()}:{entry_type}"
            cui = cache.get(cache_key)
            if cui:
                cuis_found.add(cui)

        if cuis_found:
            resolved += 1
            for c in cuis_found:
                cui_index[c].add(idx)

    print(f"      UMLS (cache-only): {resolved:,}/{total:,} entries resolved, "
          f"{len(cui_index):,} unique CUIs indexed.")
    return dict(cui_index)


# ---------------------------------------------------------------------------
# Lexical index builder
# ---------------------------------------------------------------------------

def build_index(dict_path: str):
    with open(dict_path, encoding="utf-8") as f:
        entries = json.load(f)

    exact_index: dict[str, list[int]] = defaultdict(list)
    token_index: dict[str, set[int]]  = defaultdict(set)

    entry_alias_tokensets: dict[int, list[frozenset]] = {}
    fuzzy_names: dict[int, list[str]] = {}

    for idx, entry in enumerate(entries):
        raw_names = []
        aliases = []
        for field in ("official name", "common name"):
            val = (entry.get(field) or "").strip()
            if not val or val.upper() == "NA":
                continue
            raw_names.append(val)
            expanded = expand_term(val, strip_noise=False)
            aliases.extend(expanded)
            for norm in expanded:
                exact_index[norm].append(idx)
                for tok in norm.split():
                    token_index[tok].add(idx)

        if aliases:
            entry_alias_tokensets[idx] = [frozenset(a.split()) for a in aliases]
        if raw_names:
            fuzzy_names[idx] = [_sm_normalise(n) for n in raw_names]

    return entries, exact_index, token_index, entry_alias_tokensets, fuzzy_names


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------

def find_matches(term: str,
                 entries: list,
                 exact_index: dict,
                 token_index: dict,
                 entry_alias_tokensets: dict,
                 fuzzy_names: dict,
                 threshold: float,
                 fuzzy_threshold: float = 0.93,
                 *,
                 umls_session=None,
                 cui_index: dict | None = None,
                 ) -> list[tuple]:
    """
    Four-stage matching.

    Stage 0   — Exact lexical match on expanded aliases → score 1.0
    Stage 0.5 — UMLS CUI match (only when Stage 0 found nothing) → score 1.0
    Stage 1   — Jaccard on token sets → score ≥ threshold
    Stage 2   — SequenceMatcher fallback (only when 0+0.5+1 found nothing)

    Returns list of (biokdeid, official_name, common_name, score, match_method).
    """
    query_aliases = expand_term(term)
    if not query_aliases:
        return []

    query_tokensets = [frozenset(a.split()) for a in query_aliases]
    query_all_tokens = frozenset().union(*query_tokensets)

    # ------------------------------------------------------------------
    # Stage 0: Collect exact hits (seeded at score 1.0)
    # ------------------------------------------------------------------
    exact_hits: set[int] = set()
    for alias in query_aliases:
        if alias in exact_index:
            exact_hits.update(exact_index[alias])

    # Track match method per entry index
    match_methods: dict[int, str] = {idx: "exact" for idx in exact_hits}

    # ------------------------------------------------------------------
    # Stage 0.5: UMLS CUI match (only when no exact lexical match)
    # ------------------------------------------------------------------
    umls_hits: set[int] = set()
    if not exact_hits and umls_session is not None and cui_index:
        term_cui = umls_session.best_cui_for_text(term)
        if term_cui and term_cui in cui_index:
            umls_hits = set(cui_index[term_cui])
            for idx in umls_hits:
                match_methods[idx] = "umls"

    # ------------------------------------------------------------------
    # Stage 1: Jaccard — runs for all token-overlap candidates not already
    # matched by exact or UMLS
    # ------------------------------------------------------------------
    candidates: set[int] = set()
    for tok in query_all_tokens:
        candidates |= token_index.get(tok, set())

    already_matched = exact_hits | umls_hits
    scored: dict[int, float] = {idx: 1.0 for idx in already_matched}

    for idx in candidates:
        if idx in already_matched:
            continue
        ea_tokensets = entry_alias_tokensets.get(idx)
        if not ea_tokensets:
            continue

        best = 0.0
        for qa_tokens in query_tokensets:
            if not qa_tokens:
                continue
            for ea_tokens in ea_tokensets:
                if not ea_tokens:
                    continue
                inter = len(qa_tokens & ea_tokens)
                if inter == 0:
                    continue
                j = inter / len(qa_tokens | ea_tokens)
                if j > best:
                    best = j
                    if best >= 1.0:
                        break
            if best >= 1.0:
                break

        if best >= threshold:
            scored[idx] = best
            if idx not in match_methods:
                match_methods[idx] = "jaccard"

    # ------------------------------------------------------------------
    # Stage 2: SequenceMatcher fallback (only if nothing found so far)
    # ------------------------------------------------------------------
    if not scored:
        fuzzy_candidates: set[int] = set()
        for tok in query_all_tokens:
            fuzzy_candidates |= token_index.get(tok, set())

        query_sm = _sm_normalise(term)
        for idx in fuzzy_candidates:
            names = fuzzy_names.get(idx)
            if not names:
                continue
            sm_score = _best_sm_score(query_sm, names)
            if sm_score >= fuzzy_threshold:
                scored[idx] = sm_score
                if idx not in match_methods:
                    match_methods[idx] = "fuzzy"

    if not scored:
        return []

    # De-duplicate by biokdeid, keep highest score
    best_per_bid: dict[str, tuple] = {}
    for idx, score in scored.items():
        entry    = entries[idx]
        bid      = (entry.get("biokdeid") or "").strip()
        off_name = (entry.get("official name") or "").strip()
        com_name = (entry.get("common name")   or "").strip()
        if not bid:
            continue
        if bid not in best_per_bid or score > best_per_bid[bid][3]:
            method = match_methods.get(idx, "unknown")
            best_per_bid[bid] = (bid, off_name, com_name, score, method)

    return sorted(best_per_bid.values(), key=lambda x: (-x[3], x[0]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    CSV_PATH        = "../results/factuality_relations_all.csv"
    NER_PATH        = "../NER_ID_dict_cap_final.json"
    THRESHOLD       = 0.7
    FUZZY_THRESHOLD = 0.93
    OUT_PATH        = "factuality_mappings.csv"

    # ── UMLS session ─────────────────────────────────────────────
    umls_session = None
    cui_index    = None
    if USE_UMLS:
        print("[0/4] Initialising UMLS session…", flush=True)
        umls_session = UMLSSession()
        print(f"      UMLS cache loaded: {umls_session.cache_size:,} entries.", flush=True)
    else:
        print("UMLS disabled — using lexical matching only.", flush=True)

    print("[1/4] Building lexical index…", flush=True)
    entries, exact_index, token_index, entry_alias_tokensets, fuzzy_names = build_index(NER_PATH)
    print(f"      {len(entries):,} entries indexed.", flush=True)

    if USE_UMLS and umls_session:
        print("[2/4] Building UMLS CUI index…", flush=True)
        cui_index = build_cui_index(entries, umls_session)

    print("[3/4] Collecting unique terms…", flush=True)
    terms: set[str] = set()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for col in ("Subject_text", "Object_text"):
                val = (row.get(col) or "").strip()
                if val and normalise_full(val) not in ("na", "none", ""):
                    terms.add(val)
    print(f"      {len(terms):,} unique terms found.", flush=True)

    print("[4/4] Matching and writing…", flush=True)
    fieldnames = ["term", "biokdeid", "official_name", "common_name", "score", "match_method"]

    # Stats
    method_counts = defaultdict(int)
    no_match: list[str] = []

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, term in tqdm(enumerate(sorted(terms), 1), total=len(terms)):
            matches = find_matches(
                term, entries, exact_index, token_index,
                entry_alias_tokensets, fuzzy_names,
                THRESHOLD, FUZZY_THRESHOLD,
                umls_session=umls_session,
                cui_index=cui_index,
            )
            if matches:
                for bid, off_name, com_name, score, method in matches:
                    writer.writerow({
                        "term":          term,
                        "biokdeid":      bid,
                        "official_name": off_name,
                        "common_name":   com_name,
                        "score":         f"{score:.4f}",
                        "match_method":  method,
                    })
                    method_counts[method] += 1
            else:
                no_match.append(term)

            # Periodic UMLS cache save
            if USE_UMLS and umls_session and i % CACHE_SAVE_INTERVAL == 0:
                umls_session.save_cache()

    if USE_UMLS and umls_session:
        umls_session.save_cache()

    print("\nDone ✓")
    print(f"  Matched:   {len(terms) - len(no_match):,} terms")
    print(f"  Unmatched: {len(no_match):,} terms")
    print(f"  Match method breakdown (rows written):")
    for method, count in sorted(method_counts.items()):
        print(f"    {method:10s}: {count:,}")
    if no_match:
        print(f"\n  Writing {len(no_match):,} unmatched terms to unmatched_terms.txt")
        with open('unmatched_terms.txt', 'w') as f:
            for line in no_match:
                f.write(f"{line}\n")

if __name__ == "__main__":
    main()