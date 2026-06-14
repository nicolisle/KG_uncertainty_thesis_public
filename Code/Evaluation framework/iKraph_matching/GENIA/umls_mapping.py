"""
umls_mapping.py
---------------
Maps entities from iKraph and Factuality to UMLS CUIs for concept-level
matching, immune to surface form variation.

Data flow — what gets looked up on each side:
─────────────────────────────────────────────
  iKraph entity   →  official_name from NER dict  (e.g. "Heart Failure")
                  →  cui_from_name()               (normalizedString search)
                  →  CUI                           (e.g. C0018801)

  Factuality span →  ent['text'] from .ann file    (e.g. "gastric-balloon therapy")
                  →  cui_from_text()               (UMLS search API)
                  →  CUI                           (e.g. C0399173)

  The T-ID (e.g. "T13") is only used as a dict key inside the script and
  is NEVER passed to the API. Only the text content of the span is looked up.

Setup:
  1. Create account at https://uts.nlm.nih.gov/uts/signup-login
  2. Get your API key from https://uts.nlm.nih.gov/uts/edit-profile
  3. Set UMLS_API_KEY below or as environment variable UMLS_API_KEY

Install:
  pip install requests
"""

from __future__ import annotations
import os
import re
import json
import time
import requests

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
UMLS_BASE     = 'https://uts-ws.nlm.nih.gov/rest'
UMLS_VERSION  = 'current'
CACHE_FILE    = 'umls_cui_cache.json'

# UMLS search strings longer than this (in chars) reliably cause 400 errors.
# Anything over the limit is skipped and returns the neutral 0.5 score so
# lexical matching still runs.
MAX_SEARCH_STRING_LEN = 200

# ─────────────────────────────────────────────
# CACHE
# ─────────────────────────────────────────────

def _load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


# ─────────────────────────────────────────────
# UMLS SESSION
# ─────────────────────────────────────────────

class UMLSSession:
    """
    Manages UMLS API authentication and provides CUI lookup methods.

    Two lookup paths:
      cui_from_name(name, ikraph_type)
          For iKraph entities. Searches by official_name using
          normalizedString. Deterministic for well-known entities.

      cui_from_text(span_text, ikraph_type)
          For Factuality spans. Takes the RAW TEXT of the span
          (e.g. "gastric-balloon therapy"), NOT the T-ID.
          Hits the /search endpoint. Returns ranked (CUI, name, score) list.

    Both methods silently return None / [] for strings that exceed
    MAX_SEARCH_STRING_LEN to avoid 400 errors from UMLS.
    """

    def __init__(self):
        self._tgt:      str | None = None
        self._tgt_time: float      = 0.0
        self._cache = _load_cache()
        self._dirty = False

    # ── Auth ─────────────────────────────────────────────────────

    def _ensure_tgt(self):
        """Renew Ticket-Granting Ticket if expired (valid ~8 hours)."""
        if self._tgt is None or (time.time() - self._tgt_time) > 8 * 3600 - 300:
            resp = requests.post(
                'https://utslogin.nlm.nih.gov/cas/v1/api-key',
                data={'apikey': UMLS_API_KEY},
                timeout=30,
            )
            resp.raise_for_status()
            match = re.search(r'action="(.+?)"', resp.text)
            if not match:
                raise ValueError("Could not extract TGT from UMLS auth response")
            self._tgt      = match.group(1)
            self._tgt_time = time.time()

    def _ticket(self) -> str:
        """Get a single-use service ticket."""
        self._ensure_tgt()
        resp = requests.post(
            self._tgt,
            data={'service': 'http://umlsks.nlm.nih.gov'},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.text

    def _get(self, path: str, params: dict | None = None) -> dict:
        params = params or {}
        params['ticket'] = self._ticket()
        resp = requests.get(
            f'{UMLS_BASE}{path}',
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    # ── Internal: string length guard ────────────────────────────

    @staticmethod
    def _too_long(text: str) -> bool:
        """Return True if the string is too long for a safe UMLS API query."""
        return len(text) > MAX_SEARCH_STRING_LEN


    # ── Internal: parse iKraph external_id ───────────────────────

    # Maps the prefix used in iKraph external_id values to the UMLS
    # source abbreviation (SAB) used in MRCONSO / the content API.
    _IKRAPH_PREFIX_TO_SAB = {
        'MESH':    'MSH',
        'NCBI':    'NCBI',
        'OMIM':    'OMIM',
        'CHEBI':   'CHEBI',
        'UNIPROT': 'NCI_UNIPROT',
        'PUBCHEM': 'PCSUBSTANCE',
        'HPO':     'HPO',
        'GO':      'GO',
        'DO':      'DO',
    }

    @classmethod
    def _parse_external_id(cls, external_id: str) -> 'tuple[str, str] | None':
        """
        Parse an iKraph external_id such as "MESH:D017311" or "NCBI:7294"
        into (SAB, CODE) for the UMLS content API.
        Returns None for "NA", empty strings, or unrecognised prefixes.
        """
        if not external_id or external_id.upper() == 'NA':
            return None
        # Handle PubChem CID format: "PubChem:CID135460970" -> code "135460970"
        m = re.match(r"^([^:]+):(?:CID)?(.+)$", external_id, re.IGNORECASE)
        if not m:
            return None
        prefix = m.group(1).upper()
        code   = m.group(2).strip()
        sab    = cls._IKRAPH_PREFIX_TO_SAB.get(prefix)
        if sab is None:
            return None
        return sab, code

    def cui_from_source_id(self, external_id: str) -> 'str | None':
        """
        Look up a UMLS CUI directly from an iKraph external_id such as
        "MESH:D017311", "NCBI:7294", or "PubChem:CID135460970".

        Uses the UMLS content API endpoint:
            /content/current/source/{SAB}/{CODE}
        which returns the source atom and its CUI — exact, no ambiguity.

        Returns the CUI string, or None if the id is NA/unknown/not in UMLS.
        """
        parsed = self._parse_external_id(external_id)
        if parsed is None:
            return None
        sab, code = parsed

        cache_key = f"srcid:{sab}:{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            data = self._get(f"/content/{UMLS_VERSION}/source/{sab}/{code}")
            concept_uri = (data.get("result") or {}).get("concept", "")
            cui_match   = re.search(r"/CUI/(C\d+)", concept_uri)
            cui = cui_match.group(1) if cui_match else None
            self._cache[cache_key] = cui
            self._dirty = True
            return cui

        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "?"
            if status != 404:
                print(f"  UMLS API {status} error for source id '{external_id}': {e}")
            self._cache[cache_key] = None
            self._dirty = True
            return None

        except requests.RequestException as e:
            print(f"  UMLS network error for source id '{external_id}': {e}")
            return None

    # ── CUI lookups ──────────────────────────────────────────────

    def cui_from_name(self, name: str, ikraph_type: str | None = None) -> str | None:
        """
        Map an iKraph entity name to a UMLS CUI via the search endpoint.

        Input:  name        — official_name from ner_dict, e.g. "Heart Failure"
                ikraph_type — kept for API compatibility (not used for filtering)
        Output: CUI string e.g. "C0018801", or None if not found / name too long
        """
        # ── Guard: skip overly long names (causes 400 from UMLS) ─
        if self._too_long(name):
            return None

        cache_key = f'name:{name.lower()}:{ikraph_type}'
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            data    = self._get(f'/search/{UMLS_VERSION}', params={
                'string':       name,
                'searchType':   'normalizedString',
                'returnIdType': 'concept',
                'pageSize':     1,
            })
            results = data.get('result', {}).get('results', [])
            cui = None
            for r in results:
                candidate = r.get('ui', '')
                if candidate and candidate != 'NONE' and re.match(r'^C\d+$', candidate):
                    cui = candidate
                    break
            self._cache[cache_key] = cui
            self._dirty = True
            return cui

        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else '?'
            print(f"  UMLS API {status} error for name '{name[:80]}...': {e}")
            # Cache None so we don't hammer the API for the same bad name
            self._cache[cache_key] = None
            self._dirty = True
            return None

        except requests.RequestException as e:
            print(f"  UMLS network error for name '{name[:80]}': {e}")
            return None

    def cui_from_text(self, span_text: str,
                      ikraph_type: str | None = None,
                      max_results: int = 3) -> list[tuple[str, str, float]]:
        """
        Search UMLS for a Factuality text span and return matching CUIs.

        Input:  span_text  — the TEXT of the Factuality entity span
                             e.g. "gastric-balloon therapy", "heart failure"
                             NOT the T-ID (T13 etc.) — that is just a key.
                ikraph_type — kept for API compatibility (not used for filtering)
        Output: list of (CUI, preferred_name, similarity_score) sorted by score,
                or [] if the span_text is too long / API error.
        """
        # ── Guard: skip overly long spans (causes 400 from UMLS) ─
        if self._too_long(span_text):
            return []

        cache_key = f'txt:{span_text.lower()}'
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            data    = self._get(f'/search/{UMLS_VERSION}', params={
                'string':       span_text,
                'searchType':   'normalizedString',
                'returnIdType': 'concept',
                'pageSize':     max_results,
            })
            raw = data.get('result', {}).get('results', [])

            from difflib import SequenceMatcher
            matches = []
            for r in raw:
                cui  = r.get('ui', '')
                name = r.get('name', '')
                if not cui or cui == 'NONE' or not re.match(r'^C\d+$', cui):
                    continue
                score = SequenceMatcher(
                    None, span_text.lower(), name.lower()
                ).ratio()
                matches.append((cui, name, round(score, 3)))
                if len(matches) >= max_results:
                    break

            matches.sort(key=lambda x: -x[2])
            self._cache[cache_key] = matches
            self._dirty = True
            return matches

        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else '?'
            print(f"  UMLS {status} search error for text '{span_text[:80]}': {e}")
            # Cache empty list so we don't retry the same bad span
            self._cache[cache_key] = []
            self._dirty = True
            return []

        except requests.RequestException as e:
            print(f"  UMLS network error for text '{span_text[:80]}': {e}")
            return []

    def best_cui_for_text(self, span_text: str,
                          ikraph_type: str | None = None) -> str | None:
        """Return just the top CUI for a text span, or None."""
        results = self.cui_from_text(span_text, ikraph_type, max_results=1)
        return results[0][0] if results else None

    def save_cache(self):
        """Flush the in-memory cache to disk (no-op if nothing changed)."""
        if self._dirty:
            _save_cache(self._cache)
            self._dirty = False

    @property
    def cache_size(self) -> int:
        return len(self._cache)


# ─────────────────────────────────────────────
# MATCH SCORE
# ─────────────────────────────────────────────

def cui_match_score(
        ikraph_name:    str,        # official_name from ner_dict, e.g. "Heart Failure"
        fact_span_text: str,        # GENIA term text, e.g. "cardiac failure"
        ikraph_type:    str | None,
        session:        UMLSSession,
) -> float:
    """
    Concept-level match score between an iKraph entity and a Factuality span.

      1.0  — same CUI → same concept regardless of surface form
      0.0  — different CUIs found → definitively different concepts
      0.5  — one or both CUIs unresolvable (name too long, API error, no match)
              → fall through to lexical scoring in the caller

    Long names / spans that would cause a 400 error are detected before the
    API call and return 0.5 immediately, so lexical scoring still runs.
    """
    ikraph_cui = session.cui_from_name(ikraph_name, ikraph_type)
    genia_cui   = session.best_cui_for_text(fact_span_text, ikraph_type)

    if ikraph_cui is None or genia_cui is None:
        return 0.5   # unresolved — defer to lexical

    return 1.0 if ikraph_cui == genia_cui else 0.0



def cui_match_score_by_id(
        external_id:    str,        # iKraph external_id, e.g. "MESH:D017311"
        fact_span_text: str,        # GENIA/Factuality surface text
        ikraph_type:    str | None,
        session:        UMLSSession,
) -> float:
    """
    Concept-level match using the iKraph external ID (MESH, NCBI, etc.)
    instead of the entity name.  More precise than name-based lookup
    because IDs are unambiguous.

      1.0  — CUI from source ID matches CUI from span text
      0.0  — both resolved but different concepts
      0.5  — external_id is NA / unrecognised prefix / API error
              → caller should fall back to name-based or lexical scoring
    """
    ikraph_cui = session.cui_from_source_id(external_id)
    fact_cui   = session.best_cui_for_text(fact_span_text, ikraph_type)

    if ikraph_cui is None or fact_cui is None:
        return 0.5   # unresolved — defer to other methods

    return 1.0 if ikraph_cui == fact_cui else 0.0


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────

if __name__ == '__main__':
    session = UMLSSession()

    print("=== iKraph side: CUI from official name ===")
    for name, etype in [
        ('Heart Failure',          'Disease'),
        ('Amlodipine',             'Chemical'),
        ('Diabetes Mellitus, Type 2', 'Disease'),
    ]:
        cui = session.cui_from_name(name, etype)
        print(f"  {name:30s} → {cui}")

    print("\n=== Factuality side: CUI from span TEXT (not T-ID) ===")
    for text, etype in [
        ('heart failure',                'Disease'),
        ('cardiac failure',              'Disease'),
        ('gastric-balloon therapy',      'Chemical'),
        ('oral amlodipine administration','Chemical'),
        ('ACE inhibitors',               'Chemical'),
        ('type 2 diabetes',              'Disease'),
    ]:
        results = session.cui_from_text(text, etype, max_results=1)
        if results:
            cui, name, score = results[0]
            print(f"  '{text}' → {cui} ({name}) score={score:.3f}")
        else:
            print(f"  '{text}' → no match")

    print("\n=== Match scores ===")
    for name, text, etype, expected in [
        ('Heart Failure', 'heart failure',   'Disease',  '1.0'),
        ('Heart Failure', 'cardiac failure', 'Disease',  '1.0'),
        ('Heart Failure', 'amlodipine',      'Disease',  '0.0'),
        ('Amlodipine',    'oral amlodipine administration', 'Chemical', '1.0'),
    ]:
        score = cui_match_score(name, text, etype, session)
        print(f"  '{name}' vs '{text}' → {score}  (expected {expected})")

    session.save_cache()
    print("\nCache saved to", CACHE_FILE)