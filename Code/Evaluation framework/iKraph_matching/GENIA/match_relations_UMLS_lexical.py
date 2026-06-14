"""
match_relations_genia.py
------------------------
Maps iKraph relations to events in the GENIA corpus (XML format).

Analogous to match_relations_UMLS_lexical.py, but the "Factuality" data
is replaced by GENIA XML files that carry meta-knowledge annotations
(KT, CL, Polarity, Manner, Source, assertion, uncertainty) per event.

Key differences from the Factuality pipeline
─────────────────────────────────────────────
1. Input format: GENIA .xml files instead of .ann files.
2. Entity matching: GENIA terms have `lex` (normalised surface form) and
   `sem` (semantic type).  We also support UMLS CUI matching.
3. No pre-labelled "Factuality" field — instead we use CL (Confidence Level)
   and/or uncertainty annotations directly as the factuality signal.
   Only events that carry at least one of these two annotations are used;
   all other events are skipped entirely.
4. Events reference themes/causes via T-IDs, A-IDs (anonymous spans) or
   other E-IDs (nested events). We resolve E-refs to their terminal T/A
   entities before matching.
5. Direction: GENIA events have explicit cause → theme structure, so we
   can check whether the iKraph direction aligns.

Factuality label
────────────────
The label is derived solely from CL (Confidence Level) and/or uncertainty.
Events that carry neither annotation are excluded entirely — they cannot
contribute a usable factuality signal.

  CL only:
    L3 (highest) → "Certain" (is default value, so not written)
    L2           → "Probable"
    L1 (lowest)  → "Doubtful"

  uncertainty only:
    certain      → "Certain"
    probable     → "Probable"
    doubtful     → "Doubtful"

  Both present — CL takes precedence (it is the more explicit annotation):
    CL value wins; uncertainty is recorded but does not change the label.

Run from the project root:
    python match_relations_genia.py
"""

import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from os import listdir
from os.path import isfile, join
from typing import Optional

import xml.etree.ElementTree as ET

# Optional UMLS support (same module as the Factuality pipeline)
try:
    from umls_mapping import UMLSSession, cui_match_score, cui_match_score_by_id
    _UMLS_AVAILABLE = True
except ImportError:
    _UMLS_AVAILABLE = False
    UMLSSession = None
    cui_match_score = None

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
GENIA_PATH         = 'C:\\Master_thesis\\Datasets\\Meta-knowledge_GENIA_corpus\\Meta-knowledge_GENIA_Corpus\\Corpus'   # folder containing PMID.xml files
IKRAPH_PATH        = 'Aggregated_PubMedRelList.json'
NER_DICT_PATH      = 'NER_ID_dict_cap_final.json'
REL_TYPE_WEIGHT    = 0.2     # score bonus when event type aligns with iKraph polarity
ENTITY_MATCH_THRESHOLD = 0.70
CACHE_SAVE_INTERVAL    = 25
USE_UMLS               = True and _UMLS_AVAILABLE  # set False to skip UMLS lookups

CORR_TYPE = {0: 'negative', 2: 'positive'}
REL_DIR   = {12: (0, 1), 21: (1, 0)}

# ── GENIA event type → polarity affinity ────────────────────────────────────
#  Negative_regulation is clearly negative; Positive_regulation is positive;
#  everything else is neutral for the purpose of rel-type bonus scoring.
GENIA_NEGATIVE_TYPES = {'Negative_regulation'}
GENIA_POSITIVE_TYPES = {'Positive_regulation'}
GENIA_NEUTRAL_TYPES  = {'Regulation', 'Correlation', 'Artificial_process',
                         'Protein_catabolism', 'Protein_ubiquitination',
                         'DNA_recombination', 'DNA_modification', 'Mutagenesis',
                         'Cell_differentiation', 'Cell_adhesion', 'Cell_communication',
                         'Cell_recognition', 'Cellular_physiological_process',
                         'Initiation_of_viral_infection', 'Gene_expression', 'Transcription',
                         'Translation', 'Protein_modification', 'Binding',
                         'Localization', 'Viral_life_cycle'}

# ── GENIA sem type → iKraph entity type ─────────────────────────────────────
GENIA_SEM_TO_IKRAPH = {
    # Proteins / Genes
    'Protein_molecule':         'Gene',
    'Protein_family_or_group':  'Gene',
    'Peptide':                  'Gene',
    'Protein_complex':          'Gene',
    'Protein_domain_or_region': 'Gene',
    'DNA_molecule':             'Gene',
    'DNA_family_or_group':      'Gene',
    'DNA_domain_or_region':     'Gene',
    'DNA_substructure':         'Gene',
    'RNA_molecule':             'Gene',
    'RNA_family_or_group':      'Gene',
    'Polynucleotide':           'Gene',
    # Chemicals / drugs / small molecules
    'Organic_compound_other':   'Chemical',
    'Lipid':                    'Chemical',
    'Carbohydrate':             'Chemical',
    'Amino_acid_monomer':       'Chemical',
    'Nucleotide':               'Chemical',
    'Inorganic_compound':       'Chemical',
    'Pharmacological_substance':'Chemical',
    # Diseases / pathology
    'Pathological_formation':   'Disease',
    # Anatomy / cells
    'Cell_natural':             'Anatomy',
    'Cell_cultured':            'Anatomy',
    'Cell_component':           'Anatomy',
    'Tissue':                   'Anatomy',
    'Organ':                    'Anatomy',
    'Multicellular_organism':   'Anatomy',
    # Other biological entities — map to a catch-all
    'Virus':                    'Other',
    'Other':                    'Other',
}


# ─────────────────────────────────────────────
# FACTUALITY LABEL SYNTHESIS
# ─────────────────────────────────────────────

def genia_factuality_label(cl: str, uncertainty: str) -> str:
    """
    Derive a factuality label from CL and/or uncertainty annotations.

    Returns None if neither annotation is present — the caller should
    exclude such events entirely.

    CL values:          L3 (highest confidence), L2, L1 (lowest)
    uncertainty values: certain, probable, doubtful

    When both are present, CL takes precedence as it is the more
    explicit annotation; uncertainty is still recorded in the output.
    """
    if not cl and not uncertainty:
        return 'Certain'   # default value for CL

    # ── Uncertainty takes precedence when present ────────────────────────
    uncertainty_label = {'certain': 'Certain', 'probable': 'Probable',
            'doubtful': 'Doubtful'}.get(uncertainty, 'ERROR_UNCERTAINTY') if uncertainty else None

    cl_label = {'L3': 'Certain', 'L2': 'Probable', 'L1': 'Doubtful'}.get(cl, 'ERROR_CL') if cl else None
    
    if uncertainty_label and cl_label: #Weakest label wins
        if uncertainty_label == 'Doubtful' or cl_label == 'Doubtful':
            return 'Doubtful'
        elif uncertainty_label == 'Probable' or cl_label == 'Probable':
            return 'Probable'
        elif uncertainty_label == 'Certain' or cl_label == 'Certain':
            return 'Certain'
        else:
            return uncertainty_label if uncertainty_label != 'ERROR_UNCERTAINTY' else cl_label
        
    elif uncertainty_label:
        return uncertainty_label
    else:
        return cl_label


# ─────────────────────────────────────────────
# HELPERS – text similarity
# ─────────────────────────────────────────────

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[\s\-_/]+', ' ', text)
    text = re.sub(r'[^a-z0-9 ]', '', text)
    return text.strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def best_match_score(candidate: str, targets: list) -> float:
    if not targets:
        return 0.0
    return max(similarity(candidate, t) for t in targets)


# ─────────────────────────────────────────────
# LOAD NER DICT
# ─────────────────────────────────────────────

def load_ner_dict(path: str) -> dict:
    with open(path, 'r') as f:
        raw = json.load(f)
    ner = {}
    items = raw if isinstance(raw, list) else raw.values()
    for item in items:
        bkid = str(item.get('biokdeid', ''))
        if not bkid:
            continue
        names = []
        for key in ('official name', 'common name', 'official_name', 'common_name'):
            v = item.get(key, '')
            if v and v.lower() != 'na':
                names.append(v)
        ner[bkid] = {
            'type':          item.get('type', ''),
            'external_id':   item.get('id', ''),
            'official_name': names[0] if names else bkid,
            'common_name':   names[1] if len(names) > 1 else (names[0] if names else bkid),
            'all_names':     names,
        }
    return ner


# ─────────────────────────────────────────────
# PARSE GENIA XML
# ─────────────────────────────────────────────

def _lex_to_text(lex: Optional[str]) -> str:
    """Convert a GENIA lex attribute (underscore-separated) to a readable string."""
    if not lex:
        return ''
    return lex.replace('_', ' ')


def parse_genia_xml(xml_path: str) -> tuple[dict, dict, dict]:
    """
    Parse a GENIA XML file and return:
      terms   : {id → {sem, lex, text}}
                Includes both T-IDs and A-IDs (anonymous spans).
      events  : {id → {type, KT, CL, Polarity, Manner, Source, assertion,
                        uncertainty, theme_ref, cause_ref, trigger}}
      factuality : {event_id → label}

    Only events that carry at least one of CL or uncertainty are added to
    the factuality dict; all other events are still parsed (needed for
    nested-event resolution) but will be ignored during matching.

    theme_ref / cause_ref may point to T-IDs, A-IDs, or E-IDs (nested events).
    """
    with open(xml_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # Strip DOCTYPE declaration which ET cannot handle
    clean = re.sub(r'<!DOCTYPE[^\[>]*(?:\[[^\]]*\])?\s*>', '', raw)

    try:
        root = ET.fromstring(clean)
    except ET.ParseError as exc:
        print(f'  XML parse error in {xml_path}: {exc}')
        return {}, {}, {}

    # ── Collect all term / entity spans ──────────────────────────
    terms = {}
    for term in root.findall('.//term'):
        tid  = term.get('id')
        if not tid:
            continue
        lex  = term.get('lex', '')
        sem  = term.get('sem', 'Other')
        text = term.text or _lex_to_text(lex)
        # text can be None for compound/nested terms — fall back to lex
        if not text:
            text = _lex_to_text(lex)
        terms[tid] = {
            'sem':  sem,
            'lex':  lex,
            'text': text.strip(),
        }

    # ── Collect all events ───────────────────────────────────────
    events     = {}
    factuality = {}

    for ev in root.findall('.//event'):
        eid = ev.get('id')
        if not eid:
            continue

        kt          = ev.get('KT', 'Other')
        cl          = ev.get('CL', 'L3')
        polarity    = ev.get('Polarity', 'Positive')
        uncertainty = ev.get('uncertainty', '')

        # Event type
        type_elem = ev.find('type')
        event_type = type_elem.get('class', '') if type_elem is not None else ''

        # Theme and cause — take the first of each (can be multiple themes)
        theme_elems = ev.findall('theme')
        cause_elems = ev.findall('cause')
        theme_ref = theme_elems[0].get('idref') if theme_elems else None
        cause_ref = cause_elems[0].get('idref') if cause_elems else None

        # Trigger text from <clueType> inside <clue>
        trigger = ''
        clue_elem = ev.find('clue')
        if clue_elem is not None:
            ct = clue_elem.find('clueType')
            if ct is not None and ct.text:
                trigger = ct.text.strip()

        events[eid] = {
            'type':        event_type,
            'KT':          kt,
            'CL':          cl,
            'Polarity':    polarity,
            'uncertainty': uncertainty,
            'theme_ref':   theme_ref,
            'cause_ref':   cause_ref,
            'trigger':     trigger,
        }

        # Only include in factuality dict if CL or uncertainty is annotated
        label = genia_factuality_label(cl, uncertainty)
        if label is not None:
            factuality[eid] = label

    return terms, events, factuality


def resolve_to_term(ref: Optional[str], events: dict, terms: dict,
                    _depth: int = 0) -> Optional[str]:
    """
    Recursively resolve an event/term reference to a terminal T/A-ID.

    GENIA events can have another event as their theme/cause.  We chase
    those chains (max 5 levels) to reach a named entity term.

    Returns the first terminal T/A-ID found, or None.
    """
    if ref is None or _depth > 5:
        return None
    if ref.startswith('T') or ref.startswith('A'):
        return ref if ref in terms else None
    if ref.startswith('E') and ref in events:
        ev = events[ref]
        # Prefer cause over theme for agent-like resolution; try both
        for child_ref in (ev['cause_ref'], ev['theme_ref']):
            resolved = resolve_to_term(child_ref, events, terms, _depth + 1)
            if resolved:
                return resolved
    return None


# ─────────────────────────────────────────────
# ENTITY MATCHING
# ─────────────────────────────────────────────

def _term_surface_names(term: dict) -> list:
    """
    Return a list of candidate surface strings for a GENIA term.
    Priority: text > lex (underscores → spaces).
    """
    names = []
    if term.get('text'):
        names.append(term['text'])
    lex_text = _lex_to_text(term.get('lex', ''))
    if lex_text and lex_text not in names:
        names.append(lex_text)
    return names


def entity_score_genia(ner_entry: dict, term: dict,
                        umls_session=None) -> float:
    """
    Score how well an iKraph NER entry matches a GENIA term.

    Three UMLS paths are tried (when USE_UMLS is enabled), and the maximum
    score across all paths and all surface forms is returned:

      1a. CUI via external_id (MESH/NCBI/etc.) — most precise, no ambiguity
      1b. CUI via official_name — name-based search
      1c. CUI via common_name  — name-based search

    If all UMLS paths return 0.5 (unresolved) for every surface form, we
    fall back to lexical SequenceMatcher scoring so that entities without
    UMLS coverage are still matchable.

    A definitive 0.0 from *any* path does NOT block other paths — we take
    the maximum, so a bad name-match cannot suppress a good ID-match.
    """
    surface_names = _term_surface_names(term)
    if not surface_names:
        return 0.0
    if umls_session is not None and USE_UMLS:
        for surface in surface_names:
            # ── 1a: ID-based lookup (most precise) ──────────────
            score_id = cui_match_score_by_id(
                external_id    = ner_entry.get('external_id', 'NA'),
                fact_span_text = surface,
                ikraph_type    = ner_entry['type'],
                session        = umls_session,
            )

            # ── 1b/c: Name-based lookups ─────────────────────────
            score_official = cui_match_score(
                ikraph_name    = ner_entry['official_name'],
                fact_span_text = surface,
                ikraph_type    = ner_entry['type'],
                session        = umls_session,
            )
            score_common = cui_match_score(
                ikraph_name    = ner_entry['common_name'],
                fact_span_text = surface,
                ikraph_type    = ner_entry['type'],
                session        = umls_session,
            )

            best_cui_score = max(score_id, score_official, score_common)


            if best_cui_score == 1.0:
                return 1.0   # early exit on confirmed match

    # ── 2: Lexical fallback ──────────────────────────────────────
    return max(best_match_score(surface, ner_entry['all_names'])for surface in surface_names)

def find_best_term_match(ner_entry: dict, terms: dict,
                          threshold: float = ENTITY_MATCH_THRESHOLD,
                          umls_session=None) -> list:
    """Return (term_id, score) pairs above threshold, sorted descending."""
    results = []
    for tid, term in terms.items():
        score = entity_score_genia(ner_entry, term, umls_session)
        if score >= threshold:
            results.append((tid, score))
    results.sort(key=lambda x: -x[1])
    return results


# ─────────────────────────────────────────────
# EVENT TYPE COMPATIBILITY
# ─────────────────────────────────────────────

def preferred_event_types(corr_type: int) -> set:
    """Return GENIA event types that align with the iKraph correlation type."""
    if corr_type == 0:   # negative
        return GENIA_NEGATIVE_TYPES | GENIA_NEUTRAL_TYPES
    elif corr_type == 2: # positive
        return GENIA_POSITIVE_TYPES | GENIA_NEUTRAL_TYPES
    return set()


# ─────────────────────────────────────────────
# CORE MAPPING FUNCTION
# ─────────────────────────────────────────────

def map_ikraph_to_genia(
        ikraph_relation: str,
        ner_dict: dict,
        terms: dict,
        events: dict,
        factuality: dict,
        entity_threshold: float = ENTITY_MATCH_THRESHOLD,
        umls_session=None,
) -> list:
    """
    Map one iKraph relation key to GENIA events.

    Strategy
    ────────
    For each GENIA event:
      1. Resolve theme_ref and cause_ref to terminal term IDs.
      2. Score whether each resolved terminal matches the iKraph subject/object.
      3. Apply relation-type bonus (event type ↔ iKraph polarity).
      4. Record match type (full / partial / reversed).

    Output fields mirror match_relations_UMLS_lexical.py for compatibility
    with the summarise_matches.py output script (with GENIA-specific extras).
    """
    parts = ikraph_relation.split('.')
    if len(parts) != 4:
        return []

    ent1_id, ent2_id, corr_type_str, rel_dir_str = parts
    corr_type = int(corr_type_str)
    rel_dir   = int(rel_dir_str)

    ent1_meta = ner_dict.get(ent1_id)
    ent2_meta = ner_dict.get(ent2_id)
    if not ent1_meta or not ent2_meta:
        return []

    subj_idx, obj_idx = REL_DIR.get(rel_dir, (0, 1))
    subj_meta = [ent1_meta, ent2_meta][subj_idx]
    obj_meta  = [ent1_meta, ent2_meta][obj_idx]

    # ── Match each iKraph entity against ALL terms in the doc ────
    subj_candidates = find_best_term_match(subj_meta, terms, entity_threshold, umls_session)
    obj_candidates  = find_best_term_match(obj_meta,  terms, entity_threshold, umls_session)

    if not subj_candidates and not obj_candidates:
        return []

    subj_scores = {t: s for t, s in subj_candidates}
    obj_scores  = {t: s for t, s in obj_candidates}
    subj_tids   = set(subj_scores)
    obj_tids    = set(obj_scores)

    pref_types = preferred_event_types(corr_type)

    matches = []
    for eid, event in events.items():
        if eid not in factuality: #Skip events that do not have factuality annotated (CL or uncertainty)
            continue

        # Resolve cause/theme to terminal term IDs
        cause_tid = resolve_to_term(event['cause_ref'], events, terms)
        theme_tid = resolve_to_term(event['theme_ref'], events, terms)

        # Skip events with no resolvable entity
        if cause_tid is None and theme_tid is None:
            continue

        # ── Event-type filter ────────────────────────────────────
        event_type_ok = event['type'] in pref_types #ToDo: Possibly remove or refine this filter
        if not event_type_ok and pref_types:
            continue

        # ── Score cause/theme against subject/object ─────────────
        # We check all four combinations (direction-agnostic, like Factuality script)
        c_as_subj = subj_scores.get(cause_tid, 0.0)
        t_as_obj  = obj_scores.get(theme_tid, 0.0)
        c_as_obj  = obj_scores.get(cause_tid, 0.0)
        t_as_subj = subj_scores.get(theme_tid, 0.0)

        best_subj_score = max(c_as_subj, t_as_subj)
        best_obj_score  = max(t_as_obj,  c_as_obj)

        if best_subj_score == 0.0 and best_obj_score == 0.0:
            continue

        # ── Which term matched which iKraph entity? ──────────────
        subj_matched_T = None
        if best_subj_score > 0:
            subj_matched_T = cause_tid if c_as_subj >= t_as_subj else theme_tid
        obj_matched_T = None
        if best_obj_score > 0:
            obj_matched_T = theme_tid if t_as_obj >= c_as_obj else cause_tid

        # ── Match type ───────────────────────────────────────────
        both_matched = best_subj_score > 0 and best_obj_score > 0
        correct_dir  = c_as_subj > 0 and t_as_obj > 0   # cause=subject, theme=object
        reversed_dir = c_as_obj  > 0 and t_as_subj > 0

        if both_matched:
            match_type = 'reversed' if (reversed_dir and not correct_dir) else 'full'
        else:
            match_type = 'partial'

        direction_ok = (cause_tid in subj_tids and theme_tid in obj_tids)

        # ── Scoring ──────────────────────────────────────────────
        if both_matched:
            entity_avg = (best_subj_score + best_obj_score) / 2.0
        else:
            entity_avg = max(best_subj_score, best_obj_score) / 2.0

        # Bonus only for strictly matching polarity (not neutral) #ToDo: Consider refining this
        rel_type_bonus = (event['type'] in (
            GENIA_NEGATIVE_TYPES if corr_type == 0 else GENIA_POSITIVE_TYPES
        ))
        combined = entity_avg + (REL_TYPE_WEIGHT if rel_type_bonus else 0.0)

        # ── Resolve matched term info ────────────────────────────
        def _term_info(tid):
            if tid is None or tid not in terms:
                return None
            t = terms[tid]
            return {'tid': tid, 'text': t['text'], 'type': t['sem']}

        matches.append({
            'ikraph_relation':  ikraph_relation,
            'event_id':         eid,
            # ── Raw GENIA confidence annotations ──────────────────
            'genia_CL':          event['CL'] or '',
            'genia_uncertainty': event['uncertainty'] or '',
            # ── Other GENIA meta-knowledge (for reference) ─────────
            'genia_KT':          event['KT'] or 'NONE',
            'genia_polarity':    event['Polarity'],

            # ── Event structure ───────────────────────────────────
            'event_type':       event['type'],
            'trigger':          event['trigger'],
            'cause_tid':        cause_tid,
            'theme_tid':        theme_tid,
            # ── Resolved term info
            'genia_cause_info': _term_info(cause_tid),
            'genia_theme_info': _term_info(theme_tid),
            # ── iKGraph entity metadata
            'ikraph_ent1_meta': {k: v for k, v in ent1_meta.items() if k != 'all_names'},
            'ikraph_ent2_meta': {k: v for k, v in ent2_meta.items() if k != 'all_names'},
            # ── Match diagnostics
            'ikraph_ent1_matched_to_info': _term_info(subj_matched_T),
            'ikraph_ent2_matched_to_info': _term_info(obj_matched_T),
            'match_type':       match_type,
            'direction_ok':     direction_ok,
            'ent1_score':       round(best_subj_score, 3),
            'ent2_score':       round(best_obj_score,  3),
            'combined_score':   round(combined, 3),
        })

    matches.sort(key=lambda x: -x['combined_score'])
    return matches


# ─────────────────────────────────────────────
# ARTICLE-LEVEL PROCESSING
# ─────────────────────────────────────────────

def process_article_genia(
        article_id: str,
        ikraph_relations: list,
        genia_path: str,
        ner_dict: dict,
        relation_probability_score_dict: dict,
        entity_threshold: float = ENTITY_MATCH_THRESHOLD,
        umls_session=None,
) -> list:
    """
    Process one article: parse its GENIA XML and map all iKGraph relations.
    Returns a list of match dicts, one per (relation, event) pair.
    """
    xml_file = os.path.join(genia_path, f'{article_id}.xml')
    if not os.path.exists(xml_file):
        return []

    terms, events, factuality = parse_genia_xml(xml_file)
    if not events:
        return []


    all_matches = []
    for rel in ikraph_relations:
        matches = map_ikraph_to_genia(
            rel, ner_dict, terms, events, factuality,
            entity_threshold, umls_session,
        )
        probability, score = relation_probability_score_dict.get((article_id, rel))
        for m in matches:
            m['article_id']           = article_id
            m['ikraph_probability']   = probability
            m['ikraph_score']         = score
        all_matches.extend(matches)

    return all_matches


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def get_genia_articles(genia_path: str) -> set:
    files = [f for f in listdir(genia_path)
             if isfile(join(genia_path, f)) and f.endswith('.xml')]
    return {f.replace('.xml', '') for f in files}


def get_ikraph_articles(ikraph_path: str) -> tuple[dict, dict]:
    with open(ikraph_path, 'r') as f:
        data = json.load(f)
    articleID_relation_dict   = defaultdict(list)
    relation_probability_score_dict = {}
    for relation, arrays in data.items():
        for array in arrays:
            article_id  = array[0]
            probability = array[1]
            score       = array[2]
            articleID_relation_dict[article_id].append(relation)
            relation_probability_score_dict[(article_id, relation)] = (probability,score)
    return dict(articleID_relation_dict), relation_probability_score_dict


def get_label_distribution(genia_path: str, article_ids) -> Counter:
    """Count synthetic factuality labels across all GENIA articles."""
    counter = Counter()
    for aid in article_ids:
        xml_file = os.path.join(genia_path, f'{aid}.xml')
        if not os.path.exists(xml_file):
            continue
        _, events, factuality = parse_genia_xml(xml_file)
        for label in factuality.values():
            counter[label] += 1
    return counter


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    try:
        from tqdm import tqdm
        _TQDM = True
    except ImportError:
        print('tip: pip install tqdm for live progress bars')
        _TQDM = False

    print('Loading NER dictionary...')
    ner_dict = load_ner_dict(NER_DICT_PATH)
    print(f'  {len(ner_dict)} entities loaded.')

    print('Loading iKGraph article-relation index...')
    ikraph_article_relation_dict, relation_probability_score_dict = get_ikraph_articles(IKRAPH_PATH)
    ikraph_articles = set(ikraph_article_relation_dict.keys())

    print('Finding GENIA articles...')
    genia_articles = get_genia_articles(GENIA_PATH)
    overlap        = genia_articles.intersection(ikraph_articles)
    sorted_overlap = sorted(overlap)

    print(f'  GENIA articles  : {len(genia_articles)}')
    print(f'  iKGraph articles: {len(ikraph_articles)}')
    print(f'  Overlap         : {len(overlap)}')

    if not overlap:
        print('\nNo overlapping articles found — check GENIA_PATH and IKRAPH_PATH.')
        exit(0)

    print('\nSampling label distribution (first 50 articles)...')
    sample = sorted_overlap[:50]
    dist   = get_label_distribution(GENIA_PATH, sample)
    print('  Synthetic factuality label distribution (sample):')
    for label, count in sorted(dist.items(), key=lambda x: -x[1]):
        print(f'    {label}: {count}')

    # ── UMLS session (optional) ──────────────────────────────────
    umls_session = None
    if USE_UMLS:
        print('\nInitialising UMLS session...')
        umls_session = UMLSSession()
        print(f'  UMLS cache loaded: {umls_session.cache_size} entries')
    else:
        print('\nUMLS disabled — using lexical matching only.')

    print('\nMapping iKGraph relations → GENIA events...')
    all_results = []

    iterator = (
        tqdm(enumerate(sorted_overlap, start=1),
             total=len(sorted_overlap),
             desc='Articles', unit='article', dynamic_ncols=True)
        if _TQDM
        else enumerate(sorted_overlap, start=1)
    )

    for idx, article_id in iterator:
        relations = ikraph_article_relation_dict[article_id]
        matches   = process_article_genia(
            article_id, relations, GENIA_PATH, ner_dict,
            relation_probability_score_dict,
            umls_session=umls_session,
        )
        all_results.extend(matches)

        if USE_UMLS and umls_session and idx % CACHE_SAVE_INTERVAL == 0:
            umls_session.save_cache()
            msg = (f'  [{idx}/{len(sorted_overlap)}] '
                   f'cache saved ({umls_session.cache_size} entries), '
                   f'{len(all_results)} matches so far')
            tqdm.write(msg) if _TQDM else print(msg)

    if USE_UMLS and umls_session:
        umls_session.save_cache()
        print('UMLS cache saved.')

    # ── Summary ──────────────────────────────────────────────────
    print(f'\n{"─" * 60}')
    print(f'Total relation-event pairs: {len(all_results)}')

    if all_results:
        # Best match per (article, relation) pair — track ties
        best_per_relation = {}
        tied_per_relation = {}   # key → list of all events sharing the max score
        for m in all_results:
            key = (m['article_id'], m['ikraph_relation'])
            if key not in best_per_relation or \
               m['combined_score'] > best_per_relation[key]['combined_score']:
                best_per_relation[key] = m
                tied_per_relation[key] = [m]
            elif m['combined_score'] == best_per_relation[key]['combined_score']:
                tied_per_relation[key].append(m)

        tied_keys = {k: v for k, v in tied_per_relation.items() if len(v) > 1}
        n_tied    = len(tied_keys)
        n_total   = len(best_per_relation)

        print(f'\nUnique (article, relation) pairs with ≥1 match: {n_total}')
        print(f'Pairs with tied best score                     : {n_tied} '
              f'({100 * n_tied / n_total:.1f}%)')

        if tied_keys:
            # Show breakdown of how many distinct factuality labels appear in each tie
            tie_label_counts = Counter(
                len({genia_factuality_label(e['genia_CL'], e['genia_uncertainty']) for e in evs})
                for evs in tied_keys.values()
            )
            print('  Tied pairs by number of distinct factuality labels among tied events:')
            for n_labels, count in sorted(tie_label_counts.items()):
                print(f'    {n_labels} distinct label(s): {count} pair(s)')

        # Annotate each best match with a conflicting_tie flag:
        # True only if 2+ events tied on score AND those events have distinct factuality labels
        for key, best_match in best_per_relation.items():
            tied_events = tied_per_relation[key]
            if len(tied_events) > 1:
                tied_labels = {
                    genia_factuality_label(e['genia_CL'], e['genia_uncertainty'])
                    for e in tied_events
                }
                best_match['conflicting_tie'] = len(tied_labels) > 1
            else:
                best_match['conflicting_tie'] = False

        os.makedirs('./results', exist_ok=True)

        with open('./results/ikraph_genia_matches_UMLS.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        print('Full results → results/ikraph_genia_matches_UMLS.json')

        with open('./results/ikraph_genia_best_matches_UMLS.json', 'w') as f:
            json.dump(list(best_per_relation.values()), f, indent=2)
        print('Best matches → results/ikraph_genia_best_matches_UMLS.json')