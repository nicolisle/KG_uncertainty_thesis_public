"""
extract_relations.py
────────────────────
Extract (Theme, Cause, Relation_type, Factuality, …) tuples from GENIA-style
XML annotation files and write the results to a CSV.

Parsing and factuality-label logic mirrors match_relations_UMLS_lexical.py,
minus all iKraph / UMLS matching code — we are purely extracting.

Usage
-----
    python extract_relations.py          # uses GENIA_PATH constant below
    python extract_relations.py data/1355356.xml   # single file (ad-hoc)

Output
------
    ./results/relations.csv
"""

import re
import csv
import sys
import argparse
import xml.etree.ElementTree as ET
from os import listdir
from os.path import isfile, join
from pathlib import Path
from typing import Optional


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

GENIA_PATH = 'C:\\Master_thesis\\Datasets\\Meta-knowledge_GENIA_corpus\\Meta-knowledge_GENIA_Corpus\\Corpus'

RELATION_SKIP_TYPES = ['Artificial_process',
                         'Protein_catabolism', 'Protein_ubiquitination',
                         'DNA_recombination', 'DNA_modification', 'Mutagenesis',
                         'Cell_differentiation', 'Cell_adhesion', 'Cell_communication',
                         'Cell_recognition', 'Cellular_physiological_process',
                         'Initiation_of_viral_infection', 'Gene_expression', 'Transcription',
                         'Translation', 'Protein_modification', 'Binding',
                         'Localization', 'Viral_life_cycle']

# ─────────────────────────────────────────────
# FACTUALITY LABEL SYNTHESIS
# ─────────────────────────────────────────────

def genia_factuality_label(cl: str, uncertainty: str) -> str:
    """
    Derive a factuality label from CL and/or uncertainty annotations.

    When neither annotation carries a meaningful value the event is still
    labelled 'Certain' (the corpus default for CL=L3).

    CL values          : L3 (highest confidence), L2, L1 (lowest)
    uncertainty values : certain, probable, doubtful

    When both are present the *weakest* label wins — i.e. a Doubtful
    uncertainty overrides an L3 CL.
    """
    if not cl and not uncertainty:
        return 'Certain'   # default: no annotation means full confidence

    uncertainty_label = (
        {'certain': 'Certain', 'probable': 'Probable',
         'doubtful': 'Doubtful'}.get(uncertainty, 'ERROR_UNCERTAINTY')
        if uncertainty else None
    )
    cl_label = (
        {'L3': 'Certain', 'L2': 'Probable', 'L1': 'Doubtful'}.get(cl, 'ERROR_CL')
        if cl else None
    )

    if uncertainty_label and cl_label:   # both present — weakest wins
        if 'Doubtful'  in (uncertainty_label, cl_label): return 'Doubtful'
        if 'Probable'  in (uncertainty_label, cl_label): return 'Probable'
        if 'Certain'   in (uncertainty_label, cl_label): return 'Certain'
        return uncertainty_label if uncertainty_label != 'ERROR_UNCERTAINTY' else cl_label

    return uncertainty_label if uncertainty_label else cl_label


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _lex_to_text(lex: Optional[str]) -> str:
    """Convert a GENIA lex attribute (underscore-separated) to a readable string."""
    return lex.replace('_', ' ') if lex else ''


def _clean_xml(raw: str) -> str:
    """Strip DOCTYPE declarations that xml.etree cannot handle."""
    return re.sub(r'<!DOCTYPE[^\[>]*(?:\[[^\]]*\])?\s*>', '', raw)


# ─────────────────────────────────────────────
# PARSE GENIA XML
# ─────────────────────────────────────────────

def parse_genia_xml(xml_path: str) -> tuple[dict, dict, dict]:
    """
    Parse a GENIA XML file and return:

      terms      : {id → {sem, lex, text}}
                   Includes both T-IDs and A-IDs (anonymous spans).
      events     : {id → {type, KT, CL, Polarity, uncertainty,
                           theme_refs, cause_refs, trigger}}
      factuality : {event_id → label}

    Only events that carry at least one of CL or uncertainty are added to
    the factuality dict; all other events are still parsed (needed for
    nested-event resolution) but will be excluded during extraction.

    theme_refs / cause_refs may point to T-IDs, A-IDs, or E-IDs (nested
    events). Use resolve_to_term() to chase E-refs to terminal entities.
    """
    with open(xml_path, encoding='utf-8') as fh:
        raw = fh.read()

    try:
        root = ET.fromstring(_clean_xml(raw))
    except ET.ParseError as exc:
        print(f'  [WARN] XML parse error in {xml_path}: {exc}')
        return {}, {}, {}

    # ── Collect all term / entity spans ──────────────────────────
    terms: dict = {}
    for term in root.findall('.//term'):
        tid = term.get('id')
        if not tid:
            continue
        lex  = term.get('lex', '')
        sem  = term.get('sem', 'Other')
        text = term.text or _lex_to_text(lex)
        if not text:
            text = _lex_to_text(lex)
        terms[tid] = {'sem': sem, 'lex': lex, 'text': text.strip()}

    # ── Collect all events ───────────────────────────────────────
    events:     dict = {}
    factuality: dict = {}

    for ev in root.findall('.//event'):
        eid = ev.get('id')
        if not eid:
            continue

        # Use corpus defaults when attributes are absent (mirrors match_relations)
        kt          = ev.get('KT', 'Other')
        cl          = ev.get('CL', 'L3')
        polarity    = ev.get('Polarity', 'Positive')
        uncertainty = ev.get('uncertainty', '')

        # Event type
        type_elem  = ev.find('type')
        event_type = type_elem.get('class', '') if type_elem is not None else ''
        

        # ALL theme refs (events can have multiple <theme> elements)
        theme_refs = [t.get('idref') for t in ev.findall('theme') if t.get('idref')]
        # Also collect idref1 (compound / co-ref themes)
        for t in ev.findall('theme'):
            if t.get('idref1'):
                theme_refs.append(t.get('idref1'))

        # ALL cause refs
        cause_refs = [c.get('idref') for c in ev.findall('cause') if c.get('idref')]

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
            'theme_refs':  theme_refs,
            'cause_refs':  cause_refs,
            'trigger':     trigger,
        }


        factuality[eid] = genia_factuality_label(ev.get('CL', ''), uncertainty)

    return terms, events, factuality


# ─────────────────────────────────────────────
# REF RESOLVER
# ─────────────────────────────────────────────

def resolve_to_term(ref: Optional[str], events: dict, terms: dict,
                    _depth: int = 0) -> Optional[str]:
    """
    Recursively resolve an event/term reference to a terminal T/A-ID.

    GENIA events can reference another event as their theme/cause.  We chase
    those E-ref chains (up to 5 levels deep) to reach a named-entity term.

    Returns the first terminal T/A-ID found, or None.
    """
    if ref is None or _depth > 5:
        return None
    if ref.startswith('T') or ref.startswith('A'):
        return ref if ref in terms else None
    if ref.startswith('E') and ref in events:
        ev = events[ref]
        # Prefer cause over theme for agent-like resolution; try both
        for child_ref in (ev['cause_refs'][0] if ev['cause_refs'] else None,
                          ev['theme_refs'][0]  if ev['theme_refs']  else None):
            resolved = resolve_to_term(child_ref, events, terms, _depth + 1)
            if resolved:
                return resolved
    return None


def term_to_text(tid: Optional[str], terms: dict) -> str:
    """
    Convert a terminal T/A-ID to a human-readable string with semantic type.
    Returns an empty string if tid is None or not found.
    """
    if not tid or tid not in terms:
        return ''
    t     = terms[tid]
    label = t['text'] or _lex_to_text(t['lex'])

    return label


def resolve_ref_to_text(ref: Optional[str], events: dict, terms: dict) -> str:
    """
    Full resolution: chase any E-ref chain to a terminal T/A entity, then
    convert to a readable string.  Falls back to the raw ref as a last resort.
    """
    if not ref:
        return ''
    tid = resolve_to_term(ref, events, terms)
    if tid:
        return term_to_text(tid, terms)
    return ''


# ─────────────────────────────────────────────
# RELATION EXTRACTOR
# ─────────────────────────────────────────────

def _inner_xml(elem) -> str:
    """
    Return the inner XML of an element as a string — i.e. the element's
    text content plus all child elements serialised, but without the outer
    opening/closing tags of elem itself.

    E.g. for <clue><clueKT>Thus</clueKT>, triflusal...</clue>
    returns  '<clueKT>Thus</clueKT>, triflusal...'
    """
    parts = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        parts.append(ET.tostring(child, encoding='unicode'))
        if child.tail:
            parts.append(child.tail)
    return ''.join(parts).strip()


def _plain_text(elem) -> str:
    """Return all text inside an element with tags stripped, whitespace normalised."""
    raw = ET.tostring(elem, encoding='unicode', method='text')
    return ' '.join(raw.split())

def extract_relations(xml_path: str) -> list[dict]:
    """
    Extract all (Theme, Cause, Relation_type, Factuality, …) rows from one file.

    Inclusion criteria (mirrors match_relations):
      - Event must appear in the factuality dict, i.e. it carries at least one
        explicit CL or uncertainty annotation.
      - Event must have at least one theme ref AND at least one cause ref.

    One row is emitted per (theme × cause) combination so every participant
    always appears explicitly in the output.
    """
    article_id          = Path(xml_path).stem     # e.g. "1355356"
    terms, events, factuality = parse_genia_xml(xml_path)
    xml_cache: dict[str, dict] = {}
    xml_cache[article_id] = load_genia_xml(xml_path)
    
    event_clues = xml_cache[article_id]


    rows = []
    for eid, ev in events.items():
        # Skip events without a factuality annotation
        if eid not in factuality:
            continue
        
        clue_elem = event_clues[eid]

        clue_xml  = _inner_xml(clue_elem)
        clue_text = _plain_text(clue_elem)
        theme_refs = ev['theme_refs']
        cause_refs = ev['cause_refs']

        # Skip events with either missng theme or cause
        if not theme_refs or not cause_refs:
            continue

        # Resolve all refs through any nested E-chains to terminal text
        themes = [resolve_ref_to_text(r, events, terms) for r in theme_refs] or ['']
        causes = [resolve_ref_to_text(r, events, terms) for r in cause_refs] or ['']

        # Emit one row per (theme, cause) combination
        for theme in themes:
            for cause in causes:
                if not theme or not cause or theme == cause: #Skip if either theme or cause is missing or they are identical
                    continue
                if ev['type'] in RELATION_SKIP_TYPES:
                    continue
                
                rows.append({
                    'Article_id':    article_id,
                    'Event_id':      eid,
                    'Relation_type': ev['type'],
                    'Theme':         theme,
                    'Cause':         cause,
                    'Trigger':       ev['trigger'],
                    'KT':            ev['KT'],
                    'CL':            ev['CL'],
                    'Polarity':      ev['Polarity'],
                    'Uncertainty':   ev['uncertainty'],
                    'Factuality':    factuality[eid],
                    "clue_xml":      clue_xml,
                    "clue_text":     clue_text
                })

    return rows


# ─────────────────────────────────────────────
# HELPERS – file discovery
# ─────────────────────────────────────────────

def get_genia_articles(genia_path: str) -> list[str]:
    """Return stem names (no extension) for all .xml files in genia_path."""
    return [
        f.replace('.xml', '')
        for f in listdir(genia_path)
        if isfile(join(genia_path, f)) and f.endswith('.xml')
    ]

def load_genia_xml(xml_path: str) -> dict:
    """
    Parse a GENIA XML file and return a dict mapping event_id → clue element.
    Returns {} on parse error.
    """
    with open(xml_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    clean = re.sub(r'<!DOCTYPE[^\[>]*(?:\[[^\]]*\])?\s*>', '', raw)
    try:
        root = ET.fromstring(clean)
    except ET.ParseError as exc:
        print(f'  XML parse error in {xml_path}: {exc}')
        return {}

    event_clues = {}
    for ev in root.findall('.//event'):
        eid = ev.get('id')
        if not eid:
            continue
        clue_elem = ev.find('clue')
        event_clues[eid] = clue_elem  # may be None if event has no <clue>
    return event_clues


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Extract GENIA relations to CSV.')
    parser.add_argument('xml_file', nargs='?', default=None,
                        help='Optional: path to a single XML file. '
                             'Omit to process all files under GENIA_PATH.')
    args = parser.parse_args()

    if args.xml_file:
        xml_files = [Path(args.xml_file)]
    else:
        stems = get_genia_articles(GENIA_PATH)
        if not stems:
            sys.exit('No XML files found. Check GENIA_PATH in the script.')
        xml_files = [Path(GENIA_PATH) / f'{s}.xml' for s in stems]

    print(f'Processing {len(xml_files)} file(s) …')

    all_rows = []
    for xml_path in xml_files:
        rows = extract_relations(str(xml_path))
        all_rows.extend(rows)

    print(f'\nTotal relations extracted: {len(all_rows)}')

    fieldnames = [
        'Cause', 'Relation_type', 'Theme', 'Factuality', 'CL', 'Uncertainty', 'Polarity', 'KT',
        'Article_id', 'Event_id', 'Trigger',
         "clue_xml", "clue_text"
    ]

    Path('./results').mkdir(exist_ok=True)
    out_path = './results/genia_relations_all.csv'
    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f'Results written to {out_path}')


if __name__ == '__main__':
    main()