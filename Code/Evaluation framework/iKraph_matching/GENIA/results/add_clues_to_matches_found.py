"""
add_clue_to_matches.py
----------------------
For each entry in summary_matches_genia_UMLS_full.json, looks up the
corresponding GENIA XML file (article_id.xml), finds the event by event_id,
and extracts the full <clue> element as both raw XML and plain text.

Two fields are added to each record:
  clue_xml  : raw inner XML of the <clue> element, preserving sub-tags
              e.g. "<clueKT>Thus</clueKT>, in addition to ..."
  clue_text : plain text of the clue (all tags stripped)
              e.g. "Thus, in addition to ..."

Records where the XML file or event cannot be found get clue_xml=null and
clue_text=null, and a warning is printed.

Usage:
    python add_clue_to_matches.py
"""

import json
import os
import re
import xml.etree.ElementTree as ET

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_JSON  = 'results/summary_matches_genia_UMLS_full.json'
OUTPUT_JSON = 'results/summary_matches_genia_UMLS_full_clue.json'
GENIA_PATH  = 'C:\\Master_thesis\\Datasets\\Meta-knowledge_GENIA_corpus\\Meta-knowledge_GENIA_Corpus\\Corpus'   # folder containing PMID.xml files
# ──────────────────────────────────────────────────────────────────────────────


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


def main():
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        records = json.load(f)

    print(f'Loaded {len(records)} records from {INPUT_JSON}')

    # Cache parsed XML files so each article is only read once
    xml_cache: dict[str, dict] = {}
    missing_xml   = 0
    missing_event = 0
    missing_clue  = 0
    found         = 0

    for rec in records:
        article_id = rec['article_id']
        event_id   = rec['event_id']

        # Load (or retrieve from cache) the XML for this article
        if article_id not in xml_cache:
            xml_path = os.path.join(GENIA_PATH, f'{article_id}.xml')
            if not os.path.exists(xml_path):
                print(f'  WARNING: XML not found for article {article_id}')
                xml_cache[article_id] = {}
            else:
                xml_cache[article_id] = load_genia_xml(xml_path)

        event_clues = xml_cache[article_id]

        if not event_clues:
            rec['clue_xml']  = None
            rec['clue_text'] = None
            missing_xml += 1
            continue

        if event_id not in event_clues:
            print(f'  WARNING: event {event_id} not found in article {article_id}')
            rec['clue_xml']  = None
            rec['clue_text'] = None
            missing_event += 1
            continue

        clue_elem = event_clues[event_id]
        if clue_elem is None:
            print(f'  WARNING: event {event_id} in article {article_id} has no <clue>')
            rec['clue_xml']  = None
            rec['clue_text'] = None
            missing_clue += 1
            continue

        rec['clue_xml']  = _inner_xml(clue_elem)
        rec['clue_text'] = _plain_text(clue_elem)
        found += 1

    print(f'\nResults:')
    print(f'  Clue found       : {found}')
    print(f'  Missing XML      : {missing_xml}')
    print(f'  Missing event    : {missing_event}')
    print(f'  Missing clue tag : {missing_clue}')

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f'\nSaved to: {OUTPUT_JSON}')


if __name__ == '__main__':
    main()