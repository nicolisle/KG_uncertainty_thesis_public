"""
extract_ann_relations.py
────────────────────────
Extract (Subject, Object, Relation_type, Factuality, …) tuples from
Factuality-dataset .ann annotation files and write the results to a CSV.

The .ann format contains three line types that we care about:

  T<id>  <SemType>  <start> <end>  <text>        — entity span
  E<id>  <RelType>:<trigger_T>  Subject:<T>  Object:<T>   — event / relation
  A<id>  Factuality  <E_id>  <label>               — factuality attribute

Only events that have a Factuality annotation are emitted.

Usage
-----
    python extract_ann_relations.py                     # process all .ann files under FACTUALITY_PATH
    python extract_ann_relations.py path/to/file.ann    # single file

Output
------
    ./results/ann_relations.csv
"""

import re
import csv
import sys
import argparse
from os import listdir
from os.path import isfile, join
from pathlib import Path


# ─────────────────────────────────────────────
# CONFIG — edit to match your directory layout
# ─────────────────────────────────────────────

FACTUALITY_PATH = 'C:\\Master_thesis\\Datasets\\FactualityData\\DATA\\Factuality_all'


POSITIVE_RELATIONS = {"STIMULATES", "PRODUCES", "PREDISPOSES", "CAUSES", "ASSOCIATED_WITH"}
NEGATIVE_RELATIONS = {"TREATS", "DISRUPTS", "PREVENTS", "INHIBITS"}
NEUTRAL_RELATIONS = {"AUGMENTS", "INTERACTS_WITH", "COEXISTS_WITH", "AFFECTS", "USES", "ISA"}

ENTITIES_TO_SKIP = {"patients", "treatment", "treatments", "therapy", "patient", "rats", "children"} #Not useful information, too unspecific

# ─────────────────────────────────────────────
# PARSE A SINGLE .ann FILE
# ─────────────────────────────────────────────

def parse_txt(txt_path:str) -> str:
    with open(txt_path, 'r', encoding='utf-8') as fh:
        txt = fh.readlines()
    return txt[0]

def parse_ann(ann_path: str) -> tuple[dict, dict, dict]:
    """
    Parse a Factuality .ann file.

    Returns
    -------
    entities   : {T_id → {type, start, end, text}}
    events     : {E_id → {rel_type, trigger_T, trigger_text,
                           subject_T, object_T}}
    factuality : {E_id → label}   e.g. 'Fact', 'Uncommitted', 'CounterFact'
    """
    entities:   dict = {}
    events:     dict = {}
    factuality: dict = {}

    with open(ann_path, 'r', encoding='utf-8') as fh:
        lines = fh.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # ── Entity / term span ────────────────────────────────────
        # Format: T<id>  <SemType>  <start> <end>  <text>
        if line.startswith('T'):
            m = re.match(r'^(T\S+)\t(\S+)\s+(\d+)\s+(\d+)\t(.+)$', line)
            if m:
                tid, sem_type, start, end, text = m.groups()
                entities[tid] = {
                    'type':  sem_type,
                    'start': int(start),
                    'end':   int(end),
                    'text':  text.strip(),
                }

        # ── Event / relation ─────────────────────────────────────
        # Format: E<id>  <RelType>:<trigger_T>  Subject:<T>  Object:<T>
        elif line.startswith('E'):
            m = re.match(
                r'^(E\S+)\t(\w+):(\S+)\s+Subject:(\S+)\s+Object:(\S+)',
                line
            )
            if m:
                eid, rel_type, trigger_t, subj_t, obj_t = m.groups()
                events[eid] = {
                    'rel_type':    rel_type,
                    'trigger_T':   trigger_t,   # T-ID of the trigger span
                    'subject_T':   subj_t,       # T-ID of the subject entity
                    'object_T':    obj_t,        # T-ID of the object entity
                }

        # ── Factuality attribute ──────────────────────────────────
        # Format: A<id>  Factuality  <E_id>  <label>
        elif line.startswith('A'):
            m = re.match(r'^A\S+\tFactuality\s+(E\S+)\s+(\S+)', line)
            if m:
                eid, label = m.groups()
                factuality[eid] = label

    return entities, events, factuality


# ─────────────────────────────────────────────
# RELATION EXTRACTOR  (one file → list of rows)
# ─────────────────────────────────────────────

def determine_sentence_presence(subject_index, object_index, article_text):
    # Find all sentence-ending indices
    sentence_ends = [i for i, ch in enumerate(article_text) if ch == "."]

    # Add boundaries
    boundaries = [-1] + sentence_ends + [len(article_text)]

    # Check each sentence range
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]

        if start < subject_index < end and start < object_index < end:
            # Extract sentence (strip removes leading/trailing spaces)
            sentence = article_text[start + 1:end + 1].strip()
            return sentence

    return ''


def extract_relations(ann_path: str) -> list[dict]:
    """
    Extract all annotated relations from one .ann file.

    Each row corresponds to one event that has:
      - a Subject entity
      - an Object entity
      - a Factuality label

    Columns
    -------
    Article_id      : stem of the source file (e.g. '10048237')
    Event_id        : E-ID from the annotation (e.g. 'E4')
    Relation_type   : relation label (e.g. 'TREATS', 'PROCESS_OF')
    Subject_text    : surface text of the subject entity span
    Subject_type    : UMLS semantic type of the subject entity
    Subject_start   : character offset start of subject span
    Subject_end     : character offset end of subject span
    Object_text     : surface text of the object entity span
    Object_type     : UMLS semantic type of the object entity
    Object_start    : character offset start of object span
    Object_end      : character offset end of object span
    Trigger_text    : surface text of the trigger span (the relation anchor word)
    Trigger_type    : semantic type of the trigger span
    Factuality      : factuality label (e.g. 'Fact', 'Uncommitted', 'CounterFact')
    """
    article_id = Path(ann_path).stem
    txt_path = f"{ann_path.split('.')[0]}.txt"

    article_text = parse_txt(txt_path)
    entities, events, factuality = parse_ann(ann_path)
    rows = []
    for eid, ev in events.items():
        # Only emit events that carry a Factuality annotation
        if eid not in factuality:
            continue

        subj_t    = ev['subject_T']
        obj_t     = ev['object_T']
        trigger_t = ev['trigger_T']

        subj_info    = entities.get(subj_t,    {})
        obj_info     = entities.get(obj_t,     {})
        trigger_info = entities.get(trigger_t, {})

        relation_type = ev['rel_type']
        correlation_type = -1
        if relation_type in POSITIVE_RELATIONS:
            correlation_type = 2
        elif relation_type in NEGATIVE_RELATIONS:
            correlation_type = 0
        elif relation_type in NEUTRAL_RELATIONS:
            correlation_type = -1
        else:
            continue
        
        subj_text = subj_info.get('text',  '').strip()
        obj_text = obj_info.get('text',  '').strip()
        
        if subj_text in ENTITIES_TO_SKIP or obj_text in ENTITIES_TO_SKIP:
            continue
        
        #Extract sentence, given that subject and object are in same sentence.
        subj_start = subj_info.get('start', '')
        obj_start =  obj_info.get('start', '')
        
        evidence_sentence = determine_sentence_presence(subj_start, obj_start, article_text)            
        
        rows.append({
            'Article_id':    article_id,
            'Event_id':      eid,
            'Relation_type': ev['rel_type'],
            'Correlation_type': correlation_type,
            'Evidence_sentence': evidence_sentence,
            # Subject
            'Subject_text':  subj_info.get('text',  ''),
            'Subject_type':  subj_info.get('type',  ''),
            # Object
            'Object_text':   obj_info.get('text',  ''),
            'Object_type':   obj_info.get('type',  ''),
            # Trigger (the span that anchors the relation, e.g. 'in', 'with')
            'Trigger_text':  trigger_info.get('text', ''),
            'Trigger_type':  trigger_info.get('type', ''),
            # Factuality
            'Factuality':    factuality[eid],
        })

    return rows


# ─────────────────────────────────────────────
# FILE DISCOVERY
# ─────────────────────────────────────────────

def get_ann_files(factuality_path: str) -> list[Path]:
    """Return paths to all .ann files under factuality_path / each subdir."""
    ann_files = []
    folder = Path(factuality_path)
    if not folder.exists():
        print(f'  [ERROR] Directory not found')
    
    ann_files.extend(
        folder / f
        for f in listdir(folder)
        if isfile(join(folder, f)) and f.endswith('.ann')
    )
    return ann_files



# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

FIELDNAMES = [
    'Subject_text', 'Relation_type', 'Object_text', 'Factuality',
    'Correlation_type', 'Subject_type', 'Object_type', 
    'Trigger_text', 'Trigger_type',
    'Article_id', 'Event_id', 'Evidence_sentence'
]


def main():
    parser = argparse.ArgumentParser(
        description='Extract relations from Factuality .ann files to CSV.'
    )
    parser.add_argument(
        'ann_file', nargs='?', default=None,
        help='Optional: path to a single .ann file. '
             'Omit to process all files under FACTUALITY_PATH.'
    )
    args = parser.parse_args()

    if args.ann_file:
        ann_files = [Path(args.ann_file)]
    else:
        ann_files = get_ann_files(FACTUALITY_PATH)
        if not ann_files:
            sys.exit(
                'No .ann files found. '
                'Check FACTUALITY_PATH in the script.'
            )

    print(f'Processing {len(ann_files)} file(s) …')

    all_rows = []
    for ann_path in ann_files:
        rows = extract_relations(str(ann_path))
        all_rows.extend(rows)
        print(f'  {ann_path.name}: {len(rows)} relations')

    print(f'\nTotal relations extracted: {len(all_rows)}')

    Path('./results').mkdir(exist_ok=True)
    out_path = './results/factuality_relations_all.csv'
    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f'Results written to {out_path}')


if __name__ == '__main__':
    main()