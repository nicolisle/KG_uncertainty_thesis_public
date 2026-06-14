"""
summarise_matches.py
--------------------
Reads ikraph_factuality_best_matches.json and writes a structured JSON
summary of each best match.

Each output record contains all the same fields as the human-readable
summary, structured as a flat JSON object for easy downstream processing.

Run from the project root:
    python summarise_matches.py
"""

import json

BEST_MATCHES_PATH = 'results/ikraph_factuality_best_matches_UMLS_lexical.json'
OUTPUT_PATH       = 'results/summary_matches_factuality_UMLS_lexical_full.json'
CORR_TYPE         = {0: 'negative', 2: 'positive', '0': 'negative', '2': 'positive'}
ONLY_FULL         = True
RESOLVE_TIES      = True   # if True, drop entries where conflicting_tie=True


def build_record(m: dict) -> dict | None:
    if ONLY_FULL and m['match_type'] != 'full':
        return None
    if RESOLVE_TIES and m.get('conflicting_tie', False):
        return None

    parts      = m['ikraph_relation'].split('.')
    corr_type  = int(parts[2]) if len(parts) == 4 else -1
    rel_dir    = int(parts[3]) if len(parts) == 4 else 12
    corr_label = CORR_TYPE.get(corr_type, '?')

    ent1       = m['ikraph_ent1_meta']
    ent2       = m['ikraph_ent2_meta']
    prob       = m.get('ikraph_probability')
    score      = m.get('ikraph_score')

    # Direction 21 = ent2 → ent1, direction 12 = ent1 → ent2
    if rel_dir == 21:
        subj_name, obj_name = ent2['common_name'], ent1['common_name']
        subj_type, obj_type = ent2['type'],         ent1['type']
        subj_matched = m.get('ikraph_ent2_matched_to_info')
        obj_matched  = m.get('ikraph_ent1_matched_to_info')
    else:
        subj_name, obj_name = ent1['common_name'], ent2['common_name']
        subj_type, obj_type = ent1['type'],         ent2['type']
        subj_matched = m.get('ikraph_ent1_matched_to_info')
        obj_matched  = m.get('ikraph_ent2_matched_to_info')

    return {
        # ── Article / relation identity ───────────────────────
        "article_id":            m['article_id'],
        "ikraph_relation_key":   m['ikraph_relation'],
        "ikraph_relation_label": f"{subj_name}  --[{corr_label}]-->  {obj_name}",
        "correlation_type":      corr_label,
        "relation_direction":    rel_dir,

        # ── iKraph entity metadata ─────────────────────────────
        "ikraph_subject_name":   subj_name,
        "ikraph_subject_type":   subj_type,
        "ikraph_object_name":    obj_name,
        "ikraph_object_type":    obj_type,
        "ikraph_probability":    prob,
        "ikraph_score":          score,

        # ── Factuality event ───────────────────────────────────
        "event_id":              m.get('event_id'),
        "event_rel_type":        m.get('rel_type'),
        "factuality_subject":    m.get('factuality_sub_info'),   # {tid, text, type} or None
        "factuality_object":     m.get('factuality_obj_info'),   # {tid, text, type} or None

        # ── Entity match results ───────────────────────────────
        "subject_matched_to":    subj_matched,   # {tid, text, type} or None
        "object_matched_to":     obj_matched,    # {tid, text, type} or None

        # ── Match quality ──────────────────────────────────────
        "factuality_label":      m['factuality_label'],
        "match_type":            m['match_type'],
        "combined_score":        m['combined_score'],
        "direction_ok":          m['direction_ok'],
    }


def main():
    with open(BEST_MATCHES_PATH, 'r') as f:
        matches = json.load(f)

    records = [r for m in matches if (r := build_record(m)) is not None]

    print(f"Input  : {len(matches)} entries")
    print(f"Output : {len(records)} records (ONLY_FULL={ONLY_FULL}, RESOLVE_TIES={RESOLVE_TIES})")

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Saved  : {OUTPUT_PATH}")


if __name__ == '__main__':
    main()