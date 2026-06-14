"""
summary_matches_genia_json.py
-----------------------------
Reads ikraph_genia_best_matches.json and writes a structured JSON
summary of each best match.

Run from the project root:
    python summary_matches_genia_json.py
"""

import json

BEST_MATCHES_PATH = 'results/ikraph_genia_best_matches_UMLS.json'
OUTPUT_PATH       = 'results/summary_matches_genia_UMLS_full.json'
CORR_TYPE         = {0: 'negative', 2: 'positive', '0': 'negative', '2': 'positive'}
ONLY_FULL         = True
RESOLVE_TIES      = True   # if True, drop entries where conflicting_tie=True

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

def build_record(m: dict) -> dict | None:
    if ONLY_FULL and m['match_type'] != 'full':
        return None
    if RESOLVE_TIES and m.get('conflicting_tie', False):
        return None

    parts      = m['ikraph_relation'].split('.')
    corr_type  = int(parts[2]) if len(parts) == 4 else -1
    rel_dir    = int(parts[3]) if len(parts) == 4 else 12
    corr_label = CORR_TYPE.get(corr_type, '?')

    ent1 = m['ikraph_ent1_meta']
    ent2 = m['ikraph_ent2_meta']
    prob = m.get('ikraph_probability')
    score = m.get('ikraph_score')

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

    # Derive factuality label from CL (takes precedence) or uncertainty
    cl          = m.get('genia_CL', '')
    uncertainty = m.get('genia_uncertainty', '')
    
    factuality_label = genia_factuality_label(cl, uncertainty)

    return {
        # ── Article / relation identity ────────────────────────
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

        # ── GENIA event ────────────────────────────────────────
        "event_id":              m.get('event_id'),
        "event_type":            m.get('event_type'),
        "trigger":               m.get('trigger'),
        "cause_tid":             m.get('cause_tid'),
        "theme_tid":             m.get('theme_tid'),
        "genia_cause":           m.get('genia_cause_info'),   # {tid, text, type} or None
        "genia_theme":           m.get('genia_theme_info'),   # {tid, text, type} or None

        # ── GENIA confidence annotations ───────────────────────
        "genia_KT":              m.get('genia_KT'),
        "genia_polarity":        m.get('genia_polarity'),
        "genia_CL":              cl,
        "genia_uncertainty":     uncertainty,
        "factuality_label":      factuality_label,

        # ── Entity match results ───────────────────────────────
        "subject_matched_to":    subj_matched,   # {tid, text, type} or None
        "object_matched_to":     obj_matched,    # {tid, text, type} or None

        # ── Match quality ──────────────────────────────────────
        "match_type":            m['match_type'],
        "combined_score":        m['combined_score'],
        "direction_ok":          m['direction_ok'],
        "ent1_score":            m.get('ent1_score'),
        "ent2_score":            m.get('ent2_score'),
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