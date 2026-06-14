"""
summarise_matches_genia.py
--------------------------
Reads a GENIA-style best matches JSON file and writes a human-readable
summary of each best match to stdout and a summary .txt file.

Run from the project root:
    python summarise_matches_genia.py
"""

import json

BEST_MATCHES_PATH = 'results/ikraph_genia_best_matches_UMLS.json'
OUTPUT_PATH       = 'results/summary_matches_GENIA_UMLS_full.txt'
CORR_TYPE         = {0: 'negative', 2: 'positive', '0': 'negative', '2': 'positive'}
ONLY_FULL    = True
RESOLVE_TIES = True   # if True, drop entries where conflicting_tie=True


def fmt_info(info: dict | None) -> str:
    """Format a resolved T-ID info dict as 'T12 "text" [SemType]', or 'no match'."""
    if info is None:
        return 'no match'
    return f'{info["tid"]} "{info["text"]}" [{info["type"]}]'


def build_summary_lines(m: dict) -> list[str]:

    if ONLY_FULL and m['match_type'] != 'full':
        return []
    if RESOLVE_TIES and m.get('conflicting_tie', False):
        return []

    parts      = m['ikraph_relation'].split('.')
    corr_type  = int(parts[2]) if len(parts) == 4 else -1
    rel_dir    = int(parts[3]) if len(parts) == 4 else 12
    corr_label = CORR_TYPE.get(corr_type, '?')

    ent1       = m['ikraph_ent1_meta']
    ent2       = m['ikraph_ent2_meta']
    prob       = m.get('ikraph_probability')
    prob_str   = f'{prob:.4f}' if prob is not None else 'N/A'
    score      = m.get('ikraph_score')

    # Direction 21 = ent2 → ent1, direction 12 = ent1 → ent2
    if rel_dir == 21:
        subj_name, obj_name = ent2['common_name'], ent1['common_name']
        subj_type, obj_type = ent2['type'],         ent1['type']
    else:
        subj_name, obj_name = ent1['common_name'], ent2['common_name']
        subj_type, obj_type = ent1['type'],         ent2['type']

    lines = [
        f"Article    : {m['article_id']}",
        f"iKraph     : {subj_name}  --[{corr_label}]-->  {obj_name}",
        f"  key      : {m['ikraph_relation']}",
        f"  types    : {subj_type} → {obj_type}",
        f"  ikraph_prob     : {prob_str}",
        f"  ikraph_score    : {score}"
    ]

    lines += [
        f"GENIA Event: {m['event_id']} [{m['event_type']}]  trigger=\"{m.get('trigger', '?')}\"",
        f"  cause    : {fmt_info(m.get('genia_cause_info'))}",
        f"  theme    : {fmt_info(m.get('genia_theme_info'))}",
        f"  {subj_name} matched : {fmt_info(m.get('ikraph_ent1_matched_to_info'))}",
        f"  {obj_name} matched  : {fmt_info(m.get('ikraph_ent2_matched_to_info'))}",
        f"  KT={m.get('genia_KT','?')}  CL={m.get('genia_CL','?')}   Polarity={m.get('genia_polarity', '?')}"

        f"  uncertainty={m.get('genia_uncertainty','?')}",
        f"  match    : {m['match_type']}  |  score={m['combined_score']:.3f}"
        f"  |  dir_ok={m['direction_ok']}",
    ]

    lines.append('-' * 80)
    return lines


def main():
    with open(BEST_MATCHES_PATH, 'r') as f:
        matches = json.load(f)
        
    records = [r for m in matches if (r := len(build_summary_lines(m))) is not 0]
    
    print(f"Input  : {len(matches)} entries")
    print(f"Output : {len(records)} records (ONLY_FULL={ONLY_FULL}, RESOLVE_TIES={RESOLVE_TIES})")

    header = f'Full iKraph → GENIA Factuality matches  ({len(records)} entries)\n' + '=' * 80
    all_lines = [header]

    for m in matches:
        all_lines.extend(build_summary_lines(m))

    output = '\n'.join(all_lines)

    print(output)

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write(output)
    print(f'\nSummary saved to: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()