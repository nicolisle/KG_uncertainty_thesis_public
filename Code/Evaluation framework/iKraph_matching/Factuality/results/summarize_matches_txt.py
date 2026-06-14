"""
summarise_matches.py
--------------------
Reads ikraph_factuality_best_matches.json and writes a human-readable
summary of each best match to stdout and summary_matches.txt.

Entity text and types are now embedded in the match records, so no
.ann files need to be loaded here.

Run from the project root:
    python summarise_matches.py
"""

import json

BEST_MATCHES_PATH = 'results/ikraph_factuality_best_matches_UMLS_lexical.json'
OUTPUT_PATH       = 'results/summary_matches_factuality_UMLS_lexical_full.txt'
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
        f"  prob     : {prob_str}",
        f"  score    : {score}"
    ]

    lines += [
        f"Factuality : {m['event_id']} [{m['rel_type']}]",
        f"  subject  : {fmt_info(m.get('factuality_sub_info'))}",
        f"  object   : {fmt_info(m.get('factuality_obj_info'))}",
        f"  {subj_name} matched : {fmt_info(m.get('ikraph_ent1_matched_to_info'))}",
        f"  {obj_name} matched  : {fmt_info(m.get('ikraph_ent2_matched_to_info'))}",
        f"  label    : {m['factuality_label']}",
        f"  match    : {m['match_type']}  |  score={m['combined_score']:.3f}"
        f"  |  dir_ok={m['direction_ok']}",
    ]

    lines.append('-' * 80)
    return lines


def main():
    with open(BEST_MATCHES_PATH, 'r') as f:
        matches = json.load(f)

    all_lines = []
    for m in matches:
        all_lines.extend(build_summary_lines(m))

    n_records = sum(1 for m in matches if build_summary_lines(m))
    header = (f'Best iKraph → Factuality matches  ({n_records} records)\n' + '=' * 80)

    output = '\n'.join([header] + all_lines)

    print(f"Input  : {len(matches)} entries")
    print(f"Output : {n_records} records (ONLY_FULL={ONLY_FULL}, RESOLVE_TIES={RESOLVE_TIES})")

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write(output)
    print(f'Summary saved to: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()