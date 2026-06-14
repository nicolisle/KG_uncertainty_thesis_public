import json
import os
import re
from os import listdir
from os.path import isfile, join
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from umls_mapping import UMLSSession, cui_match_score, cui_match_score_by_id
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FACTUALITY_PATH    = 'C:\\Master_thesis\\Datasets\\FactualityData\\DATA'
IKRAPH_PATH        = 'Aggregated_PubMedRelList.json'
NER_DICT_PATH      = 'NER_ID_dict_cap_final.json'
REL_TYPE_WEIGHT    = 0.2   # bonus for matching preferred relation type
CACHE_SAVE_INTERVAL = 25   # flush UMLS cache to disk every N articles

# Direction weight removed — subject/object not reliably directed in Factuality

# iKraph correlationType → human label
CORR_TYPE = {0: 'negative', 2: 'positive'}

# iKraph relationDirection → (subject_idx, object_idx) into [ent1, ent2]
REL_DIR = {12: (0, 1), 21: (1, 0)}

# Factuality relation types grouped by iKraph polarity affinity
FACTUALITY_NEGATIVE = {'TREATS', 'INHIBITS', 'PREVENTS', 'DISRUPTS'}
FACTUALITY_POSITIVE = {'CAUSES', 'PREDISPOSES', 'ASSOCIATED_WITH', 'STIMULATES',
                       'PRODUCES', 'CONVERTS_TO', 'COMPLICATES', 'AUGMENTS'}
FACTUALITY_NEUTRAL  = {'COEXISTS_WITH', 'AFFECTS', 'PART_OF', 'ISA',
                       'LOCATION_OF', 'OCCURS_IN', 'PRECEDES', 'DIAGNOSES',
                       'INTERACTS_WITH', 'METHOD_OF', 'USES', 'PROCESS_OF'}

FACTUALITY_REL_TYPES = FACTUALITY_NEGATIVE | FACTUALITY_POSITIVE | FACTUALITY_NEUTRAL

# UMLS semantic types → iKraph entity types
SEMTYPE_TO_IKRAPH = {
    # ── Disease ───────────────────────────────────────────────────
    'DiseaseOrSyndrome':                'Disease',
    'PathologicFunction':               'Disease',
    'ClinicalAttribute':                'Disease',
    'SignOrSymptom':                    'Disease',
    'Finding':                          'Disease',
    'MentalOrBehavioralDysfunction':    'Disease',
    'NeoplasticProcess':                'Disease',
    'AcquiredAbnormality':              'Disease',
    'AnatomicalAbnormality':            'Disease',
    'CongenitalAbnormality':            'Disease',
    'CellOrMolecularDysfunction':       'Disease',
    'InjuryOrPoisoning':                'Disease',
    # ── Gene / Protein ────────────────────────────────────────────
    'GeneOrGenome':                     'Gene',
    'AminoAcidPeptideOrProtein':        'Gene',
    'Receptor':                         'Gene',
    'GeneticFunction':                  'Gene',
    # ── Chemical / Drug ───────────────────────────────────────────
    'PharmacologicSubstance':           'Chemical',
    'OrganicChemical':                  'Chemical',
    'InorganicChemical':                'Chemical',
    'NeuroreactiveSubstanceOrBiogenicAmine': 'Chemical',
    'Hormone':                          'Chemical',
    'BiologicallyActiveSubstance':      'Chemical',
    'Antibiotic':                       'Chemical',
    'Eicosanoid':                       'Chemical',
    'Steroid':                          'Chemical',
    'Lipid':                            'Chemical',
    'Carbohydrate':                     'Chemical',
    'ChemicalViewedFunctionally':       'Chemical',
    'ChemicalViewedStructurally':       'Chemical',
    'Enzyme':                           'Chemical',
    'Vitamin':                          'Chemical',
    'ClinicalDrug':                     'Chemical',
    'HazardousOrPoisonousSubstance':    'Chemical',
    # ── Anatomy ───────────────────────────────────────────────────
    'BodyPartOrganOrOrganComponent':    'Anatomy',
    'Tissue':                           'Anatomy',
    'Cell':                             'Anatomy',
    'BodySubstance':                    'Anatomy',
    'BodySystem':                       'Anatomy',
    'CellComponent':                    'Anatomy',
    'OrganOrTissueFunction':            'Anatomy',
    # ── Procedure ─────────────────────────────────────────────────
    'TherapeuticOrPreventiveProcedure': 'Procedure',
    'HealthCareActivity':               'Procedure',
    # ── Physiologic Function ──────────────────────────────────────
    'OrganismFunction':                 'Physiologic Function',
}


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


def best_match_score(candidate: str, targets: list[str]) -> float:
    if not targets:
        return 0.0
    return max(similarity(candidate, t) for t in targets)


def _resolve_tid(tid: str | None, entities: dict) -> dict | None:
    """Return {tid, text, type} for a T-ID looked up in the entities dict, or None."""
    if tid is None:
        return None
    ent = entities.get(tid)
    if ent is None:
        return None
    return {'tid': tid, 'text': ent['text'], 'type': ent['type']}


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
# PARSE FACTUALITY .ann FILE
# ─────────────────────────────────────────────

def parse_ann(ann_path: str) -> tuple[dict, dict, dict]:
    entities   = {}
    events     = {}
    factuality = {}

    with open(ann_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith('T'):
            m = re.match(r'^(T\S+)\t(\S+)\s+(\d+)\s+(\d+)\s+(.+)$', line)
            if m:
                tid, sem_type, start, end, text = m.groups()
                entities[tid] = {
                    'type':  sem_type,
                    'start': int(start),
                    'end':   int(end),
                    'text':  text.strip(),
                }

        elif line.startswith('E'):
            m = re.match(r'^(E\S+)\t(\w+):(\S+)\s+Subject:(\S+)\s+Object:(\S+)', line)
            if m:
                eid, rel_type, trigger, subj, obj = m.groups()
                events[eid] = {
                    'rel_type':  rel_type,
                    'trigger_T': trigger,
                    'subject_T': subj,
                    'object_T':  obj,
                }

        elif line.startswith('A'):
            m = re.match(r'^A\S+\tFactuality\s+(E\S+)\s+(\S+)', line)
            if m:
                eid, label = m.groups()
                factuality[eid] = label

    return entities, events, factuality


# ─────────────────────────────────────────────
# ENTITY MATCHING
# ─────────────────────────────────────────────

ENTITY_MATCH_THRESHOLD = 0.70


def entity_score(ner_entry: dict, fact_entity: dict,
                 umls_session: 'UMLSSession | None' = None) -> float:
    """
    Score how well an iKraph NER entry matches a Factuality entity span.

    When umls_session is provided, tries CUI-level matching first:
      1.0 — same CUI (same concept regardless of surface form)
      0.0 — different CUIs (definitively different concepts)
      0.5 — CUI unresolvable → falls through to lexical scoring

    Lexical fallback uses SequenceMatcher on all iKraph entity names.
    """
    if umls_session is not None:
        score_id_UMLS = cui_match_score_by_id(
                external_id    = ner_entry.get('external_id', 'NA'),
                fact_span_text = fact_entity['text'],
                ikraph_type    = ner_entry['type'],
                session        = umls_session,
        )
        
        score_official_UMLS = cui_match_score(
            ikraph_name    = ner_entry['official_name'],
            fact_span_text = fact_entity['text'],   # span text, never T-ID
            ikraph_type    = ner_entry['type'],
            session        = umls_session,
        )
        
        score_common_UMLS = cui_match_score(
            ikraph_name    = ner_entry['common_name'],
            fact_span_text = fact_entity['text'],   # span text, never T-ID
            ikraph_type    = ner_entry['type'],
            session        = umls_session,
        )
        
        best_score = max(score_id_UMLS, score_official_UMLS, score_common_UMLS)

        if best_score == 1.0:
            return 1.0   # exact concept match

    return best_match_score(fact_entity['text'], ner_entry['all_names'])


def find_best_entity_match(ner_entry: dict, entities: dict,
                            threshold: float = ENTITY_MATCH_THRESHOLD,
                            umls_session: 'UMLSSession | None' = None,
                            ) -> list[tuple[str, float]]:
    """
    Return (T_id, score) pairs for Factuality entities matching this NER entry,
    filtered by threshold.
    """
    results = []

    for tid, ent in entities.items():
        score = entity_score(ner_entry, ent, umls_session)
        if score >= threshold:
            results.append((tid, score))

    results.sort(key=lambda x: -x[1])
    return results


# ─────────────────────────────────────────────
# RELATION TYPE COMPATIBILITY
# ─────────────────────────────────────────────

def preferred_rel_types(corr_type: int) -> set[str]:
    """Return Factuality relation types that align with this iKraph correlation type."""
    if corr_type == 0:
        return FACTUALITY_NEGATIVE | FACTUALITY_NEUTRAL #We also need neutral as instead of treats we may say a drug is an inhibitor
    elif corr_type == 2:
        return FACTUALITY_POSITIVE | FACTUALITY_NEUTRAL
    return set()


# ─────────────────────────────────────────────
# CORE MAPPING FUNCTION
# ─────────────────────────────────────────────

def map_ikraph_to_factuality(
        ikraph_relation: str,
        ner_dict: dict,
        entities: dict,
        events: dict,
        factuality: dict,
        entity_threshold: float = ENTITY_MATCH_THRESHOLD,
        umls_session: 'UMLSSession | None' = None,
) -> list[dict]:
    """
    Map one iKraph relation key (e.g. '3781.4252.0.21') to Factuality events.

    Direction-agnostic: subject/object roles in Factuality are not enforced.
    Each iKraph entity is matched against both roles in every event.

    Match types (informational, recorded in output):
      'full'     — both iKraph entities found in the event (any roles)
      'partial'  — only one iKraph entity found in the event
      'reversed' — both found, but roles are swapped vs. iKraph direction

    Scoring:
      combined_score = entity_avg + REL_TYPE_WEIGHT (if rel type aligns)
      entity_avg     = mean of best scores for each iKraph entity
                       (halved if only one entity matched → partial penalty)
    """
    parts = ikraph_relation.split('.')
    if len(parts) != 4:
        print(f'Warning: unexpected iKraph relation format: {ikraph_relation}')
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

    # ── Candidate entity spans ──────────────────────────────────
    subj_candidates = find_best_entity_match(subj_meta, entities, entity_threshold, umls_session)
    obj_candidates  = find_best_entity_match(obj_meta,  entities, entity_threshold, umls_session)

    if not subj_candidates and not obj_candidates:
        return []

    subj_scores = {t: s for t, s in subj_candidates}
    obj_scores  = {t: s for t, s in obj_candidates}
    subj_tids   = set(subj_scores)
    obj_tids    = set(obj_scores)

    pref_rels = preferred_rel_types(corr_type)

    # ── Score each Factuality event ─────────────────────────────
    matches = []
    for eid, event in events.items():
        if eid not in factuality:
            continue

        s_tid = event['subject_T']
        o_tid = event['object_T']
        
        rel_type_ok = event['rel_type'] in pref_rels
        if not rel_type_ok and pref_rels:
            continue  # skip events with non-aligned relation types when we have a preference

        # Check all four role combinations (direction-agnostic)
        s_as_subj = subj_scores.get(s_tid, 0.0)
        o_as_obj  = obj_scores.get(o_tid,  0.0)
        s_as_obj  = obj_scores.get(s_tid,  0.0)
        o_as_subj = subj_scores.get(o_tid, 0.0)

        best_subj_score = max(s_as_subj, o_as_subj)
        best_obj_score  = max(o_as_obj,  s_as_obj)

        if best_subj_score == 0.0 and best_obj_score == 0.0:
            continue

        # ── Which T-ID matched each iKraph entity? ──────────────
        if best_subj_score > 0:
            ent1_matched_T = s_tid if s_as_subj >= o_as_subj else o_tid
        else:
            ent1_matched_T = None

        if best_obj_score > 0:
            ent2_matched_T = o_tid if o_as_obj >= s_as_obj else s_tid
        else:
            ent2_matched_T = None

        # ── Match type ──────────────────────────────────────────
        both_matched = best_subj_score > 0 and best_obj_score > 0
        correct_dir  = s_as_subj > 0 and o_as_obj > 0
        reversed_dir = s_as_obj  > 0 and o_as_subj > 0

        if both_matched:
            match_type = 'reversed' if (reversed_dir and not correct_dir) else 'full'
        else:
            match_type = 'partial'

        direction_ok = s_tid in subj_tids and o_tid in obj_tids

        # ── Scoring ─────────────────────────────────────────────
        if both_matched:
            entity_avg = (best_subj_score + best_obj_score) / 2.0
        else:
            entity_avg = max(best_subj_score, best_obj_score) / 2.0

        rel_type_match = event['rel_type'] in preferred_rel_types(corr_type) - FACTUALITY_NEUTRAL
        combined    = entity_avg + (REL_TYPE_WEIGHT if rel_type_match else 0.0)

        matches.append({
            'ikraph_relation': ikraph_relation,
            'event_id':        eid,
            'factuality_label':factuality[eid],
            'rel_type':        event['rel_type'],
            'match_type':      match_type,
            'direction_ok':    direction_ok,
            'ent1_score':      round(best_subj_score, 3),
            'ent2_score':      round(best_obj_score,  3),
            'combined_score':  round(combined, 3),
            'factuality_sub_info':         _resolve_tid(s_tid, entities),
            'factuality_obj_info':         _resolve_tid(o_tid, entities),
            'ikraph_ent1_meta': {k: v for k, v in ent1_meta.items() if k != 'all_names'},
            'ikraph_ent2_meta': {k: v for k, v in ent2_meta.items() if k != 'all_names'},
            'ikraph_ent1_matched_to_info': _resolve_tid(ent1_matched_T, entities),
            'ikraph_ent2_matched_to_info': _resolve_tid(ent2_matched_T, entities),
        })

    matches.sort(key=lambda x: -x['combined_score'])
    return matches


# ─────────────────────────────────────────────
# FILE-LEVEL PROCESSING
# ─────────────────────────────────────────────

def process_article(
        article_id: str,
        ikraph_relations: list[str],
        factuality_data_path: str,
        ner_dict: dict,
        relation_probability_score_dict: dict,
        entity_threshold: float = ENTITY_MATCH_THRESHOLD,
        umls_session: 'UMLSSession | None' = None,
) -> list[dict]:
    ann_file = None
    for subdir in ('Factuality_Test', 'Factuality_Train'):
        candidate = os.path.join(factuality_data_path, subdir, f'{article_id}.ann')
        if os.path.exists(candidate):
            ann_file = candidate
            break

    if ann_file is None:
        return []

    entities, events, factuality = parse_ann(ann_file)

    all_matches = []
    for rel in ikraph_relations:
        matches = map_ikraph_to_factuality(
            rel, ner_dict, entities, events, factuality, entity_threshold, umls_session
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

def get_factuality_articles(factuality_data_path):
    paths = ['Factuality_Test', 'Factuality_Train']
    all_articles = set()
    for path in paths:
        current_path = os.path.join(factuality_data_path, path)
        files = [f for f in listdir(current_path)
                 if isfile(join(current_path, f)) and f.endswith('.txt')]
        all_articles.update(f.split('.')[0] for f in files)
    return all_articles


def get_ikraph_articles(ikraph_path):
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
            relation_probability_score_dict[(article_id, relation)] = (probability, score)
    return dict(articleID_relation_dict), relation_probability_score_dict


def get_factuality_distribution(factuality_data_path, overlapping_articles):
    paths = ['Factuality_Test', 'Factuality_Train']
    factuality_counter = Counter()
    for path in paths:
        current_path = os.path.join(factuality_data_path, path)
        for article_id in overlapping_articles:
            ann_file = os.path.join(current_path, f'{article_id}.ann')
            if os.path.exists(ann_file):
                with open(ann_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.startswith('A'):
                            parts = line.strip().split()
                            if len(parts) >= 3:
                                factuality_counter[parts[-1]] += 1
    return factuality_counter


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print('Loading NER dictionary...')
    ner_dict = load_ner_dict(NER_DICT_PATH)
    print(f'  {len(ner_dict)} entities loaded.')

    print('Loading iKraph article-relation index...')
    ikraph_article_relation_dict, relation_probability_score_dict = get_ikraph_articles(IKRAPH_PATH)
    ikraph_articles = set(ikraph_article_relation_dict.keys())

    print('Finding Factuality articles...')
    factuality_articles = get_factuality_articles(FACTUALITY_PATH)
    overlap = factuality_articles.intersection(ikraph_articles)
    sorted_overlap = sorted(overlap)

    print(f'  Factuality articles : {len(factuality_articles)}')
    print(f'  iKraph articles     : {len(ikraph_articles)}')
    print(f'  Overlap             : {len(overlap)}')

    factuality_dist = get_factuality_distribution(FACTUALITY_PATH, overlap)
    print('\nFactuality label distribution in overlapping articles:')
    for label, count in factuality_dist.items():
        print(f'  {label}: {count}')

    # Initialise UMLS session (handles auth + disk cache automatically).
    # Set UMLS_API_KEY environment variable or edit umls_mapping.py before running.
    print('\nInitialising UMLS session...')
    umls_session = UMLSSession()
    print(f'  UMLS cache loaded: {umls_session.cache_size} entries')

    print('\nMapping iKraph relations → Factuality events...')
    all_results = []

    # ── Progress bar or plain loop ────────────────────────────────
    iterator = (
        tqdm(enumerate(sorted_overlap, start=1),
             total=len(sorted_overlap),
             desc='Articles',
             unit='article',
             dynamic_ncols=True)
    )

    for idx, article_id in iterator:
        relations = ikraph_article_relation_dict[article_id]
        matches   = process_article(
            article_id, relations, FACTUALITY_PATH, ner_dict,
            relation_probability_score_dict, umls_session=umls_session,
        )
        all_results.extend(matches)

        # ── Periodic UMLS cache flush ─────────────────────────────
        if idx % CACHE_SAVE_INTERVAL == 0:
            umls_session.save_cache()
            tqdm.write(
                    f'  [article {idx}/{len(sorted_overlap)}] '
                    f'cache saved ({umls_session.cache_size} entries), '
                    f'{len(all_results)} matches so far'
                )

    # Final cache save
    umls_session.save_cache()
    print('UMLS cache saved.')

    # ── Summary ──────────────────────────────────────────────────
    print(f'\n{"─"*60}')
    print(f'Total relation-event pairs: {len(all_results)}')

    if all_results:
        print('\nBy factuality label:')
        for label, cnt in Counter(m['factuality_label'] for m in all_results).items():
            print(f'  {label}: {cnt}')

        print('\nBy match type:')
        for mtype, cnt in Counter(m['match_type'] for m in all_results).items():
            print(f'  {mtype}: {cnt}')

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

        # Annotate each best match with conflicting_tie flag:
        # True only if 2+ events tied on score AND they have distinct factuality labels
        for key, best_match in best_per_relation.items():
            tied_events = tied_per_relation[key]
            if len(tied_events) > 1:
                tied_labels = {e['factuality_label'] for e in tied_events}
                best_match['conflicting_tie'] = len(tied_labels) > 1
            else:
                best_match['conflicting_tie'] = False

        tied_keys = {k: v for k, v in tied_per_relation.items() if len(v) > 1}
        n_tied    = len(tied_keys)
        n_total   = len(best_per_relation)

        print(f'\nUnique (article, relation) pairs with ≥1 match: {n_total}')
        print(f'Pairs with tied best score                     : {n_tied} '
              f'({100 * n_tied / n_total:.1f}%)')

        if tied_keys:
            tie_label_counts = Counter(
                len({e['factuality_label'] for e in evs})
                for evs in tied_keys.values()
            )
            print('  Tied pairs by number of distinct factuality labels among tied events:')
            for n_labels, count in sorted(tie_label_counts.items()):
                print(f'    {n_labels} distinct label(s): {count} pair(s)')

        with open('./results/ikraph_factuality_matches_UMLS_lexical.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        print('Full results → results/ikraph_factuality_matches_UMLS_lexical.json')

        with open('./results/ikraph_factuality_best_matches_UMLS_lexical.json', 'w') as f:
            json.dump(list(best_per_relation.values()), f, indent=2)
        print('Best matches → results/ikraph_factuality_best_matches_UMLS_lexical.json')