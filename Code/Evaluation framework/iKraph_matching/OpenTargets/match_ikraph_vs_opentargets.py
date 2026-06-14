"""
iKraph → Open Targets: Drug↔Disease relation matching
=======================================================
For each iKraph relation:
  1. Check it is a Drug ↔ Disease relation
  2. Map both entities to IDs usable by Open Targets
     - Drug   : MESH or PubChem → ChEMBL  (via UniChem)
     - Disease: MESH or UMLS   → EFO     (via OT disease Parquet)
  3. Record the relation direction and correlation type
  4. Check whether this relation exists in Open Targets (approved, phase 4 only)

Files to download
-----------------
# Open Targets 25.03
aws s3 sync --no-sign-request s3://opentargets-platform-25-03/output/indication/  opentargets/drug_indication/
aws s3 sync --no-sign-request s3://opentargets-platform-25-03/output/disease/     opentargets/disease/

# UniChem: ChEMBL <-> MeSH
Invoke-WebRequest -Uri "https://ftp.ebi.ac.uk/pub/databases/chembl/UniChem/data/wholeSourceMapping/src_id1/src1src8.txt.gz" -OutFile "unichem_mesh.txt.gz"

# UniChem: ChEMBL <-> PubChem
Invoke-WebRequest -Uri "https://ftp.ebi.ac.uk/pub/databases/chembl/UniChem/data/wholeSourceMapping/src_id1/src1src22.txt.gz" -OutFile "unichem_pubchem.txt.gz"
"""

import json
import os
import pandas as pd
from collections import Counter, defaultdict

import requests
from tqdm import tqdm
import sqlite3
import re

# ── Paths ──────────────────────────────────────────────────────────────────────

IKRAPH_PATH          = 'Aggregated_PubMedRelList.json'
NER_DICT_PATH        = 'NER_ID_dict_cap_final.json'

OT_INDICATION_PATH   = 'C:\\Master_thesis\\Datasets\\OpenTargets\\opentargets\\drug_indication'
OT_DISEASE_PATH      = 'C:\\Master_thesis\\Datasets\\OpenTargets\\opentargets\\disease'

UNICHEM_MESH_PATH    = './mappings/chEMBL_to_MeSH.csv' #Mapping files
UNICHEM_PUBCHEM_PATH = './mappings/chEMBL_PubChem.txt.gz' #Mapping files
CHEMBL_SQLITE_PATH = 'C:\\Master_thesis\\Datasets\\chembl_name_lookup\\chembl_36.db'   # adjust path
MIN_PHASE = 2  # minimum phase to classify a pair as "in Open Targets"
REQUIRE_CHEMICAL_IS_DRUG = True

OUTPUT_PATH          = f'results/ikraph_drug_disease_opentargets_REQUIRE_CHEMICAL_IS_DRUG_{REQUIRE_CHEMICAL_IS_DRUG}.json'


# ── Load iKraph ────────────────────────────────────────────────────────────────

def load_ikraph(path):
    """Returns: relation_key -> list of article dicts."""
    with open(path, 'r') as f:
        data = json.load(f)
    result = {}
    for relation_key, arrays in data.items():
        articles = [
            {
                'article_id':       arr[0],
                'probability':      arr[1],
                'score':            arr[2],
                'publication_date': arr[3],
            }
            for arr in arrays
        ]
        articles.sort(key=lambda x: x['probability'], reverse=True)
        result[relation_key] = articles
    return result


def parse_relation_key(relation_key):
    """
    '41267.444807.2.12' ->
        entity1_id  = '41267'
        entity2_id  = '444807'
        correlation = 'positive'  (0=negative, 2=positive)
        direction   = '1->2'      (12=entity1->entity2, 21=entity2->entity1)
    """
    parts       = relation_key.split('.')
    entity1_id  = parts[0]
    entity2_id  = parts[1]
    correlation = 'positive' if int(parts[2]) == 2 else 'negative'
    direction   = '1->2' if parts[3] == '12' else '2->1'
    return entity1_id, entity2_id, correlation, direction


def load_ner_dict(path):
    with open(path, 'r') as f:
        data = json.load(f)
    if isinstance(data, list):
        return {entry['biokdeid']: entry for entry in data}
    return data


# ── Step 1: Identify drug and disease entity ───────────────────────────────────

def get_drug_and_disease(entity1_info, entity2_info):
    """
    If one entity is a Chemical/Drug and the other is a Disease,
    returns (drug_info, disease_info). Otherwise returns (None, None).
    """
    def is_drug(e):
        return e.get('type', '').lower() == 'chemical' or \
               e.get('subtype', '').lower() == 'drug'

    def is_disease(e):
        return e.get('type', '').lower() == 'disease'

    if is_drug(entity1_info) and is_disease(entity2_info):
        return entity1_info, entity2_info
    if is_drug(entity2_info) and is_disease(entity1_info):
        return entity2_info, entity1_info

    return None, None


# ── Step 2: Map entity IDs to Open Targets IDs ────────────────────────────────

def build_drug_to_chembl(mesh_path, pubchem_path):
    """Loads UniChem mapping files. Returns (mesh_to_chembl, pubchem_to_chembl)."""
    def load(path, key_col, val_col):
        mapping = {}
        try:
            df = pd.read_csv(path, sep='\t' if path == UNICHEM_PUBCHEM_PATH else ',', compression='gzip' if path.endswith('.gz') else None,
                             header=1, names=[val_col, key_col], dtype=str)
            
            for _, row in tqdm(df.iterrows(), total=len(df)):
                k = str(row[key_col]).strip()
                v = str(row[val_col]).strip()
                if k and v:
                    mapping[k] = v
        except FileNotFoundError:
            print(f"  [WARN] Not found: {path}")
        return mapping

    print("  Loading drug->ChEMBL mappings...")
    print(f"    MeSH->ChEMBL from: {mesh_path}")
    mesh_to_chembl    = load(mesh_path,    key_col='mesh_id',    val_col='chembl_id')
    print(f"    PubChem->ChEMBL from: {pubchem_path}")
    pubchem_to_chembl = load(pubchem_path, key_col='pubchem_cid', val_col='chembl_id')
    print(f"    MeSH->ChEMBL:    {len(mesh_to_chembl):,}")
    print(f"    PubChem->ChEMBL: {len(pubchem_to_chembl):,}")
    return mesh_to_chembl, pubchem_to_chembl


def build_disease_to_efo(disease_path):
    """Reads OT disease Parquet xrefs. Returns (mesh_to_efo, umls_to_efo)."""
    print("  Loading disease->EFO mappings...")
    mesh_to_efo = {}
    umls_to_efo = {}
    try:
        df = pd.read_parquet(disease_path, columns=['id', 'dbXRefs'])
        for _, row in tqdm(df.iterrows(), total=len(df)):
            efo_id = row['id']
            xrefs  = row['dbXRefs']
            if xrefs is None:
                continue
            try:
                if len(xrefs) == 0:
                    continue
            except TypeError:
                continue
            for xref in xrefs:
                if not isinstance(xref, str) or ':' not in xref:
                    continue
                prefix, value = xref.split(':', 1)
                if prefix == 'MeSH' or prefix == 'MESH':
                    mesh_to_efo[value] = efo_id
                elif prefix == 'UMLS':
                    umls_to_efo[value] = efo_id
                elif prefix == 'MONDO':
                    pass #TODO
                
    except Exception as e:
        print(f"  [WARN] Could not load disease Parquet: {e}")
    print(f"    MeSH->EFO:  {len(mesh_to_efo):,}")
    print(f"    UMLS->EFO:  {len(umls_to_efo):,}")
    return mesh_to_efo, umls_to_efo

# ── Local name-based fallback lookups ─────────────────────────────────────────
# These are called when an entity has no usable ID (raw_id is NA or missing).

import sqlite3
import re

def build_name_to_chembl(chembl_sqlite_path: str) -> dict:
    """
    Builds a lowercase name -> ChEMBL ID dict from the ChEMBL SQLite dump.
    Covers both preferred names (molecule_dictionary.pref_name) and
    all synonyms (molecule_synonyms.synonyms).

    Download:
        curl -O https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_36_sqlite.tar.gz
        tar -xzf chembl_35_sqlite.tar.gz
    """
    print(f"  Building name->ChEMBL index from {chembl_sqlite_path} ...")
    name_to_chembl = {}
    conn = sqlite3.connect(chembl_sqlite_path)

    # Preferred names
    for chembl_id, pref_name in conn.execute(
        "SELECT chembl_id, pref_name FROM molecule_dictionary WHERE pref_name IS NOT NULL"
    ):
        name_to_chembl[pref_name.lower().strip()] = chembl_id

    # All synonyms (trade names, INNs, etc.)
    for chembl_id, synonym in conn.execute(
        """
        SELECT md.chembl_id, ms.synonyms
        FROM molecule_synonyms ms
        JOIN molecule_dictionary md ON ms.molregno = md.molregno
        WHERE ms.synonyms IS NOT NULL
        """
    ):
        key = synonym.lower().strip()
        if key not in name_to_chembl:          # pref_name takes priority
            name_to_chembl[key] = chembl_id

    conn.close()
    print(f"    name->ChEMBL entries: {len(name_to_chembl):,}")
    return name_to_chembl


def build_name_to_efo(disease_path: str) -> dict:
    """
    Builds a lowercase name -> EFO ID dict from the Open Targets disease Parquet.
    Covers the primary 'name' field and all entries in the 'synonyms' struct,
    which contains lists under keys like 'hasExactSynonym', 'hasBroadSynonym', etc.

    This reuses the same Parquet you already download for build_disease_to_efo(),
    so no extra files are needed.
    """
    print(f"  Building name->EFO index from {disease_path} ...")
    name_to_efo = {}

    df = pd.read_parquet(disease_path, columns=['id', 'name', 'synonyms'])

    for _, row in df.iterrows():
        efo_id = row['id']

        # Primary name
        if isinstance(row['name'], str):
            name_to_efo[row['name'].lower().strip()] = efo_id

        # Synonyms struct: each value is a list of strings
        syns = row['synonyms']
        if syns is None:
            continue
        # Depending on Parquet schema this may be a dict or a struct-like object
        try:
            if hasattr(syns, 'items'):
                syn_lists = syns.values()
            else:
                syn_lists = [syns]  # fallback: treat as flat iterable
            for syn_list in syn_lists:
                if syn_list is None:
                    continue
                for syn in syn_list:
                    if isinstance(syn, str):
                        key = syn.lower().strip()
                        if key not in name_to_efo:
                            name_to_efo[key] = efo_id
        except Exception:
            pass

    print(f"    name->EFO entries: {len(name_to_efo):,}")
    return name_to_efo


def _normalize_name(name: str) -> str:
    """Lower-case, collapse whitespace, strip punctuation for fuzzy matching."""
    name = name.lower().strip()
    name = re.sub(r'[^\w\s]', '', name)   # remove punctuation
    name = re.sub(r'\s+', ' ', name)
    return name

def try_drug_name_lookup(entity_info):
        official_name = entity_info.get('official name', '')
        common_name = entity_info.get('common name', '')
        
        if (common_name or official_name) and name_to_chembl:
            chembl_official = name_to_chembl.get(official_name) if official_name else None
            chembl_common = name_to_chembl.get(common_name) if common_name else None
            if chembl_official:
                return chembl_official, 'name->ChEMBL'
            if chembl_common:
                return chembl_common, 'name->ChEMBL'   
            
            chembl_official = name_to_chembl.get(_normalize_name(official_name)) if official_name else None
            chembl_common = name_to_chembl.get(_normalize_name(common_name)) if common_name else None
            if chembl_official:
                return chembl_official, 'name_normalized->ChEMBL'
            if chembl_common:
                return chembl_common, 'name_normalized->ChEMBL'
          
        failure_counts['id_NA_or_prefix_not_supported'] += 1
        return None, 'no_id'

def try_disease_name_lookup(entity_info):
    official_name = entity_info.get('official name', '')
    common_name = entity_info.get('common name', '')
    
    
    
    if (common_name or official_name) and name_to_efo:
        print("TRYING DISEASE NAME LOOKUP, name_to_efo nonempty")

        efo_official = name_to_efo.get(official_name) if official_name else None
        efo_common = name_to_efo.get(common_name) if common_name else None
        if efo_official:
            return efo_official, 'name->EFO'
        if efo_common:
            return efo_common, 'name->EFO'   
        
        efo_official = name_to_efo.get(_normalize_name(official_name)) if official_name else None
        efo_common = name_to_efo.get(_normalize_name(common_name)) if common_name else None
        if efo_official:
            return efo_official, 'name_normalized->EFO'
        if efo_common:
            return efo_common, 'name_normalized->EFO'
        
    failure_counts['id_NA_or_prefix_not_supported'] += 1
    return None, 'no_id'
    

def map_drug(entity_info, mesh_to_chembl, pubchem_to_chembl, name_to_chembl, failure_counts):
    """
    Tries to find a ChEMBL ID for a drug entity.
    Returns (chembl_id, method) on success, or (None, failure_reason) on failure.
    """
    
    raw_id = entity_info.get('id', '')
    if not raw_id or raw_id == 'NA' or ':' not in raw_id: #Fall back on name lookup
        return try_drug_name_lookup(entity_info)

    prefix, value = raw_id.split(':', 1)
    
    if prefix not in ['MESH', 'MeSH', 'PubChem']:
        return try_drug_name_lookup(entity_info)

    if prefix == 'MESH' or prefix=='MeSH':
        chembl = mesh_to_chembl.get(value)
        if chembl:
            return chembl, 'MESH->ChEMBL'
        else:
            chembl, error = try_drug_name_lookup(entity_info)
            if chembl:
                return chembl, error
            else:
                failure_counts['id_map_failed: MeSH->ChEMBL'] += 1
                return None, f'MESH_not_in_UniChem'

    if prefix == 'PubChem':
        cid    = value.replace('CID', '')
        chembl = pubchem_to_chembl.get(cid)
        if chembl:
            return chembl, 'PubChem->ChEMBL'
        else:
            chembl, error = try_drug_name_lookup(entity_info)
            if chembl:
                return chembl, error
            else:
                failure_counts['id_map_failed: PubChem->ChEMBL'] += 1
                return None, f'PubChem_not_in_UniChem'
        

def map_disease(entity_info, mesh_to_efo, umls_to_efo, name_to_efo, failure_counts):
    """
    Tries to find an EFO ID for a disease entity.
    Returns (efo_id, method) on success, or (None, failure_reason) on failure.
    """
    raw_id = entity_info.get('id', '')
    if not raw_id or raw_id == 'NA' or ':' not in raw_id: #Fall back on name lookup
        return try_disease_name_lookup(entity_info)


    prefix, value = raw_id.split(':', 1)
    if prefix not in ['MESH', 'MeSH', 'UMLS']:
        
        return try_disease_name_lookup(entity_info)

    if prefix == 'MESH' or prefix == 'MeSH':
        efo = mesh_to_efo.get(value)
        if efo:
            return efo, 'MESH->EFO'
        else:
            efo, error = try_disease_name_lookup(entity_info)
            if efo:
                return efo, error
            else:
                return None, f'MESH_not_in_OT' #If this fails it may be due to the MeSH/UMLS not being in the mapping file
            #, but if it is not in the mapping file it is because this disease is not in the approved list.

    if prefix == 'UMLS':
        efo = umls_to_efo.get(value)
        if efo:
            return efo, 'UMLS->EFO'
        else:
            efo, error = try_disease_name_lookup(entity_info)
            if efo:
                return efo, error
            else:
                return None, f'UMLS_not_in_OT' 


# ── Step 4: Build Open Targets approved indication index ──────────────────────

def build_approved_indication_index(indication_path):
    """
    Loads OT indication Parquet.
    Returns a dict mapping (chembl_id, efo_id) -> max_phase (highest phase seen across all rows).
    """
    indication_index = {}

    if not os.path.exists(indication_path):
        print(f"  [WARN] Path not found: {indication_path}")
        return indication_index

    df = pd.read_parquet(indication_path)
    for _, row in df.iterrows():
        chembl_id   = row.get('id', '')
        indications = row.get('indications')

        if indications is None or (hasattr(indications, '__len__') and len(indications) == 0):
            continue
        if not hasattr(indications, '__iter__') or isinstance(indications, str):
            continue

        for ind in indications:
            if not isinstance(ind, dict):
                continue
            efo_id    = ind.get('disease', '') or ind.get('efoId', '')
            max_phase = ind.get('maxPhaseForIndication')
            if chembl_id and efo_id and max_phase is not None:
                key = (chembl_id, efo_id)
                # Keep the highest phase seen for this pair
                if key not in indication_index or max_phase > indication_index[key]:
                    indication_index[key] = max_phase

    print(f"    Drug-disease pairs in OT: {len(indication_index):,}")
    return indication_index

def get_id_prefix_distribution(pairs):
    """
    Compute distribution of disease ID prefixes (e.g. HP, EFO, MONDO)
    from a set of (chembl_id, disease_id) tuples.

    Parameters
    ----------
    pairs : set of tuple(str, str)

    Returns
    -------
    Counter
        Counts per prefix
    """
    prefix_counts = Counter()

    for _, disease_id in pairs:
        if not disease_id:
            continue

        # Split on first underscore
        prefix = disease_id.split('_', 1)[0]
        prefix_counts[prefix] += 1

    return prefix_counts

# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    failure_counts = defaultdict(int)
    print("Loading iKraph...")
    relation_articles = load_ikraph(IKRAPH_PATH)
    print(f"  {len(relation_articles):,} total relations")

    print("Loading NER dictionary...")
    ner_dict = load_ner_dict(NER_DICT_PATH)
    print(f"  {len(ner_dict):,} entities")
    
    print("Building name-based fallback indexes...")
    name_to_chembl = build_name_to_chembl(CHEMBL_SQLITE_PATH)
    name_to_efo    = build_name_to_efo(OT_DISEASE_PATH)       

    print("Building Open Targets index...")
    mesh_to_chembl, pubchem_to_chembl = build_drug_to_chembl(UNICHEM_MESH_PATH, UNICHEM_PUBCHEM_PATH)
    mesh_to_efo, umls_to_efo          = build_disease_to_efo(OT_DISEASE_PATH)
    
    print("Building Open Targets indication index...")
    ot_indication_index = build_approved_indication_index(OT_INDICATION_PATH)
    
    #prefix_dist = get_id_prefix_distribution(approved_pairs)
    #print(prefix_dist)        

    print("Processing relations...")
    results = []
    counts  = defaultdict(int)

    for relation_key, articles in tqdm(relation_articles.items()):

        entity1_id, entity2_id, correlation, direction = parse_relation_key(relation_key)
        
        if correlation == "positive": #Skip as we only consider treatments, NOTE: Direction does not matter for correlation, it is symmetric.
            continue

        entity1_info = ner_dict.get(entity1_id)
        entity1_type = entity1_info.get('type', 'UNKNOWN') if entity1_info else 'MISSING'
        
        if entity1_type.lower() == 'gene':
            print("Entity 1 is a Gene - ERROR") #Should not happen
            quit()
 
        entity2_info = ner_dict.get(entity2_id)
        entity2_type = entity2_info.get('type', 'UNKNOWN') if entity2_info else 'MISSING'

        if entity2_type.lower() == 'chemical':
            print("Entity 2 is a Chemical - ERROR") #Should not happen
            quit() 

        #Entity 1 is never a gene
        #Entity 2 is never a chemical
        #Both entity 1 and entity 2 can be a disease.
        
        if entity1_info is None or entity2_info is None:
            counts['missing_ner_entry'] += 1
            continue
        
        if entity1_type.lower() != "chemical": #Currently skipping disease <--> gene relations
            counts['ent1_not_chemical'] += 1
            continue
        
        if entity1_info.get('subtype', '').lower() != 'drug' and REQUIRE_CHEMICAL_IS_DRUG:
            counts['ent1_not_drug'] += 1
            continue
        
        if entity2_type.lower() != "disease": #We only look for drug <-> disease relations
            counts['ent2_not_disease'] += 1
            continue
        
        drug_info = entity1_info
        disease_info = entity2_info

        counts['drug_disease'] += 1
        
        # Determine which entity number is drug/disease (for direction interpretation)
        relation_direction = 'drug->disease'


        # ── Step 2: Map to Open Targets IDs ───────────────────────────────────
        chembl_id, drug_map_method    = map_drug(drug_info,     mesh_to_chembl, pubchem_to_chembl, name_to_chembl, failure_counts)
        efo_id,    disease_map_method = map_disease(disease_info, mesh_to_efo,  umls_to_efo,      name_to_efo,    failure_counts)

        mapping_success = chembl_id is not None and efo_id is not None
        counts['mapping_success' if mapping_success else 'mapping_failed'] += 1
        
        if not mapping_success:
            continue #Skip OT check if we can't map IDs, since we can't be sure if it's a true negative or just unmappable. We still want to record these in the results for error analysis, but we won't check OT presence.    
        # ── Step 3: Check Open Targets ────────────────────────────────────────
        # int  = max clinical phase annotated in OT for this pair
        # None = not found in OT (IDs mapped successfully, so this is a real negative)
        if mapping_success:
            ot_max_phase = ot_indication_index.get((chembl_id, efo_id))
            if ot_max_phase is not None and ot_max_phase < MIN_PHASE:
                ot_max_phase = None
            else:
                ot_max_phase = int(ot_max_phase) if ot_max_phase is not None else None
            if ot_max_phase is not None:
                counts['found_in_ot'] += 1
        else:
            ot_max_phase = None

        results.append({
            # Entity info
            'relation_key':         relation_key,
            'drug_name':            drug_info.get('common name'),
            'drug_id':              drug_info.get('id'),
            'disease_name':         disease_info.get('common name'),
            'disease_id':           disease_info.get('id'),

            # Step 3: relation properties
            'correlation':          correlation,         # 'positive' or 'negative'
            'direction':            relation_direction,  # 'drug->disease' or 'disease->drug'

            # Step 2: ID mapping
            'mapping_success':      mapping_success,
            'chembl_id':            chembl_id,
            'efo_id':               efo_id,
            # Step 4: Open Targets result
            'in_opentargets':       ot_max_phase is not None,  # True if phase >= MIN_PHASE
            'ot_max_phase':         ot_max_phase,  # int or None

            # Article support from iKraph
            'article_count':        len(articles),
            'max_probability':      max((a['probability']    for a in articles), default=None),
            'avg_probability':      round(sum(a['probability'] for a in articles) / len(articles), 4) if articles else None,
            'max_score':            max((a['score'] for a in articles), default=None),
            'avg_score':            round(sum(a['score']       for a in articles) / len(articles), 2) if articles else None,
            'earliest_article':     min((a['publication_date'] for a in articles), default=None),
            'latest_article':       max((a['publication_date'] for a in articles), default=None),
            'articles':             articles,
        })
    # ── Save ───────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    # ── Summary ────────────────────────────────────────────────────────────────
    dd = counts['drug_disease']
    ms = counts['mapping_success']
    fo = counts['found_in_ot']
    skipped = counts['ent1_not_chemical'] + counts['ent2_not_disease'] if REQUIRE_CHEMICAL_IS_DRUG else counts['ent1_not_chemical'] + counts['ent1_not_drug'] + counts['ent2_not_disease']
    print(f"\n── Summary ──────────────────────────────────────────────")
    print(f" RUNNING WITH MIN_PHASE = {MIN_PHASE}, REQUIRE_CHEMICAL_IS_DRUG = {REQUIRE_CHEMICAL_IS_DRUG}")
    print(f"  Total iKraph relations:                               {len(relation_articles):>8,}")
    print(f"  Drug<-negative->Disease relations (negative correlation):      {dd:>8,}")
    print(f"    ID mapping succeeded:                               {ms:>8,}  ({100*ms/dd:.1f}% of Drug<->Disease)")
    print(f"    ID mapping failed:                                  {counts['mapping_failed']:>8,}")
    print(f"    Found in OT (phase >= {MIN_PHASE}):                         {fo:>8,}  ({100*fo/ms:.1f}% of mapped)")
    print(f"\n  Results saved to: {OUTPUT_PATH}")