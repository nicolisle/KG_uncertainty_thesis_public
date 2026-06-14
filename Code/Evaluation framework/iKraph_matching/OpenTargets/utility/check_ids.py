import json
from collections import Counter

NER_DICT_PATH = 'NER_ID_dict_cap_final.json'

with open(NER_DICT_PATH, 'r') as f:
    data = json.load(f)

if isinstance(data, list):
    entities = data
else:
    entities = data.values()

id_type_counter = Counter()

for entity in entities:
    entity_type = entity.get('type')
    if (entity_type == 'Disease'):
        raw_id = entity.get('id', '')
        if not raw_id or raw_id == 'NA':
            id_type_counter['NA/missing'] += 1
            continue

        # Extract the prefix before the colon, e.g. "MESH", "NCBI", "PubChem"
        if ':' in raw_id:
            prefix = raw_id.split(':')[0]
        else:
            prefix = 'NO_PREFIX'

        id_type_counter[prefix] += 1

print(f"Found {sum(id_type_counter.values())} total entities with {len(id_type_counter)} unique ID types:\n")
for id_type, count in id_type_counter.most_common():
    print(f"  {id_type:<20} {count:>6} entities")
