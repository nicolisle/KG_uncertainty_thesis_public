# IExplore API Documentations

**Base URL:** `https://service.insilicom.com`

## Authentication

- **Header:** `X-API-KEY` — Your API key provided by the service
- All requests must include this header. The proxy service handles signature generation and JWT authentication internally.

## Endpoints

| Endpoint | Purpose |
|----------|---------|
| `POST /open_api/iexplore/v3/search_direct_relations` | Submit direct relation search (returns `task_id` or cached `result_id`) |
| `POST /open_api/iexplore/v3/search_direct_relations_details` | Retrieve saved results (evidence counts only) |
| `POST /open_api/iexplore/v3/search_direct_relations_evidences` | Retrieve evidence details for specific direct relations (synchronous) |
| `POST /open_api/iexplore/v3/search_indirect_relations` | Submit indirect relation search (returns `task_id` or cached `result_id`) |
| `POST /open_api/iexplore/v3/search_indirect_relations_details` | Retrieve saved indirect results (evidence counts only) |
| `POST /open_api/iexplore/v3/search_indirect_relations_evidences` | Retrieve evidence details for specific indirect relations (synchronous) |
| `POST /open_api/iexplore/v3/task_status` | Poll the status of an async search task |
| `POST /open_api/iexplore/v3/get_biokde_id` | Resolve entity name to BioKDE ID |

## Async Flows

v3 **search** endpoints use an async task queue. **Evidence** endpoints are synchronous.

### Search Flow

New searches are queued for background processing, while previously cached results are returned immediately.

```
   ┌─────────────────────┐
   │  search_direct_      │
   │  relations  (POST)   │
   └──────┬───────────────┘
          │
    ┌─────▼──────┐
    │  Cached?   │
    └──┬──────┬──┘
       │      │
      YES     NO
       │      │
   200 │      │ 202
{result_id}   {task_id}
       │      │
       │   ┌──▼──────────┐
       │   │ task_status  │◄── poll every 3s
       │   └──┬───────┬──┘
       │      │       │
       │  pending   completed
       │              │
       │          {result_id}
       │              │
       ▼              ▼
   ┌──────────────────────┐
   │  _details /           │
   │  _evidences           │
   └──────────────────────┘
```

**Path A (cached, `enforce_refetch="0"`):** Search → HTTP 200 with `result_id` → get details/evidences immediately

**Path B (new search):** Search → HTTP 202 with `task_id` → poll `task_status` → get `result_id` when completed → get details/evidences

## Credit System

API calls consume credits based on the number of results returned. The response includes:

| Field | Type | Description |
|-------|------|-------------|
| `credits_consumed` | int | Number of credits used for this call |
| `remaining_credits` | int | Credits remaining in your account |

- **Search endpoints:** Do not consume credits.
- **Details endpoints:** Credits equal to `relations_count * credits_per_relation` or `paths_count * credits_per_path`.
- **Evidence endpoints:** Credits equal to the total number of evidences returned.

## Entity Types

Valid values for all `entity_*_type` fields:

`Gene`, `Chemical`, `Disease`, `Species`, `Anatomy`, `Biological Process`, `CellLine`, `Cellular Component`, `DNAMutation`, `Drug`, `Molecular Function`, `Pathway`, `Pharmacologic Class`

---

# Direct Relations Search

Search for direct (1-hop) relationships between biological entities using Neo4j graph traversal. Supports disease sub-tree expansion, date/novelty filtering, and optional LLM-based evidence validation.

## 1. POST /open_api/iexplore/v3/search_direct_relations

Submits a direct relationship search. If a cached result exists (and `enforce_refetch` is `"0"`), returns the `result_id` immediately. Otherwise, queues the search for background processing and returns a `task_id`.

### Request Body

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `entity_one_type` | string | Yes | — | Entity type for the first entity |
| `entity_one_name` | string | Yes | — | Name of the first entity (must match a known entity) |
| `entity_one_species` | string | No | `"Homo Sapiens"` | Species for entity one |
| `entity_two_type` | string | Yes | — | Entity type for the second entity |
| `entity_two_name` | string | No | `""` | Name of the second entity. Leave empty for one-entity search (returns all relations for entity one filtered by entity_two_type). |
| `entity_two_species` | string | No | `"Homo Sapiens"` | Species for entity two |
| `relation_type` | array[string] | Yes | — | List of relationship type filters. Accepts type names (e.g., `["Positive_Correlation", "Negative_Correlation"]`) or numeric codes (e.g., `["2", "3"]`). Use `["-1"]` for no filter. Invalid values return HTTP 400 with a list of valid options. See [Relation Type Reference](#relation-type-reference) below. |
| `relation_direction` | string | No | `"-1"` | Direction filter: `"12"` (entity one → two), `"21"` (entity two → one), `"0"` (no direction), `"NA"` (not applicable), `"-1"` (no filter) |
| `correlation_type` | array[string] | No | `["-1"]` | Correlation type filter: `"2"` (Positive), `"0"` (Negative), `"1"` (Unknown). Use `["-1"]` for no filter. |
| `novelty` | string | No | `"-1"` | Novelty filter: `"-1"` (all), `"1"` (novel only), `"0"` (non-novel only) |
| `start_date` | string | No | `""` | Start of date range (YYYY-MM-DD). Filters evidence locations by publication date. |
| `end_date` | string | No | `""` | End of date range (YYYY-MM-DD) |
| `exclude_sub_type` | string | No | `"1"` | `"1"` = single entity search. `"0"` = include disease sub-tree (expands Disease entities into MeSH sub-types and returns grouped results). |
| `prob_method` | string | No | `"ALL"` | Method filter: `"MP"` (model predicted), `"MA"` (manually annotated), `"RNASeq"` (calculated from RNASeq data), `"ALL"` (no filter) |
| `enable_refinement` | string | No | env-dependent | `"1"` = enable LLM validation of evidences, `"0"` = disable. Default depends on `ENABLE_LLM_VALIDATION` env var. |
| `enforce_refetch` | string | No | `"0"` | `"1"` = bypass cached results and re-run search |
| `probability_threshold` | float | No | `0.9` | Minimum probability for returned relations (0.0–1.0). Only relations with `prob >= threshold` are included. |

### Example Request

```json
{
  "entity_one_type": "Disease",
  "entity_one_name": "Lung Cancer",
  "entity_two_type": "Chemical",
  "entity_two_name": "",
  "relation_type": ["Negative_Correlation"],
  "relation_direction": "-1",
  "correlation_type": ["-1"],
  "novelty": "-1",
  "start_date": "",
  "end_date": "",
  "exclude_sub_type": "0",
  "prob_method": "ALL",
  "enable_refinement": "0",
  "probability_threshold": 0.9
}
```

### Response (Cached — HTTP 200)

If the same search has been run before (and `enforce_refetch` is `"0"`), the result is returned immediately:

```json
{
  "status": "success",
  "session_id": "1773346812323_04a8d780-9503-4d39-9c17-13875a7ce835_3005081832",
  "message": "This search request has been made before. Please use the search_direct_relations_details API to retrieve the result using the provided result_id.",
  "result_id": "69b3200a04bac13dfd4f45a5",
  "relations_count": 117
}
```

### Response (Queued — HTTP 202)

For new searches, the task is queued for background processing:

```json
{
  "status": "success",
  "session_id": "1773346812323_04a8d780-9503-4d39-9c17-13875a7ce835_3005081832",
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "message": "Your search request has been queued. Please poll the task_status endpoint with your task_id."
}
```

> **Next step:** Poll `task_status` with the `task_id` until the status is `"completed"`, then use the returned `result_id` with the details endpoints.

---

## 2. POST /open_api/iexplore/v3/search_direct_relations_details

Retrieves saved search results with **evidence counts only** (no full evidence data). Use this for lightweight result browsing.

### Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `result_id` | string | Yes | The `result_id` returned by `search_direct_relations` or `task_status` |

### Example Request

```json
{
  "result_id": "68ed2cc3869f71a6f40ebabc"
}
```

### Response — Single Entity (`exclude_sub_type: "1"`)

```json
{
  "relations_count": 5,
  "relations": [
    [
      {
        "relID": "647681.4744.3.0.12.MP",
        "probability": "1.0",
        "relation_details": {
          "node1Id": "4744",
          "node1Name": "Lung Cancer",
          "node1Type": "Disease",
          "node2Id": "647681",
          "node2Name": "Docetaxel",
          "node2Type": "Chemical",
          "score": 43.697,
          "relationship_type": "Negative_Correlation",
          "correlation_type": "0",
          "direction": "21"
        },
        "evidence_count": 5
      }
    ]
  ]
}
```

### Response — Sub-type (`exclude_sub_type: "0"`)

Results are grouped by disease sub-type:

```json
{
  "relations_count": 42,
  "relations": [
    {
      "disease_name": "SCLC",
      "relations_count": 7,
      "relations": [
        {
          "relID": "647681.4744.3.0.12.MP",
          "probability": "1.0",
          "relation_details": {
            "node1Id": "4744",
            "node1Name": "SCLC",
            "node1Type": "Disease",
            "node2Id": "647681",
            "node2Name": "Docetaxel",
            "node2Type": "Chemical",
            "score": 43.697,
            "relationship_type": "Negative_Correlation",
            "correlation_type": "0",
            "direction": "21"
          },
          "evidence_count": 5
        }
      ]
    },
    {
      "disease_name": "NSCLC",
      "relations_count": 12,
      "relations": [...]
    }
  ]
}
```

> **Note:** The `evidences` array is stripped from this endpoint. Only `evidence_count` is included. Use `search_direct_relations_evidences` for full evidence data.

---

## 3. POST /open_api/iexplore/v3/search_direct_relations_evidences

Retrieve evidences for specific relations in a saved direct search result. This is a **synchronous** endpoint — evidences are read from the stored search history and returned immediately.

> **Note:** Each relation stores up to `API_MAX_EVIDENCE_PER_RELATION` (default 5) evidences from the initial search. This endpoint returns those stored evidences without re-fetching from Neo4j.

### Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `result_id` | string | Yes | The `result_id` from `search_direct_relations` or `task_status` |
| `relation_evidence_and_count` | `"all"` or array | Yes | Which relations to fetch evidences for (see below) |

The `relation_evidence_and_count` field accepts:
- `"all"` — return evidences for all relations in the search result
- An array of objects specifying individual relations and evidence limits:
  ```json
  [
    {"relation_seq_id": 1, "evidence_count": 5},
    {"relation_seq_id": 3, "evidence_count": 3}
  ]
  ```
  Use `evidence_count: -1` to return all stored evidences for a relation.

### Example Request

```json
{
  "result_id": "69b3200a04bac13dfd4f45a5",
  "relation_evidence_and_count": "all"
}
```

### Response (HTTP 200)

```json
{
  "result_id": "69b3200a04bac13dfd4f45a5",
  "relation_evidences": [
    {
      "relation_seq_id": 1,
      "evidence_count": 5,
      "evidence_list": [
        {
          "pmid": "15160349",
          "sentenceid": "15160349.4744.647681",
          "probability": 0.8182,
          "sentenceContent": "Weekly combination chemotherapy with docetaxel and gemcitabine...",
          "sentenceEntities": [[175, 200], [499, 524], [526, 530]],
          "pubDate": "20040526"
        }
      ]
    }
  ]
}
```

### Direct Relations — Field Reference

#### Relation Object (details endpoint)

| Field | Type | Description |
|-------|------|-------------|
| `relID` | string | Relation identifier (format: `node2Id.node1Id.relType.corrType.direction.method`) |
| `probability` | string | Relation probability score (0-1) |
| `relation_details` | object | Node and relationship metadata (see below) |
| `evidence_count` | int | Number of evidences for this relation |
| `relation_seq_id` | int | Sequential ID for referencing this relation in evidence requests |

#### Relation Details Object

| Field | Type | Description |
|-------|------|-------------|
| `node1Id` | string | BioKDE ID for entity one (the searched entity) |
| `node1Name` | string | Display name for entity one |
| `node1Type` | string | Entity type label |
| `node2Id` | string | BioKDE ID for entity two |
| `node2Name` | string | Display name for entity two |
| `node2Type` | string | Entity type label |
| `score` | number | Relation confidence score |
| `relationship_type` | string | e.g., `Positive_Correlation`, `Negative_Correlation`, `Association` |
| `correlation_type` | string | `"2"` (Positive), `"0"` (Negative), `"1"` (Unknown) |
| `direction` | string | `"12"` (node1->node2), `"21"` (node2->node1), `"0"` (no direction), `"NA"` |

#### Evidence Object

| Field | Type | Description |
|-------|------|-------------|
| `pmid` | string | PubMed article ID |
| `sentenceid` | string | Sentence identifier (format: `pmid.entity1Id.entity2Id`) |
| `probability` | float | Confidence score for this evidence |
| `sentenceContent` | string | Text of the sentence containing the relation |
| `sentenceEntities` | array | Entity span offsets `[[start, end], ...]` within the sentence |
| `pubDate` | string | Publication date in `YYYYMMDD` format |

### Relation Type Reference

The `relation_type` field accepts either human-readable names or numeric codes. Use `"-1"` (or omit the filter) to match all types.

| Name | Code | | Name | Code |
|------|------|-|------|------|
| `Association` | `1` | | `drug_protein` | `21` |
| `Positive_Correlation` | `2` | | `contraindication` | `22` |
| `Negative_Correlation` | `3` | | `indication` | `23` |
| `Bind` | `4` | | `off-label use` | `24` |
| `Cotreatment` | `5` | | `drug_drug` | `25` |
| `Comparison` | `6` | | `phenotype_protein` | `26` |
| `Drug_Interaction` | `7` | | `phenotype_phenotype` | `27` |
| `Conversion` | `8` | | `disease_phenotype_negative` | `28` |
| `interacts` | `9` | | `disease_phenotype_positive` | `29` |
| `participates` | `10` | | `disease_protein` | `30` |
| `causes` | `11` | | `disease_disease` | `31` |
| `regulates` | `12` | | `drug_effect` | `32` |
| `covaries` | `13` | | `bioprocess_bioprocess` | `33` |
| `localizes` | `14` | | `molfunc_molfunc` | `34` |
| `resembles` | `15` | | `cellcomp_cellcomp` | `35` |
| `treats` | `16` | | `molfunc_protein` | `36` |
| `includes` | `17` | | `cellcomp_protein` | `37` |
| `presents` | `18` | | `bioprocess_protein` | `38` |
| `palliates` | `19` | | `exposure_protein` | `39` |
| `protein_protein` | `20` | | `exposure_disease` | `40` |
| | | | `exposure_exposure` | `41` |
| `Drug_Target` | `50` | | `exposure_bioprocess` | `42` |
| `Target_Disease` | `51` | | `exposure_molfunc` | `43` |
| `Biomarker_Disease` | `52` | | `exposure_cellcomp` | `44` |
| | | | `pathway_pathway` | `45` |
| | | | `pathway_protein` | `46` |
| | | | `anatomy_anatomy` | `47` |
| | | | `anatomy_protein_present` | `48` |
| | | | `anatomy_protein_absent` | `49` |

> **Note:** Sending an invalid name or code returns HTTP 400 with the full list of valid values.

### How It Works

1. **Entity resolution:** Entity names are resolved to `biokdeid` values via Neo4j. When `exclude_sub_type="0"`, Disease entities are expanded into their MeSH sub-tree via MongoDB (parent + all child diseases).
2. **Graph traversal:** A 1-hop Cypher query finds direct `RELATED_TO` relationships in Neo4j. For sub-type searches, separate queries run per sub-entity with independent result limits.
3. **Cypher-level filters:** `relation_type`, `correlation_type`, `direction`, `prob_method`, and `probability_threshold` are applied in the Cypher `WHERE` clause.
4. **Post-processing filters:** `novelty` and date range filters are applied in Python on the `locations` JSON of each relationship.
5. **Evidence fetching:** For each relation, up to `API_MAX_EVIDENCE_PER_RELATION` evidence sentences are fetched from MongoDB. Relations with no evidences are excluded.
6. **LLM validation (optional):** When `enable_refinement="1"`, evidences are validated by an LLM. Invalid evidences are removed; relations left with no evidences are excluded.
7. **Result storage:** Results are saved to MongoDB for retrieval via the details endpoints.

---

# Indirect Relations Search

Search for indirect relationships between two biological entities using Neo4j graph traversal. Returns multi-hop paths connecting the two entities through intermediate nodes.

## 4. POST /open_api/iexplore/v3/search_indirect_relations

Submits an indirect relationship search. If a cached result exists (and `enforce_refetch` is `"0"`), returns the `result_id` immediately. Otherwise, queues the search for background processing and returns a `task_id`.

### Request Body

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `entity_one_type` | string | Yes | — | Entity type for the first entity |
| `entity_one_name` | string | Yes | — | Name of the first entity (must match a known entity) |
| `entity_two_type` | string | Yes | — | Entity type for the second entity |
| `entity_two_name` | string | Yes | — | Name of the second entity |
| `entity_one_species` | string | No | `"Homo Sapiens"` | Species for entity one |
| `entity_two_species` | string | No | `"Homo Sapiens"` | Species for entity two |
| `starting_date` | string | No | `""` | Start of date range filter (YYYY-MM-DD). Filters evidence locations. |
| `ending_date` | string | No | `""` | End of date range filter (YYYY-MM-DD) |
| `relationship_type` | string | No | `""` | `"Positive_Correlation"` or `"Negative_Correlation"`. Empty = no filter. |
| `direction` | string | No | `""` | `"12"` or `"21"`. Empty = no filter. |
| `novelty` | string | No | `"-1"` | `"-1"` (all), `"1"` (novel only), `"0"` (non-novel only) |
| `limit` | int | No | `100` | Maximum number of paths to return (1-1000) |
| `enable_refinement` | string | No | env-dependent | `"1"` = enable LLM validation, `"0"` = disable |
| `enforce_refetch` | string | No | `"0"` | `"1"` = bypass cached results and re-run search |
| `intermediate_nodes` | int | No | `1` | Number of intermediate nodes in path (1-3). `1` = 2-hop, `2` = 3-hop, `3` = 4-hop. |

### Example Request

```json
{
  "entity_one_type": "Gene",
  "entity_one_name": "GST",
  "entity_two_type": "Disease",
  "entity_two_name": "Prostatic Neoplasms",
  "starting_date": "2020-01-01",
  "ending_date": "2025-12-31",
  "relationship_type": "Positive_Correlation",
  "novelty": "-1",
  "enable_refinement": "0",
  "enforce_refetch": "0",
  "intermediate_nodes": 1
}
```

### Response (Cached — HTTP 200)

```json
{
  "status": "success",
  "session_id": "...",
  "message": "This search request has been made before. Please use the search_indirect_relations_details API to retrieve the result using the provided result_id.",
  "result_id": "69c4311b15cbc24ege5f56b6",
  "paths_count": 42
}
```

### Response (Queued — HTTP 202)

```json
{
  "status": "success",
  "session_id": "...",
  "task_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
  "message": "Your indirect search request has been queued. Please poll the task_status endpoint with your task_id."
}
```

> **Next step:** Poll `task_status` with the `task_id` until the status is `"completed"`, then use the returned `result_id` with the details endpoints.

---

## 5. POST /open_api/iexplore/v3/search_indirect_relations_details

Retrieves saved indirect search results with **evidence counts only** per relationship. Lightweight endpoint for browsing path structure.

### Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `result_id` | string | Yes | The `result_id` returned by `search_indirect_relations` or `task_status` |

### Example Request

```json
{
  "result_id": "69c4311b15cbc24ege5f56b6"
}
```

### Response

```json
{
  "status": "success",
  "session_id": "...",
  "paths_count": 2,
  "paths": [
    {
      "path_length": 2,
      "net_correlationType": "Positive_Correlation",
      "net_prob": 0.85,
      "nodes": [
        {"biokdeid": "7529", "name": "GSTK1", "officialName": "GSTK1", "commonName": "GST", "type": "Gene"},
        {"biokdeid": "12345", "name": "RPS6KB1", "officialName": "RPS6KB1", "commonName": "S6K1", "type": "Gene"},
        {"biokdeid": "2438", "name": "Prostatic Neoplasms", "officialName": "Prostatic Neoplasms", "commonName": "Prostatic Carcinoma", "type": "Disease"}
      ],
      "relationships": [
        {"relID": "7529.12345.30.1.NA.primeKG", "relationshipType": "Association", "correlationType": "Positive_Correlation", "direction": "NA", "score": 1.0, "prob": 0.95, "method": "MA", "evidence_count": 5},
        {"relID": "12345.2438.27.1.NA.primeKG", "relationshipType": "Association", "correlationType": "Positive_Correlation", "direction": "NA", "score": 1.0, "prob": 0.89, "method": "MP", "evidence_count": 8}
      ]
    }
  ]
}
```

---

## 6. POST /open_api/iexplore/v3/search_indirect_relations_evidences

Retrieve evidences for specific relationships in a saved indirect search result. This is a **synchronous** endpoint — evidences are read from the stored search history and returned immediately.

> **Note:** Each relationship stores up to `API_MAX_EVIDENCE_PER_RELATION` (default 5) evidences from the initial search. This endpoint returns those stored evidences without re-fetching from Neo4j.

### Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `result_id` | string | Yes | The `result_id` from `search_indirect_relations` or `task_status` |
| `relation_evidence_and_count` | `"all"` or array | Yes | Which relationships to fetch evidences for |

The `relation_evidence_and_count` field accepts:
- `"all"` — return evidences for all relationships across all paths
- An array of objects specifying individual relationships and evidence limits:
  ```json
  [
    {"relation_seq_id": 1, "evidence_count": 5},
    {"relation_seq_id": 2, "evidence_count": -1}
  ]
  ```

### Example Request

```json
{
  "result_id": "69c4311b15cbc24ege5f56b6",
  "relation_evidence_and_count": "all"
}
```

### Response (HTTP 200)

```json
{
  "result_id": "69c4311b15cbc24ege5f56b6",
  "relation_evidences": [
    {
      "relation_seq_id": 1,
      "evidence_count": 2,
      "evidence_list": [
        {
          "pmid": "28651234",
          "sentenceid": "28651234.7529.12345",
          "probability": 0.9123,
          "sentenceContent": "GSTK1 interacts with RPS6KB1 in prostate tissue...",
          "sentenceEntities": [[0, 5], [22, 29]],
          "pubDate": "20210315"
        }
      ]
    },
    {
      "relation_seq_id": 2,
      "evidence_count": 3,
      "evidence_list": [...]
    }
  ]
}
```

### Indirect Relations — Field Reference

#### Path Object

| Field | Type | Description |
|-------|------|-------------|
| `path_length` | int | Number of hops in the path |
| `net_correlationType` | string | Net correlation across the path (`"Positive_Correlation"` or `"Negative_Correlation"`) |
| `net_prob` | float | Net probability across the path |
| `nodes` | array | Ordered list of nodes (start → intermediate(s) → end) |
| `relationships` | array | List of relationships along the path |

#### Node Object

| Field | Type | Description |
|-------|------|-------------|
| `biokdeid` | string | BioKDE entity ID |
| `name` | string | Display name (officialName or commonName) |
| `officialName` | string | Official entity name |
| `commonName` | string | Common entity name |
| `type` | string | Entity type label (e.g., `Gene`, `Disease`) |

#### Relationship Object (details endpoint)

| Field | Type | Description |
|-------|------|-------------|
| `relID` | string | Relationship identifier |
| `relationshipType` | string | e.g., `Association`, `Positive_Correlation` |
| `correlationType` | string | `"Positive_Correlation"` or `"Negative_Correlation"` |
| `direction` | string | `"12"`, `"21"`, `"NA"`, or `"0"` |
| `score` | number | Relationship confidence score |
| `prob` | float | Relationship probability |
| `method` | string | Discovery method (e.g., `MA`, `MP`, `CO`) |
| `evidence_count` | int | Number of evidence locations (after filters) |
| `relation_seq_id` | int | Sequential ID for referencing this relationship in evidence requests |

### How It Works

1. **Entity resolution:** Entity names are resolved to `biokdeid` values via Neo4j
2. **Graph traversal:** A multi-hop Cypher query finds intermediate nodes connecting the two entities through `RELATED_TO` relationships in Neo4j
3. **Cypher-level filters:** `relationship_type` and `direction` filters are applied in the Cypher WHERE clause for performance
4. **Post-processing filters:** `novelty` and date range filters are applied in Python on the `locations` JSON of each relationship
5. **Deduplication:** Paths through the same intermediate node are deduplicated

---

# Task Status

## 7. POST /open_api/iexplore/v3/task_status

Poll the status of an async search task. Use this after receiving a `task_id` from `search_direct_relations` or `search_indirect_relations`.

### Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `task_id` | string | Yes | The `task_id` returned by the search endpoint |

### Example Request

```json
{
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
}
```

### Response (Pending/Processing)

```json
{
  "status": "success",
  "session_id": "...",
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "search_type": "direct",
  "created_at": "2026-03-16T10:30:00"
}
```

### Response (Completed — Direct Search)

```json
{
  "status": "completed",
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "search_type": "direct",
  "created_at": "2026-03-16T10:30:00",
  "result_id": "69b3200a04bac13dfd4f45a5",
  "relations_count": 117,
  "message": "Search completed. Use the result_id to retrieve details."
}
```

### Response (Completed — Indirect Search)

```json
{
  "status": "completed",
  "task_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
  "search_type": "indirect",
  "created_at": "2026-03-16T10:30:00",
  "result_id": "69c4311b15cbc24ege5f56b6",
  "paths_count": 42,
  "message": "Search completed. Use the result_id to retrieve details."
}
```

### Response (Failed)

```json
{
  "status": "failed",
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "search_type": "direct",
  "created_at": "2026-03-16T10:30:00",
  "error": "Error description"
}
```

### Response (Task Not Found — HTTP 404)

```json
{
  "error": "Task not found. It may have expired (tasks expire after 48 hours)."
}
```

> **Note:** Task data is stored in Redis with a 48-hour TTL. After expiration, the task_id is no longer valid, but search results and evidence results remain in MongoDB and can still be accessed via detail/evidence endpoints using the `result_id`.

---

# Entity Resolution

## 8. POST /open_api/iexplore/v3/get_biokde_id

Resolves an entity name to its BioKDE ID using Neo4j. Useful for verifying that an entity exists in the knowledge graph before submitting a search, or for looking up internal IDs.

### Request Body

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `entity_type` | string | Yes | — | Entity type (see [Entity Types](#entity-types)) |
| `entity_name` | string | Yes | — | Name of the entity to resolve |
| `entity_species` | string | No | `"Homo Sapiens"` | Species context for the entity |

### Example Request

```json
{
  "entity_type": "Gene",
  "entity_name": "TP53",
  "entity_species": "Homo Sapiens"
}
```

### Response (HTTP 200)

```json
{
  "biokde_id": "7157",
  "entity_type": "Gene",
  "entity_name": "TP53",
  "entity_species": "Homo Sapiens"
}
```

### Response (Not Found — HTTP 404)

```json
{
  "error": "Entity not found: TP53X (Gene)"
}
```

> **Note:** Entity resolution uses cascading name matching in Neo4j: first tries exact match on `officialName`, then `commonName`, then case-insensitive match on `officialName`.

---

## Error Responses

| Status | Condition |
|--------|-----------|
| 400 | Invalid signature, validation error, or malformed request |
| 401 | Authentication failed (invalid/missing API key) |
| 403 | User does not have permission for this service |
| 404 | Entity not found in the knowledge graph, or task_id expired |
| 500 | Neo4j query error, MongoDB error, or internal server error |
| 503 | Unable to verify user permission (User Center unavailable) |

---

# Sample Script (Python)

A complete example showing the async search flow and synchronous evidence retrieval.

```python
import requests
import json
import time
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://service.insilicom.com"
API_KEY = "YOUR_API_KEY"
HEADERS = {"Content-Type": "application/json", "X-API-KEY": API_KEY}


def search_direct_relations():
    """Step 1: Submit a direct relation search."""
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations"
    payload = {
        "entity_one_type": "Disease",
        "entity_one_name": "Lung Cancer",
        "entity_two_type": "Chemical",
        "entity_two_name": "",
        "relation_type": ["Negative_Correlation"],
        "relation_direction": "21",
        "novelty": "-1",
        "start_date": "1999-01-01",
        "end_date": "2005-01-01",
        "exclude_sub_type": "1",
        "enable_refinement": "0",
        "enforce_refetch": "0",
        "probability_threshold": 0.9
    }
    response = requests.post(url, headers=HEADERS, json=payload, verify=False)
    print(f"=== Search Direct Relations (HTTP {response.status_code}) ===")
    result = response.json()
    print(json.dumps(result, indent=2))
    return result


def poll_task_status(task_id):
    """Step 2: Poll task_status until completed or failed."""
    url = f"{BASE_URL}/open_api/iexplore/v3/task_status"
    print(f"\nPolling task {task_id}...")
    while True:
        response = requests.post(url, headers=HEADERS, json={"task_id": task_id}, verify=False)
        result = response.json()
        status = result.get("status", "")
        print(f"  Status: {status}")

        if status == "completed":
            print(f"  Result ID: {result.get('result_id')}")
            print(f"  Relations: {result.get('relations_count', result.get('paths_count', 0))}")
            return result
        elif status == "failed":
            print(f"  Error: {result.get('error')}")
            return result
        else:
            time.sleep(3)


def get_details(result_id):
    """Step 3: Retrieve results (evidence counts only)."""
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations_details"
    response = requests.post(url, headers=HEADERS, json={"result_id": result_id}, verify=False)
    print(f"\n=== Details (HTTP {response.status_code}) ===")
    result = response.json()
    print(json.dumps(result, indent=2))
    return result


def get_evidences(result_id):
    """Step 4: Retrieve evidences for all relations (synchronous)."""
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations_evidences"
    payload = {
        "result_id": result_id,
        "relation_evidence_and_count": "all"
    }
    response = requests.post(url, headers=HEADERS, json=payload, verify=False)
    print(f"\n=== Evidences (HTTP {response.status_code}) ===")
    result = response.json()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    # Step 1: Submit search
    search_result = search_direct_relations()

    # Step 2: Get result_id (either from cache or by polling)
    result_id = search_result.get("result_id")
    task_id = search_result.get("task_id")

    if result_id:
        # Cached result — result_id returned immediately
        print(f"\nCached result: {result_id}")
    elif task_id:
        # New search — poll until complete
        task_result = poll_task_status(task_id)
        result_id = task_result.get("result_id")
    else:
        print("No result_id or task_id returned. Check errors above.")
        exit(1)

    if not result_id:
        print("Search failed. No result_id available.")
        exit(1)

    # Step 3: Retrieve details (evidence counts only)
    get_details(result_id)

    # Step 4: Retrieve evidences (synchronous — no polling needed)
    get_evidences(result_id)
```
