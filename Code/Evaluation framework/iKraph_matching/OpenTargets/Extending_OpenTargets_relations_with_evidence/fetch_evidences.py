import requests
import json
import time
from tqdm import tqdm
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- Config ---
BASE_URL = "https://service.insilicom.com"
HEADERS = {"Content-Type": "application/json", "X-API-KEY": API_KEY}

OPEN_TARGETS_RELATIONS_PATH = (
    "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\"
    "Test framework\\FINAL_relation_matchings_found\\iKraph-OpenTargets\\"
    "ikraph_drug_disease_opentargets_MAXPHASE(4_3_2).json"
)
RESULTS_PATH = "relation_result_ids.json"
THRESHOLD = 1000
BATCH_SIZE = 20
RETRY_SLEEP_SECONDS = 2 * 60  # 2 minutes


# --- API calls ---

def search_direct_relations(drug_name, disease_name, threshold):
    """Submit a direct relation search. Returns the raw API response."""
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations"
    payload = {
        "entity_one_type": "Chemical",
        "entity_one_name": drug_name,
        "entity_two_type": "Disease",
        "entity_two_name": disease_name,
        "relation_type": ["Negative_Correlation"],
        "probability_threshold": 0.0,
        "API_MAX_EVIDENCE_PER_RELATION": threshold,
    }
    response = requests.post(url, headers=HEADERS, json=payload, verify=False)
    print(f"  Search ({drug_name} / {disease_name}): HTTP {response.status_code}")
    return response.json()


def poll_task_status(task_id):
    """Poll task_status until completed or failed. Returns the raw API response."""
    url = f"{BASE_URL}/open_api/iexplore/v3/task_status"
    while True:
        response = requests.post(url, headers=HEADERS, json={"task_id": task_id}, verify=False)
        result = response.json()
        status = result.get("status", "")
        if status == "completed":
            return result
        elif status == "failed":
            return result
        else:
            time.sleep(3)


# --- File I/O ---

def load_results(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"No existing results file at {path}. A new one will be created.")
        return {}


def save_results(path, result_dict):
    with open(path, "w") as f:
        json.dump(result_dict, f, indent=2)


# --- Batch logic ---

def search_batch(batch, relation_result_dict):
    """
    Submit searches for a batch of relations.
    Returns a dict of {relation_key: task_id} for relations that need polling.
    Cached results (immediate result_id) are written directly to relation_result_dict.
    """
    task_dict = {}
    for relation in batch:
        relation_key = relation.get("relation_key")
        drug_name = relation.get("drug_name")
        disease_name = relation.get("disease_name")

        search_result = search_direct_relations(drug_name, disease_name, THRESHOLD)
        task_id = search_result.get("task_id")
        result_id = search_result.get("result_id")

        if result_id:
            # Cached — no polling needed
            relation_result_dict[relation_key] = {
                "task_id": None,
                "result_id": result_id,
                "relations_count": search_result.get("relations_count", search_result.get("paths_count", 0)),
            }
        elif task_id:
            relation_result_dict[relation_key] = {
                "task_id": task_id,
                "result_id": None,
                "relations_count": None,
            }
            task_dict[relation_key] = task_id
        else:
            print(f"  Warning: No task_id or result_id for {relation_key}.")

    save_results(RESULTS_PATH, relation_result_dict)
    return task_dict


def poll_batch(task_dict, relation_result_dict, relations_lookup, attempt=1, max_attempts=2):
    """
    Poll all tasks in a batch. If any fail, re-search and retry up to max_attempts times.
    Updates relation_result_dict in place and saves after each successful poll.
    relations_lookup: dict of {relation_key: relation} for re-searching failed tasks.
    """
    failed_keys = []
    for relation_key, task_id in tqdm(task_dict.items(), desc=f"  Polling batch (attempt {attempt}/{max_attempts})"):
        print(f"  Polling {relation_key} (task_id: {task_id})...")
        poll_result = poll_task_status(task_id)

        if poll_result.get("status") == "failed":
            print(f"  Failed: {poll_result.get('error')}")
            failed_keys.append(relation_key)
        else:
            relation_result_dict[relation_key] = {
                "task_id": task_id,
                "result_id": poll_result.get("result_id"),
                "relations_count": poll_result.get("relations_count", poll_result.get("paths_count", 0)),
            }
            save_results(RESULTS_PATH, relation_result_dict)

    if failed_keys:
        if attempt >= max_attempts:
            print(f"\n  {len(failed_keys)} task(s) still failing after {max_attempts} attempts. Moving on.")
            print(f"  Skipped relation keys: {failed_keys}")
        else:
            print(f"\n  {len(failed_keys)} task(s) failed. Sleeping {RETRY_SLEEP_SECONDS // 60} minutes before re-searching and retrying (attempt {attempt + 1}/{max_attempts})...")
            time.sleep(RETRY_SLEEP_SECONDS)

            # Re-search failed relations to get fresh task_ids
            print("  Re-searching failed relations...")
            retry_task_dict = {}
            for relation_key in failed_keys:
                relation = relations_lookup[relation_key]
                search_result = search_direct_relations(relation["drug_name"], relation["disease_name"], THRESHOLD)
                new_task_id = search_result.get("task_id")
                new_result_id = search_result.get("result_id")

                if new_result_id:
                    # Came back cached this time
                    relation_result_dict[relation_key] = {
                        "task_id": None,
                        "result_id": new_result_id,
                        "relations_count": search_result.get("relations_count", search_result.get("paths_count", 0)),
                    }
                    save_results(RESULTS_PATH, relation_result_dict)
                elif new_task_id:
                    relation_result_dict[relation_key] = {
                        "task_id": new_task_id,
                        "result_id": None,
                        "relations_count": None,
                    }
                    save_results(RESULTS_PATH, relation_result_dict)
                    retry_task_dict[relation_key] = new_task_id
                else:
                    print(f"  Warning: No task_id or result_id returned for {relation_key} on retry.")

            if retry_task_dict:
                poll_batch(retry_task_dict, relation_result_dict, relations_lookup, attempt=attempt + 1, max_attempts=max_attempts)


# --- Filtering ---

def get_pending_relations(relations, relation_result_dict):
    """
    Split relations into:
    - to_search: not yet started
    - to_poll: searched but polling incomplete (has task_id, no result_id)
    """
    to_search = []
    to_poll = {}  # {relation_key: task_id}

    for relation in relations:
        relation_key = relation.get("relation_key")
        if relation_key in relation_result_dict:
            entry = relation_result_dict[relation_key]
            if entry.get("result_id"):
                continue  # Already complete
            elif entry.get("task_id"):
                to_poll[relation_key] = entry["task_id"]  # Resume polling
        else:
            to_search.append(relation)

    return to_search, to_poll


# --- Main ---

def main():
    with open(OPEN_TARGETS_RELATIONS_PATH, "r") as f:
        relations = json.load(f)

    filtered = [r for r in relations if r.get("mapping_success")]
    relations_below_threshold = [r for r in filtered if r.get("article_count", 0) <= THRESHOLD]

    relation_result_dict = load_results(RESULTS_PATH)

    # Build a lookup dict so poll_batch can re-search by relation_key
    relations_lookup = {r["relation_key"]: r for r in relations_below_threshold}

    to_search, to_poll = get_pending_relations(relations_below_threshold, relation_result_dict)

    # Resume any previously incomplete polls first
    if to_poll:
        print(f"\nResuming {len(to_poll)} incomplete polls from previous run...")
        poll_batch(to_poll, relation_result_dict, relations_lookup)

    # Process remaining relations in batches
    batches = [to_search[i:i + BATCH_SIZE] for i in range(0, len(to_search), BATCH_SIZE)]
    print(f"\nProcessing {len(to_search)} relations in {len(batches)} batches of {BATCH_SIZE}.")

    for i, batch in enumerate(batches):
        print(f"\n--- Batch {i + 1}/{len(batches)} ---")

        print("Searching...")
        task_dict = search_batch(batch, relation_result_dict)

        if task_dict:
            print(f"Polling {len(task_dict)} tasks...")
            poll_batch(task_dict, relation_result_dict, relations_lookup)

    print(f"\nDone. Results saved to {RESULTS_PATH}.")


if __name__ == "__main__":
    main()