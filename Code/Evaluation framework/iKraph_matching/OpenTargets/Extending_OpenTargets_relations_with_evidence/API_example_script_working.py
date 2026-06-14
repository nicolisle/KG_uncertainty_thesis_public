import requests
import json
import time
import re
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://service.insilicom.com"
HEADERS = {"Content-Type": "application/json", "X-API-KEY": API_KEY}


def clean_rel_id(raw):
    """Strip markdown link format [id](url) -> plain id."""
    match = re.match(r'\[([^\]]+)\]', raw)
    return match.group(1) if match else raw


def search_direct_relations():
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations"
    payload = {
        "entity_one_type": "Chemical",
        "entity_one_name": "Metoprolol",
        "entity_two_type": "Disease",
        "entity_two_name": "Takotsubo Cardiomyopathy",
        "relation_type": ["Negative_Correlation"],
        "relation_direction": "12",
        "probability_threshold": 0.0,
        "prob_method": "ALL",
        "enforce_refetch": "1",
        "API_MAX_EVIDENCE_PER_RELATION": 50
    }
    response = requests.post(url, headers=HEADERS, json=payload, verify=False)
    print(f"=== Search (HTTP {response.status_code}) ===")
    return response.json()


def poll_task_status(task_id):
    url = f"{BASE_URL}/open_api/iexplore/v3/task_status"
    print(f"Polling task {task_id}...")
    while True:
        result = requests.post(url, headers=HEADERS, json={"task_id": task_id}, verify=False).json()
        status = result.get("status", "")
        print(f"  Status: {status}")
        if status == "completed":
            return result
        elif status == "failed":
            raise RuntimeError(f"Task failed: {result.get('error')}")
        time.sleep(3)


def get_details(result_id):
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations_details"
    response = requests.post(url, headers=HEADERS, json={"result_id": result_id}, verify=False)
    print(f"\n=== Details (HTTP {response.status_code}) ===")
    result = response.json()
    print(json.dumps(result, indent=2))
    return result


def get_evidences(result_id, raw_rel_id):
    url = f"{BASE_URL}/open_api/iexplore/v3/search_direct_relations_evidences"
    rel_id = clean_rel_id(raw_rel_id)
    print(f"\n=== Evidences for {rel_id} ===")

    all_evidences = []
    page = 1
    payload = {"result_id": result_id, "relID": rel_id, "relation_evidence_and_count": "all"}
    response = requests.post(url, headers=HEADERS, json=payload, verify=False)
    result = response.json()
    # print(f"Page {page}: HTTP {response.status_code}, got {len(result.get('evidences', []))} evidences")
    print(json.dumps(result, indent=2))    #     all_evidences.extend(result.get("evidences", []))
    #     if page >= result.get("total_pages", 1):
    #         break
    #     page += 1

    # print(f"Total evidences fetched: {len(all_evidences)}")
    # return all_evidences


if __name__ == "__main__":
    # Step 1: Search
    search_result = search_direct_relations()
    result_id = search_result.get("result_id")
    task_id = search_result.get("task_id")

    # Step 2: Poll if needed
    if task_id:
        result_id = poll_task_status(task_id).get("result_id")

    if not result_id:
        print("No result_id. Exiting.")
        exit(1)

    print(f"\nresult_id: {result_id}")

    # Step 3: Get details to retrieve relID(s)
    details = get_details(result_id)
    

    # Step 4: Fetch evidences for each relation
    for group in details.get("relations", []):
        print(group)
        for relation in group:
            evidences = get_evidences(result_id, relation["relID"])
    
    