import json
import pandas as pd

ANNOTATED_PATH = "results/LLM_annotated_matches_gemini-2.5-flash_GENIA.json"

with open(ANNOTATED_PATH) as f:
    data = json.load(f)

df = pd.DataFrame(data)

mismatches = df[df["factuality_label"] != df["llm_certainty_label"]].copy()

print(f"Total records : {len(df)}")
print(f"Mismatches    : {len(mismatches)} ({100 * len(mismatches) / len(df):.1f}%)\n")

print("Mismatch breakdown (gold → predicted):")
print(mismatches.groupby(["factuality_label", "llm_certainty_label"]).size().to_string())

output = [
    {
        "gold_label":      row["factuality_label"],
        "predicted_label": row["llm_certainty_label"],
        "clue_sentence":   row["clue_sentence"],
        "subject":         row["ikraph_subject_name"],
        "object":          row["ikraph_object_name"],
        "correlation":     row["ikraph_correlation_type"],
        "llm_reasoning":   row["llm_certainty_reasoning"],
    }
    for _, row in mismatches.iterrows()
]

with open("results/mismatches_gemini-2.5-flash_GENIA.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print("\nMismatches saved to results/mismatches.json")