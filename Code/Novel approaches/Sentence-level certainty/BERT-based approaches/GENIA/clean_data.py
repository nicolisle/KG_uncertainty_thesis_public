import pandas as pd

GENIA_RELATIONS_PATH = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\FINAL_relation_matchings_found\\iKraph-GENIA\\genia_relations_all.csv"

df = pd.read_csv(GENIA_RELATIONS_PATH)

print(f"Starting rows: {len(df)}")
print()

#Keep only Positive_regulation and Negative_regulation
before = len(df)
df = df[df["Relation_type"].isin(["Positive_regulation", "Negative_regulation"])]
removed = before - len(df)
print(f"Keep only Positive/Negative regulation:")
print(f"  Removed: {removed}  |  Remaining: {len(df)}")
print()

# --- Summary ---
print("=" * 50)
print(f"Final dataset: {len(df)} rows")
print()
print("Factuality distribution:")
counts = df["Factuality"].value_counts()
for label, count in counts.items():
    print(f"  {label:<12} {count:>6}  ({count / len(df) * 100:.1f}%)")

# --- Save ---
output_path = "genia_relations_clean.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved to {output_path}")