# label_distribution.py
from collections import Counter
import sys

def parse_labels(file_path):
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip().startswith("label"):
                parts = line.split(":")
                if len(parts) == 2:
                    label = parts[1].strip()
                    labels.append(label)
    return labels

def main():
    file_path = 'c:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\iKraph_matching\\Factuality\\results\\factuality_relations_all.csv'
    labels = parse_labels(file_path)
    counter = Counter(labels)

    print(f"Label distribution in {file_path}:")
    for label, count in counter.items():
        print(f"{label}: {count}")
    print(f"Total relations: {sum(counter.values())}")

if __name__ == "__main__":
    main()