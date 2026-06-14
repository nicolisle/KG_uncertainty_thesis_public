"""
Sentence Retriever for iKraph Relations
========================================
Given an iKraph relation key, an article title, and an abstract, identifies
the sentence (from either title or abstract) that best evidences the relation.
The title is preferred when it contains a matching sentence.

Relation key format:  {ent1_id}.{ent2_id}.{corr_type}.{direction}
  corr_type:  2 = positive correlation,  0 = negative correlation
  direction:  12 = ent1 → ent2,          21 = ent2 → ent1

The NER dictionary (list of entity objects) is used to resolve entity
IDs to human-readable names and types before querying the LLM.

Usage:
    retriever = SentenceRetriever(ner_dict_path="NER_ID_dict.json")
    result = retriever.retrieve(
        relation_key="126382.445654.2.12",
        abstract="Clofibrate treatment significantly increased...",
        title="Clofibrate activates PPARalpha in rats",
    )
    print(result.sentence)   # the evidence sentence, or "" if not found
    print(result.reasoning)  # CoT explanation
"""

import json
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import os

import dspy
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CORR_TYPE_MAP = {
    "2": "positive correlation",
    "0": "negative correlation",
}

DIRECTION_MAP = {
    "12": "{ent1} → {ent2}",
    "21": "{ent2} → {ent1}",
}


# ---------------------------------------------------------------------------
# NER dictionary loader
# ---------------------------------------------------------------------------

def load_ner_dict(path: str) -> dict:
    """
    Load the NER dictionary from a JSON file (list of entity objects)
    and return a dict keyed by biokdeid string for fast lookup.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Accept both a list (as specified) and a dict keyed by biokdeid
    items = raw if isinstance(raw, list) else list(raw.values())

    ner = {}
    for item in items:
        bkid = str(item.get("biokdeid", "")).strip()
        if not bkid:
            continue
        official = item.get("official name") or item.get("official_name") or ""
        common   = item.get("common name")   or item.get("common_name")   or ""
        # Collect all distinct non-empty names; keep official first
        names = []
        for n in (official, common):
            if n and n not in names:
                names.append(n)
        if not names:
            names = [bkid]

        ner[bkid] = {
            "names":    names,           # all available names, official first
            "name":     names[0],        # primary name (backward compat)
            "type":     item.get("type", ""),
            "subtype":  item.get("subtype", ""),
            "mesh_id":  item.get("id", ""),
        }
    return ner


# ---------------------------------------------------------------------------
# Relation key parser
# ---------------------------------------------------------------------------

@dataclass
class RelationInfo:
    ent1_id:       str
    ent2_id:       str
    corr_type_raw: str        # "0" or "2"
    direction_raw: str        # "12" or "21"
    ent1_name:     str        # primary name (official)
    ent2_name:     str
    ent1_names:    list       # all names [official, common, ...]
    ent2_names:    list
    ent1_type:     str
    ent2_type:     str
    corr_label:    str        # "positive correlation" | "negative correlation"
    subject_name:  str        # primary name of the cause/source entity
    object_name:   str        # primary name of the target/effect entity
    subject_names: list       # all names for the subject
    object_names:  list       # all names for the object


def parse_relation_key(key: str, ner_dict: dict) -> Optional[RelationInfo]:
    """
    Parse a relation key like '126382.445654.2.12' into a RelationInfo.
    Returns None if the key is malformed or either entity is not in ner_dict.
    """
    parts = key.strip().split(".")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid relation key '{key}'. "
            f"Expected format: ent1_id.ent2_id.corr_type.direction"
        )

    ent1_id, ent2_id, corr_type_raw, direction_raw = parts

    if corr_type_raw not in CORR_TYPE_MAP:
        raise ValueError(
            f"Unknown correlation type '{corr_type_raw}' in key '{key}'. "
            f"Expected 0 (negative) or 2 (positive)."
        )

    if direction_raw not in DIRECTION_MAP:
        raise ValueError(
            f"Unknown direction '{direction_raw}' in key '{key}'. "
            f"Expected 12 (ent1→ent2) or 21 (ent2→ent1)."
        )

    ent1 = ner_dict.get(ent1_id)
    ent2 = ner_dict.get(ent2_id)

    if ent1 is None:
        print(f"  [WARN] Entity ID '{ent1_id}' not found in NER dictionary.")
        ent1 = {"name": ent1_id, "names": [ent1_id], "type": "Unknown", "subtype": ""}
    if ent2 is None:
        print(f"  [WARN] Entity ID '{ent2_id}' not found in NER dictionary.")
        ent2 = {"name": ent2_id, "names": [ent2_id], "type": "Unknown", "subtype": ""}

    corr_label = CORR_TYPE_MAP[corr_type_raw]

    # Resolve subject/object based on direction
    if direction_raw == "12":
        subject_names = ent1["names"]
        object_names  = ent2["names"]
    else:  # "21"
        subject_names = ent2["names"]
        object_names  = ent1["names"]

    return RelationInfo(
        ent1_id=ent1_id,
        ent2_id=ent2_id,
        corr_type_raw=corr_type_raw,
        direction_raw=direction_raw,
        ent1_name=ent1["name"],
        ent2_name=ent2["name"],
        ent1_names=ent1["names"],
        ent2_names=ent2["names"],
        ent1_type=ent1["type"],
        ent2_type=ent2["type"],
        corr_label=corr_label,
        subject_name=subject_names[0],
        object_name=object_names[0],
        subject_names=subject_names,
        object_names=object_names,
    )


# ---------------------------------------------------------------------------
# DSPy Signature
# ---------------------------------------------------------------------------

class EvidenceSentenceSignature(dspy.Signature):
    """
    You are given a biomedical article title, abstract, and a relation to find
    evidence for. The relation describes a directed biological association between
    two entities.

    Your task is to identify the single sentence — from either the title or the
    abstract — that most directly expresses this relation, i.e. the sentence from
    which the relation was most likely extracted.

    Prefer the title if it clearly expresses the relation, as it is the most
    direct statement of the paper's main finding. Otherwise use the abstract.

    The entity names may appear in variant forms (synonyms, abbreviations, partial
    names). You must account for this.

    If no sentence clearly expresses the specified relation between the two
    entities, return an empty string for 'sentence'.

    Do NOT paraphrase or combine multiple sentences. Return the sentence
    verbatim as it appears in the title or abstract.
    """

    title:             str = dspy.InputField(desc="The article title. May be empty.")
    abstract:          str = dspy.InputField(desc="The full biomedical abstract text.")
    entity_subject:    str = dspy.InputField(desc="The source/cause entity name.")
    entity_object:     str = dspy.InputField(desc="The target/effect entity name.")
    entity_subject_type: str = dspy.InputField(desc="Biological type of the subject entity (e.g. Gene, Chemical, Disease).")
    entity_object_type:  str = dspy.InputField(desc="Biological type of the object entity.")
    correlation_type:  str = dspy.InputField(desc="'positive correlation' or 'negative correlation'.")

    sentence: str = dspy.OutputField(
        desc=(
            "The single sentence from the title or abstract that most directly "
            "expresses the relation. Must be copied verbatim. "
            "Prefer the title over the abstract when both are suitable. "
            "Return an empty string if no such sentence exists."
        )
    )


# ---------------------------------------------------------------------------
# DSPy Module
# ---------------------------------------------------------------------------

class SentenceRetrieverModule(dspy.Module):
    """
    DSPy module that retrieves the evidence sentence for an iKraph relation
    from a biomedical abstract.

    Uses ChainOfThought so the model can reason about synonym/abbreviation
    matching before committing to a sentence — important because canonical
    entity names often differ from how they appear in text.
    """

    def __init__(self):
        super().__init__()
        self.retrieve = dspy.ChainOfThought(EvidenceSentenceSignature)

    def forward(
        self,
        title: str,
        abstract: str,
        entity_subject: str,
        entity_object: str,
        entity_subject_type: str,
        entity_object_type: str,
        correlation_type: str,
    ) -> dspy.Prediction:
        prediction = self.retrieve(
            title=title,
            abstract=abstract,
            entity_subject=entity_subject,
            entity_object=entity_object,
            entity_subject_type=entity_subject_type,
            entity_object_type=entity_object_type,
            correlation_type=correlation_type,
        )
        # Normalise: if the model returns something like "N/A" or "None",
        # coerce to empty string for consistent downstream handling.
        sentence = prediction.sentence or ""
        if sentence.lower().strip() in ("n/a", "none", "not found", "no sentence"):
            sentence = ""
        prediction.sentence = sentence
        return prediction


# ---------------------------------------------------------------------------
# High-level retriever (wraps parsing + module)
# ---------------------------------------------------------------------------

class SentenceRetriever:
    """
    High-level interface that combines NER lookup, relation parsing,
    and the DSPy retrieval module.

    Args:
        ner_dict_path:  Path to the NER JSON file (list of entity objects).
        lm:             A dspy.LM instance. If None, uses whatever is
                        configured as the global DSPy LM.

    Example:
        lm = dspy.LM("openai/gpt-4o-mini")
        retriever = SentenceRetriever("NER_ID_dict.json", lm=lm)
        result = retriever.retrieve("126382.445654.2.12", abstract_text, title_text)
        print(result.sentence)
    """

    def __init__(self, ner_dict_path: str, lm: Optional[object] = None):
        self.ner_dict = load_ner_dict(ner_dict_path)
        self.module   = SentenceRetrieverModule()
        if lm is not None:
            self.module.set_lm(lm)

    def retrieve(
        self,
        relation_key: str,
        abstract: str,
        title: str = "",
    ) -> dspy.Prediction:
        """
        Retrieve the evidence sentence for a relation from the title or abstract.

        Args:
            relation_key:  e.g. "126382.445654.2.12"
            abstract:      Full abstract text.
            title:         Article title (optional but recommended).

        Returns:
            dspy.Prediction with fields:
              .sentence   — verbatim sentence from title or abstract, or ""
              .reasoning  — CoT reasoning trace
        """
        rel = parse_relation_key(relation_key, self.ner_dict)

        def _format_names(names: list) -> str:
            """Return primary name with alternatives in parentheses if present."""
            if len(names) == 1:
                return names[0]
            return f"{names[0]} (also known as: {', '.join(names[1:])})"

        return self.module(
            title=title,
            abstract=abstract,
            entity_subject=_format_names(rel.subject_names),
            entity_object=_format_names(rel.object_names),
            entity_subject_type=rel.ent1_type,
            entity_object_type=rel.ent2_type,
            correlation_type=rel.corr_label,
        )

    def retrieve_batch(
        self,
        relations: list[tuple[str, str]],
    ) -> list[dspy.Prediction]:
        """
        Process a list of (relation_key, abstract) or (relation_key, abstract, title) tuples.
        Returns a list of Predictions in the same order.
        Failed/skipped items have sentence="" and reasoning="SKIPPED: <reason>".
        """
        results = []
        for item in relations:
            relation_key, abstract = item[0], item[1]
            title = item[2] if len(item) > 2 else ""
            try:
                pred = self.retrieve(relation_key, abstract, title)
            except Exception as e:
                pred = dspy.Prediction(sentence="", reasoning=f"SKIPPED: {e}")
            results.append(pred)
        return results


# ---------------------------------------------------------------------------
# Article loader
# ---------------------------------------------------------------------------

def load_article(article_id: str, pub_date: str, articles_root: str) -> Optional[dict]:
    """
    Load an article JSON file from the date-partitioned folder structure.

    Expected path: {articles_root}/{year}/{month}/{article_id}.json

    Args:
        article_id:    PubMed ID string, e.g. "9679644"
        pub_date:      ISO date string, e.g. "1998-07-29"
        articles_root: Root directory containing year/month subfolders.

    Returns:
        Parsed JSON dict with at least 'title' and 'abstract' keys,
        or None if the file cannot be found or read.
    """
    try:
        year, month, *_ = pub_date.split("-")
    except ValueError:
        print(f"  [WARN] Cannot parse date '{pub_date}' for article {article_id}")
        return None

    path = Path(articles_root) / year / month / f"{article_id}.json"
    if not path.exists():
        print(f"  [WARN] Article file not found: {path}")
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [WARN] Could not read {path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Publication date lookup
# ---------------------------------------------------------------------------

def build_pub_date_index(data_path: str) -> dict:
    """
    Build a dict mapping article_id -> pub_date from Aggregated_PubMedRelList.json.
    Much faster than re-scanning the file for every article.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    index = {}
    for entries in data.values():
        for entry in entries:
            article_id = entry[0]
            if article_id not in index:        # keep first occurrence
                index[article_id] = entry[3]   # pub_date is the 4th value
    return index


# ---------------------------------------------------------------------------
# In-place enrichment of the factuality matches file
# ---------------------------------------------------------------------------

def enrich_factuality_matches(
    factuality_path: str,
    pub_date_index: dict,
    articles_root: str,
    retriever: "SentenceRetriever",
    out_path: str,
) -> None:
    """
    Read summary_matches_factuality_UMLS_lexical_full.json, add
    'pub_date' and 'supporting_sentence' to every entry, and write
    the enriched list to out_path.

    Entries where the article cannot be loaded get:
        pub_date            = null  (or the date if found in the index)
        supporting_sentence = ""

    Args:
        factuality_path:  Path to the factuality matches JSON (list of dicts).
        pub_date_index:   Dict mapping article_id -> pub_date.
        articles_root:    Root directory for article JSON files (year/month/id.json).
        retriever:        Initialised SentenceRetriever instance.
        out_path:         Where to write the enriched JSON.
    """
    with open(factuality_path, "r", encoding="utf-8") as f:
        relations = json.load(f)

    total = len(relations)
    print(f"Enriching {total} entries from: {factuality_path}")

    for i, relation in enumerate(relations, start=1):
        article_id   = relation["article_id"]
        relation_key = relation["ikraph_relation_key"]

        print(f"\n[{i}/{total}] article={article_id}  relation={relation_key}")

        # ── 1. Publication date ──────────────────────────────────────────────
        pub_date = pub_date_index.get(article_id)
        if pub_date is None:
            print(f"  [WARN] pub_date not found for article {article_id}")
        relation["pub_date"] = pub_date

        # ── 2. Load article text ─────────────────────────────────────────────
        if pub_date is None:
            relation["LLM_supporting_sentence"] = ""
            continue

        article = load_article(article_id, pub_date, articles_root)
        if article is None:
            relation["LLM_supporting_sentence"] = ""
            continue

        title    = article.get("title", "") or ""
        abstract = article.get("abstract", "") or ""

        if not abstract:
            print(f"  [WARN] No abstract for {article_id}, skipping sentence retrieval")
            relation["LLM_supporting_sentence"] = ""
            continue

        # ── 3. Retrieve supporting sentence ──────────────────────────────────
        try:
            pred = retriever.retrieve(relation_key, abstract, title)
            sentence = pred.sentence
        except Exception as e:
            print(f"  [ERROR] {e}")
            sentence = ""

        truncated = sentence[:120] + ("..." if len(sentence) > 120 else "")
        print(f"  Sentence: {truncated!r}")

        relation["LLM_supporting_sentence"] = sentence

    # ── Write enriched file ───────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(relations, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {total} entries written to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- Config ------------------------------------------------------------
    NER_DICT_PATH      = 'NER_ID_dict_cap_final.json'
    FACTUALITY_PATH    = '..\\FINAL_relation_matchings_found\\iKraph-Factuality\\summary_matches_factuality_UMLS_lexical_full.json'
    PUB_DATE_DATA_PATH = 'Aggregated_PubMedRelList.json'
    ARTICLES_ROOT      = 'C:\\Master_thesis\\ikraph_feature_engineering\\ikraph_feature_engineering\\data\\pubmed_articles'
    LM_MODEL           = "gemini/gemini-2.5-flash"
    OUT_PATH           = '..\\FINAL_relation_matchings_found\\iKraph-Factuality\\summary_matches_factuality_UMLS_lexical_full_enriched.json'

    # ---- Initialise --------------------------------------------------------
    print(f"Configuring LM: {LM_MODEL}")
    lm = dspy.LM(LM_MODEL, api_key=os.environ["GOOGLE_API_KEY"])
    retriever = SentenceRetriever(NER_DICT_PATH, lm=lm)

    # ---- Build pub_date index (one pass over the large file) ---------------
    print(f"\nBuilding publication date index from: {PUB_DATE_DATA_PATH}")
    pub_date_index = build_pub_date_index(PUB_DATE_DATA_PATH)
    print(f"  {len(pub_date_index):,} articles indexed.")

    # ---- Enrich and write --------------------------------------------------
    enrich_factuality_matches(
        factuality_path=FACTUALITY_PATH,
        pub_date_index=pub_date_index,
        articles_root=ARTICLES_ROOT,
        retriever=retriever,
        out_path=FACTUALITY_PATH,
    )