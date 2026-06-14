"""
Factuality Annotator for iKraph Relations (Factuality Dataset)
===============================================================
Given an evidence sentence and relation metadata (subject, predicate, object),
annotates the sentence with one of the seven SemRep factuality values:

Usage:
    annotator = FactualityAnnotator(lm=lm)
    result = annotator.annotate(
        LLM_supporting_sentence="Nifedipine increased renal blood flow.",
        subject_name="Nifedipine",
        subject_type="Chemical",
        object_name="Renal Blood Flow",
        object_type="Physiological Function",
        correlation_type="positive correlation",
    )
    print(result.factuality_label)   # ""Fact"" | ""Probable"" | ... | ""
    print(result.reasoning)          # CoT explanation
"""

import json
import pandas as pd
from pathlib import Path
from typing import Optional
import os

import dspy


FACTUALITY_MATCHES_PATH = "../../../Test framework/FINAL_relation_matchings_found/iKraph-Factuality/summary_matches_factuality_UMLS_lexical_full.json"

# The four simple SemRep factuality values (upper-case, as used in the dataset)
VALID_LABELS = {"Fact", "Probable", "Possible", "Doubtful"}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def get_matches(path: str) -> pd.DataFrame:
    """
    Load the Factuality match file and return a tidy DataFrame.

    Expected keys per entry (adjust field names to match your JSON schema):
      - factuality_label        : gold label from the dataset
      - LLM_supporting_sentence : the evidence sentence
      - ikraph_subject_name     : subject entity name
      - ikraph_subject_type     : subject entity type
      - ikraph_object_name      : object entity name
      - ikraph_object_type      : object entity type
      - predicate               : SemRep predicate (e.g. "AUGMENTS", "TREATS")
      - relation_direction      : direction of the relation (optional)
      - correlation_type        : positive / negative correlation (optional)
    """
    with open(path) as f:
        d = json.load(f)
    records = []
    for entry in d:
        records.append({
            "factuality_label":          entry.get("factuality_label"),
            "LLM_supporting_sentence":   entry.get("LLM_supporting_sentence"),
            "ikraph_subject_name":       entry.get("ikraph_subject_name"),
            "ikraph_subject_type":       entry.get("ikraph_subject_type"),
            "ikraph_object_name":        entry.get("ikraph_object_name"),
            "ikraph_object_type":        entry.get("ikraph_object_type"),
            "ikraph_relation_direction": entry.get("relation_direction"),
            "ikraph_correlation_type":   entry.get("correlation_type"),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# DSPy Signature
# ---------------------------------------------------------------------------

class FactualitySignature(dspy.Signature):
    """
    You are a biomedical text analyst specialising in epistemic commitment.
    You are given a single evidence sentence from a scientific abstract,
    together with metadata about the biological relation (subject, predicate,
    object) that the sentence is meant to support.

    Your task is to assign exactly one of the following seven factuality labels
    that best describes how the sentence commits to the relation:

      Fact        — The sentence directly asserts the relation as an
                    observed result or established fact, with no hedging.
                    Trigger words/phrases: "increased", "decreased",
                    "show that", "demonstrate", "confirm", "establish",
                    "significantly", "causes", "results in", "leads to",
                    "was found to".

      Probable    — The sentence supports the relation but with mild
                    qualification or indirect framing (e.g. citing a
                    hypothesis, supporting prior work). The relation is
                    endorsed, but not as a direct finding.
                    Trigger words/phrases: "support the hypothesis",
                    "suggest", "indicate", "appear to", "likely",
                    "are associated with", "implicate", "is able to".

      Possible    — The sentence frames the relation as a potential or
                    conditional benefit/effect; a real but uncertain
                    prospect.
                    Trigger words/phrases: "may", "might benefit",
                    "could", "has the potential to", "possible that",
                    "it is conceivable", "possibly".

      Doubtful    — The sentence weakens or fails to support the relation;
                    the evidence is limited, negative, or the text
                    withholds endorsement.
                    Trigger words/phrases: "do not support", "failed to",
                    "no evidence", "limited evidence", "cannot confirm",
                    "inconclusive", "does not support efficacy".

    KEY DISTINCTIONS:
    - "Possible" vs "Probable": "may benefit" ("Possible") vs "findings support
      the hypothesis that X increases risk" ("Probable" — committed via a
      supporting hypothesis framing).

    Focus only on the epistemic strength of the sentence itself.
    Do NOT judge biological plausibility.

    Return ONLY one of the four labels in upper-case:
    "Fact", "Probable", "Possible", "Doubtful"
    """

    LLM_supporting_sentence: str = dspy.InputField(
        desc="The evidence sentence to be assessed for factuality."
    )
    subject_name: str = dspy.InputField(
        desc="Name of the source/cause entity in the relation."
    )
    subject_type: str = dspy.InputField(
        desc="Biological type of the subject entity (e.g. Gene, Chemical, Disease)."
    )
    object_name: str = dspy.InputField(
        desc="Name of the target/effect entity in the relation."
    )
    object_type: str = dspy.InputField(
        desc="Biological type of the object entity."
    )
    correlation_type: str = dspy.InputField(
        desc="'positive correlation' or 'negative correlation'."
    )

    factuality_label: str = dspy.OutputField(
        desc=(
            "Exactly one of: "
            "'Fact', 'Probable', 'Possible', 'Doubtful', "
            "No other values are permitted."
        )
    )


# ---------------------------------------------------------------------------
# DSPy Module
# ---------------------------------------------------------------------------

# Maps fuzzy substrings → canonical label (checked in priority order)
_FUZZY_MAP = [
    ("doubtful",     "Doubtful"),
    ("probable",     "Probable"),
    ("possible",     "Possible"),
    ("fact",         "Fact"),
]
 


def _normalise_label(raw: str) -> str:
    """
    Normalise the raw model output to one of the seven valid labels.
    Falls back to "UNKNOWN" if nothing matches.
    """
    cleaned = (raw or "").strip().upper()
    if cleaned in VALID_LABELS:
        return cleaned

    # Fuzzy rescue: scan for substrings in priority order
    for fragment, canonical in _FUZZY_MAP:
        if fragment in cleaned.lower():
            return canonical

    return "UNKNOWN"


class FactualityAnnotatorModule(dspy.Module):
    """
    DSPy module that assigns one of the seven SemRep factuality labels to an
    evidence sentence. Uses ChainOfThought so the model can reason about
    epistemic markers before committing to a label.
    """

    def __init__(self):
        super().__init__()
        self.annotate = dspy.ChainOfThought(FactualitySignature)

    def forward(
        self,
        LLM_supporting_sentence: str,
        subject_name: str,
        subject_type: str,
        object_name: str,
        object_type: str,
        correlation_type: str,
    ) -> dspy.Prediction:
        prediction = self.annotate(
            LLM_supporting_sentence=LLM_supporting_sentence,
            subject_name=subject_name,
            subject_type=subject_type,
            object_name=object_name,
            object_type=object_type,
            correlation_type=correlation_type,
        )

        prediction.factuality_label = _normalise_label(prediction.factuality_label)
        return prediction


# ---------------------------------------------------------------------------
# High-level annotator
# ---------------------------------------------------------------------------

class FactualityAnnotator:
    """
    High-level interface that wraps the DSPy factuality module.

    Args:
        lm: A dspy.LM instance. If None, uses whatever is configured as the
            global DSPy LM.

    Example:
        lm = dspy.LM("gemini/gemini-2.5-flash", api_key=...)
        annotator = FactualityAnnotator(lm=lm)
        result = annotator.annotate(
            LLM_supporting_sentence="Nifedipine increased renal blood flow.",
            subject_name="Nifedipine",
            subject_type="Chemical",
            object_name="Renal Blood Flow",
            object_type="Physiological Function",
            correlation_type="positive correlation",
        )
        print(result.factuality_label)   # ""Fact""
        print(result.reasoning)          # CoT trace
    """

    def __init__(self, lm: Optional[object] = None):
        self.module = FactualityAnnotatorModule()
        if lm is not None:
            self.module.set_lm(lm)

    def annotate(
        self,
        LLM_supporting_sentence: str,
        subject_name: str,
        subject_type: str,
        object_name: str,
        object_type: str,
        correlation_type: str,
    ) -> dspy.Prediction:
        """
        Annotate a single evidence sentence with a factuality label.

        Returns:
            dspy.Prediction with fields:
              .factuality_label  — one of the seven VALID_LABELS, or "UNKNOWN"
              .reasoning         — CoT reasoning trace
        """
        return self.module(
            LLM_supporting_sentence=LLM_supporting_sentence,
            subject_name=subject_name,
            subject_type=subject_type,
            object_name=object_name,
            object_type=object_type,
            correlation_type=correlation_type,
        )

    def annotate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Annotate all rows in a DataFrame produced by get_matches().
        Adds two new columns:
          - llm_factuality_label     : the predicted label
          - llm_factuality_reasoning : the CoT reasoning trace

        Rows with a missing/empty LLM_supporting_sentence are skipped (label = "SKIPPED").
        """
        labels     = []
        reasonings = []

        for i, row in df.iterrows():
            sentence = str(row.get("LLM_supporting_sentence") or "").strip()
            if not sentence:
                labels.append("SKIPPED")
                reasonings.append("No evidence sentence available.")
                continue

            try:
                pred = self.annotate(
                    LLM_supporting_sentence=sentence,
                    subject_name=str(row.get("ikraph_subject_name") or ""),
                    subject_type=str(row.get("ikraph_subject_type") or ""),
                    object_name=str(row.get("ikraph_object_name") or ""),
                    object_type=str(row.get("ikraph_object_type") or ""),
                    correlation_type=str(row.get("ikraph_correlation_type") or ""),
                )
                labels.append(pred.factuality_label)
                reasonings.append(pred.reasoning)
            except Exception as e:
                labels.append("ERROR")
                reasonings.append(f"Exception: {e}")

            # Progress indicator every 50 rows
            if (i + 1) % 50 == 0:
                print(f"  Annotated {i + 1}/{len(df)} rows …")

        df = df.copy()
        df["llm_factuality_label"]     = labels
        df["llm_factuality_reasoning"] = reasonings
        return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    MODEL    = "gemini-2.5-flash"
    LM_MODEL = "gemini/" + MODEL
    OUT_PATH = f"results/LLM_annotated_matches_{MODEL}_Factuality.json"

    # ---- Load data ---------------------------------------------------------
    print(f"Loading matches from: {FACTUALITY_MATCHES_PATH}")
    df = get_matches(FACTUALITY_MATCHES_PATH)
    print(f"  {len(df)} rows loaded.")

    # ---- Initialise LM and annotator ---------------------------------------
    print(f"Configuring LM: {LM_MODEL}")
    lm = dspy.LM(LM_MODEL, api_key=os.environ["GOOGLE_API_KEY"])
    dspy.configure(lm=lm)

    annotator = FactualityAnnotator(lm=lm)

    # ---- Run annotation ----------------------------------------------------
    print("\nAnnotating factuality labels …")
    df_annotated = annotator.annotate_dataframe(df)

    # ---- Summary -----------------------------------------------------------
    print("\nLabel distribution:")
    print(df_annotated["llm_factuality_label"].value_counts().to_string())

    # ---- Write results -----------------------------------------------------
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    records = df_annotated.to_dict(orient="records")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(records)} annotated records written to {OUT_PATH}")