"""
Certainty Annotator for iKraph Relations
==========================================
Given an evidence sentence and relation metadata (subject, object, correlation
type), annotates the sentence with a factuality/certainty label:

  - "Certain"  — the text asserts the relation as an established fact
                 e.g. "Our results show that A causes B"
  - "Probable" — the text hedges somewhat but leans toward the relation
                 e.g. "Our results suggest that A likely causes B"
  - "Doubtful" — the text is highly speculative or explicitly uncertain
                 e.g. "It might be the case that A causes B"

Usage:
    annotator = CertaintyAnnotator(lm=lm)
    result = annotator.annotate(
        clue_sentence="Clofibrate significantly increased PPARalpha expression.",
        subject_name="Clofibrate",
        subject_type="Chemical",
        object_name="PPARalpha",
        object_type="Gene",
        correlation_type="positive correlation",
    )
    print(result.certainty_label)   # "Certain" | "Probable" | "Doubtful"
    print(result.reasoning)         # CoT explanation
"""

import json
import pandas as pd
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import os

import dspy

GENIA_MATCHES_PATH = "../../../Test framework/FINAL_relation_matchings_found/iKraph-GENIA/summary_matches_genia_UMLS_full_clue.json"

VALID_LABELS = {"Certain", "Probable", "Doubtful"}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def get_matches(path: str) -> pd.DataFrame:
    with open(path) as f:
        d = json.load(f)
    records = []
    for entry in d:
        records.append({
            "factuality_label":       entry.get("factuality_label"),
            "clue_sentence":          entry.get("clue_text"),
            "ikraph_subject_name":    entry.get("ikraph_subject_name"),
            "ikraph_subject_type":    entry.get("ikraph_subject_type"),
            "ikraph_object_name":     entry.get("ikraph_object_name"),
            "ikraph_object_type":     entry.get("ikraph_object_type"),
            "ikraph_relation_direction": entry.get("relation_direction"),
            "ikraph_correlation_type":   entry.get("correlation_type"),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# DSPy Signature
# ---------------------------------------------------------------------------

class CertaintySignature(dspy.Signature):
    """
    You are a biomedical text analyst. You are given a single evidence sentence
    extracted from a scientific abstract, together with metadata about the
    biological relation it describes.

    Your task is to assess how certain the sentence is about the relation,
    and assign exactly one of the following labels:

      Certain  — The sentence states the relation as an established fact or
                 a direct experimental finding with no hedging.
                 Examples of certain language: "show that", "demonstrate",
                 "confirm", "establish", "significantly increased/decreased",
                 "causes", "results in", "leads to".

      Probable — The sentence leans toward the relation but uses mild hedging
                 or qualifications. The relation is supported but not declared
                 as absolute.
                 Examples of probable language: "suggest", "indicate",
                 "appear to", "likely", "may", "could", "are associated with",
                 "implicate", "is able to".

      Doubtful — The sentence is highly speculative, explicitly uncertain, or
                 the relation is framed as a hypothesis or possibility rather
                 than a finding.
                 Examples of doubtful language: "might", "possibly",
                 "it is not known whether", "we hypothesise", "speculate",
                 "cannot rule out", "remains unclear", "it is conceivable".

    Focus only on the epistemic strength of the sentence itself — how strongly
    the authors commit to the stated relation. Do NOT judge the biological
    plausibility of the relation.

    Return ONLY one of the three labels: Certain, Probable, or Doubtful.
    """

    clue_sentence:    str = dspy.InputField(
        desc="The evidence sentence to be assessed for certainty."
    )
    subject_name:     str = dspy.InputField(
        desc="Name of the source/cause entity in the relation."
    )
    subject_type:     str = dspy.InputField(
        desc="Biological type of the subject entity (e.g. Gene, Chemical, Disease)."
    )
    object_name:      str = dspy.InputField(
        desc="Name of the target/effect entity in the relation."
    )
    object_type:      str = dspy.InputField(
        desc="Biological type of the object entity."
    )
    correlation_type: str = dspy.InputField(
        desc="'positive correlation' or 'negative correlation'."
    )

    certainty_label: str = dspy.OutputField(
        desc=(
            "Exactly one of: 'Certain', 'Probable', or 'Doubtful'. "
            "No other values are permitted."
        )
    )


# ---------------------------------------------------------------------------
# DSPy Module
# ---------------------------------------------------------------------------

class CertaintyAnnotatorModule(dspy.Module):
    """
    DSPy module that assigns a certainty label to an evidence sentence.
    Uses ChainOfThought so the model can reason about hedging language before
    committing to a label.
    """

    def __init__(self):
        super().__init__()
        self.annotate = dspy.ChainOfThought(CertaintySignature)

    def forward(
        self,
        clue_sentence: str,
        subject_name: str,
        subject_type: str,
        object_name: str,
        object_type: str,
        correlation_type: str,
    ) -> dspy.Prediction:
        prediction = self.annotate(
            clue_sentence=clue_sentence,
            subject_name=subject_name,
            subject_type=subject_type,
            object_name=object_name,
            object_type=object_type,
            correlation_type=correlation_type,
        )

        # Normalise: strip whitespace, fix capitalisation, reject unexpected values.
        label = (prediction.certainty_label or "").strip().capitalize()
        if label not in VALID_LABELS:
            # Attempt a fuzzy rescue before giving up
            label_lower = label.lower()
            if "certain" in label_lower:
                label = "Certain"
            elif "probable" in label_lower or "likely" in label_lower:
                label = "Probable"
            elif "doubtful" in label_lower or "uncertain" in label_lower or "possible" in label_lower:
                label = "Doubtful"
            else:
                label = "UNKNOWN"

        prediction.certainty_label = label
        return prediction


# ---------------------------------------------------------------------------
# High-level annotator
# ---------------------------------------------------------------------------

class CertaintyAnnotator:
    """
    High-level interface that wraps the DSPy certainty module.

    Args:
        lm: A dspy.LM instance. If None, uses whatever is configured as the
            global DSPy LM.

    Example:
        lm = dspy.LM("gemini/gemini-2.5-flash", api_key=...)
        annotator = CertaintyAnnotator(lm=lm)
        result = annotator.annotate(
            clue_sentence="We show that X causes Y.",
            subject_name="X", subject_type="Chemical",
            object_name="Y",  object_type="Gene",
            correlation_type="positive correlation",
        )
        print(result.certainty_label)   # "Certain"
        print(result.reasoning)         # CoT trace
    """

    def __init__(self, lm: Optional[object] = None):
        self.module = CertaintyAnnotatorModule()
        if lm is not None:
            self.module.set_lm(lm)

    def annotate(
        self,
        clue_sentence: str,
        subject_name: str,
        subject_type: str,
        object_name: str,
        object_type: str,
        correlation_type: str,
    ) -> dspy.Prediction:
        """
        Annotate a single evidence sentence with a certainty label.

        Returns:
            dspy.Prediction with fields:
              .certainty_label  — "Certain", "Probable", "Doubtful", or "UNKNOWN"
              .reasoning        — CoT reasoning trace
        """
        return self.module(
            clue_sentence=clue_sentence,
            subject_name=subject_name,
            subject_type=subject_type,
            object_name=object_name,
            object_type=object_type,
            correlation_type=correlation_type,
        )

    def annotate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Annotate all rows in a DataFrame that have the columns produced by
        get_matches(). Adds two new columns:
          - llm_certainty_label  : the predicted label
          - llm_certainty_reasoning : the CoT reasoning trace

        Rows with a missing/empty clue_sentence are skipped (label = "SKIPPED").
        """
        labels    = []
        reasonings = []

        for i, row in df.iterrows():
            sentence = str(row.get("clue_sentence") or "").strip()
            if not sentence:
                labels.append("SKIPPED")
                reasonings.append("No evidence sentence available.")
                continue

            try:
                pred = self.annotate(
                    clue_sentence=sentence,
                    subject_name=str(row.get("ikraph_subject_name") or ""),
                    subject_type=str(row.get("ikraph_subject_type") or ""),
                    object_name=str(row.get("ikraph_object_name") or ""),
                    object_type=str(row.get("ikraph_object_type") or ""),
                    correlation_type=str(row.get("ikraph_correlation_type") or ""),
                )
                labels.append(pred.certainty_label)
                reasonings.append(pred.reasoning)
            except Exception as e:
                labels.append("ERROR")
                reasonings.append(f"Exception: {e}")

            # Progress indicator every 50 rows
            if (i + 1) % 50 == 0:
                print(f"  Annotated {i + 1}/{len(df)} rows …")

        df = df.copy()
        df["llm_certainty_label"]     = labels
        df["llm_certainty_reasoning"] = reasonings
        return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    MODEL = "gemini-2.5-flash"
    LM_MODEL = "gemini/" + MODEL
    OUT_PATH = f"results/LLM_annotated_matches_{MODEL}_GENIA.json"

    # ---- Load data ---------------------------------------------------------
    print(f"Loading matches from: {GENIA_MATCHES_PATH}")
    df = get_matches(GENIA_MATCHES_PATH)
    print(f"  {len(df)} rows loaded.")

    # ---- Initialise LM and annotator ---------------------------------------
    print(f"Configuring LM: {LM_MODEL}")
    lm = dspy.LM(LM_MODEL, api_key=os.environ["GOOGLE_API_KEY"])
    dspy.configure(lm=lm)

    annotator = CertaintyAnnotator(lm=lm)

    # ---- Run annotation ----------------------------------------------------
    print("\nAnnotating certainty labels …")
    df_annotated = annotator.annotate_dataframe(df)

    # ---- Summary -----------------------------------------------------------
    print("\nLabel distribution:")
    print(df_annotated["llm_certainty_label"].value_counts().to_string())

    # ---- Write results -----------------------------------------------------
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    records = df_annotated.to_dict(orient="records")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(records)} annotated records written to {OUT_PATH}")