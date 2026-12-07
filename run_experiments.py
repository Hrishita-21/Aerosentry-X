import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from backend.nlp_pipeline.linguistic import analyze_narrative_linguistics
from backend.nlp_pipeline.scoring_engine import LatentHazardEngine

def run_ablation_benchmark():
    df = pd.read_csv("data/aviation_reports.csv")
    # Ground truth proxy: reports belonging to the emerging B737 Engine Vibration / Fuel Metering trend
    y_true = df["narrative"].str.contains("vibration|rough|shaking|shudder|fuel", case=False).astype(int)

    # Baseline 1: Keyword-only ("vibration")
    y_keyword = df["narrative"].str.contains("vibration", case=False).astype(int)

    # Proposed Neuro-Symbolic Concept + ML Engine
    engine = LatentHazardEngine(df, analyze_narrative_linguistics)
    engine.fit()
    y_proposed = (engine.df["ml_risk_prob"] >= 0.5).astype(int)

    print("=== AeroSentry-X Ablation & Baseline Evaluation ===")
    for name, preds in [("Baseline 1 (Exact Keyword 'vibration')", y_keyword), ("AeroSentry-X (Ontology + TF-IDF + ML)", y_proposed)]:
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        print(f"{name:40s} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")

if __name__ == "__main__":
    run_ablation_benchmark()
