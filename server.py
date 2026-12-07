import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.nlp_pipeline.linguistic import analyze_narrative_linguistics
from backend.nlp_pipeline.knowledge_graph import AviationKnowledgeGraph
from backend.nlp_pipeline.scoring_engine import LatentHazardEngine

app = FastAPI(
    title="AeroSentry-X Neuro-Symbolic Aviation Safety Intelligence API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = os.path.join("data", "aviation_reports.csv")
df = pd.read_csv(DATA_PATH)

engine = LatentHazardEngine(df, analyze_narrative_linguistics)
engine.fit()

kg = AviationKnowledgeGraph()
for idx, row in engine.df.iterrows():
    concepts = engine.linguistic_records[idx]["canonical_concepts"]
    kg.ingest_report(row.to_dict(), concepts)

class TextQuery(BaseModel):
    text: str

@app.get("/api/overview")
def get_overview():
    candidates = engine.compute_latent_hazard_candidates()
    sparql_signals = kg.query_latent_signals_sparql()
    return {
        "total_reports": int(len(engine.df)),
        "high_priority_signals": sum(1 for c in candidates if c["status"] == "HIGH PRIORITY"),
        "emerging_signals": sum(1 for c in candidates if c["status"] == "EMERGING"),
        "candidates": candidates,
        "sparql_corroborations": sparql_signals,
        "kg_triples_sample": kg.export_triples_sample(20)
    }

@app.get("/api/reports")
def get_reports():
    records = []
    for idx, row in engine.df.iterrows():
        records.append({
            "report_id": row["report_id"],
            "date": row["date"],
            "year": int(row["year"]),
            "reporter_role": row["reporter_role"],
            "aircraft_type": row["aircraft_type"],
            "phase_of_flight": row["phase_of_flight"],
            "narrative": row["narrative"],
            "canonical_concepts": row["canonical_concepts"],
            "cluster_id": int(row["cluster_id"]),
            "ml_risk_prob": float(row["ml_risk_prob"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "linguistics": engine.linguistic_records[idx]
        })
    return {"reports": records}

@app.get("/api/similar/{report_id}")
def get_similar(report_id: str):
    results = engine.find_similar_reports(report_id, top_k=5)
    if not results:
        raise HTTPException(status_code=404, detail="Report ID not found")
    return {"source_id": report_id, "similar_reports": results}

@app.post("/api/analyze-custom")
def analyze_custom_narrative(payload: TextQuery):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    analysis = analyze_narrative_linguistics(payload.text)
    return {"input": payload.text, "analysis": analysis}

# Mount interactive dashboard UI directly on root
if os.path.exists("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
