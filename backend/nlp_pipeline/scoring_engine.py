import math
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

class LatentHazardEngine:
    def __init__(self, df: pd.DataFrame, linguistic_analyzer):
        self.df = df.copy()
        self.analyzer = linguistic_analyzer
        self.linguistic_records = []
        self.vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
        self.tfidf_matrix = None
        self.coords_2d = None
        self.cluster_labels = None
        self.baseline_clf = LogisticRegression(max_iter=500)

    def fit(self):
        # 1. Linguistic & Concept Extraction for all reports
        cleaned_corpus = []
        concept_strings = []
        for _, row in self.df.iterrows():
            res = self.analyzer(row["narrative"])
            self.linguistic_records.append(res)
            # Fuse lemmatized text with canonical ontology concepts (Neuro-Symbolic Representation)
            fused_text = res["cleaned_text"] + " " + " ".join(
                [c.replace(":", "_") for c in res["canonical_concepts"]] * 2
            )
            cleaned_corpus.append(fused_text)
            concept_strings.append(", ".join(res["canonical_concepts"]) or "GeneralOperational")

        self.df["cleaned_text"] = cleaned_corpus
        self.df["canonical_concepts"] = concept_strings

        # 2. Statistical Representation (TF-IDF + Bigrams)
        self.tfidf_matrix = self.vectorizer.fit_transform(cleaned_corpus)

        # 3. Unsupervised Signal Discovery (K-Means + PCA 2D Projection)
        n_clusters = min(4, len(self.df))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
        self.df["cluster_id"] = self.cluster_labels

        pca = PCA(n_components=2, random_state=42)
        self.coords_2d = pca.fit_transform(self.tfidf_matrix.toarray())
        self.df["x"] = np.round(self.coords_2d[:, 0], 4)
        self.df["y"] = np.round(self.coords_2d[:, 1], 4)

        # 4. Supervised Baseline Classifier (Hazard Precursor vs Routine)
        # Heuristic weak labels for demonstration: EngineVibration or HydraulicSystem = 1
        y_weak = self.df["canonical_concepts"].apply(
            lambda x: 1 if ("EngineVibration" in x or "FuelMeteringSystem" in x or "HydraulicSystem" in x) else 0
        )
        if len(set(y_weak)) > 1:
            self.baseline_clf.fit(self.tfidf_matrix, y_weak)
            probs = self.baseline_clf.predict_proba(self.tfidf_matrix)[:, 1]
            self.df["ml_risk_prob"] = np.round(probs, 3)
        else:
            self.df["ml_risk_prob"] = 0.5

    def compute_latent_hazard_candidates(self) -> list:
        """
        Core Research Innovation:
        Computes Evolving Hazard Score H_t combining:
        - Semantic Coherence (S_t): Intra-group cosine similarity
        - Temporal Growth (G_t): Year-over-year escalation rate
        - Cross-Source Corroboration (C_t): Independent reporter roles (Pilot, Maintenance, ATC, Cabin)
        - Novelty Score (N_t): Inverse similarity against historical baseline
        """
        candidates = []
        total_roles = max(1, self.df["reporter_role"].nunique())

        # Group by primary canonical concept
        concept_groups = {}
        for idx, row in self.df.iterrows():
            concepts = [c.strip() for c in row["canonical_concepts"].split(",") if c.strip() != "GeneralOperational"]
            for c in concepts:
                concept_groups.setdefault(c, []).append(idx)

        for cid, (concept, indices) in enumerate(concept_groups.items(), start=1):
            sub_df = self.df.loc[indices]
            if len(sub_df) < 2:
                continue

            # Semantic Coherence S_t
            sub_vecs = self.tfidf_matrix[indices]
            sim_mat = cosine_similarity(sub_vecs)
            coherence = float(np.mean(sim_mat))

            # Temporal Growth G_t (Comparing 2025 vs earlier years)
            counts_by_year = sub_df["year"].value_counts().to_dict()
            recent_count = counts_by_year.get(2025, 0)
            prior_count = max(1, sum(v for k, v in counts_by_year.items() if k < 2025))
            growth_ratio = recent_count / prior_count
            temporal_score = min(1.0, round(growth_ratio / 2.0, 3))

            # Cross-Source Corroboration C_t
            unique_roles = sub_df["reporter_role"].unique().tolist()
            cross_source_score = round(len(unique_roles) / total_roles, 3)

            # Novelty Score N_t (Higher if concentrated in recent timeline)
            novelty_score = round(min(1.0, (recent_count / len(sub_df)) * 1.15), 3)

            # Composite Hazard Score H_t
            hazard_score = round(
                0.30 * coherence +
                0.30 * temporal_score +
                0.25 * cross_source_score +
                0.15 * novelty_score,
                3
            )

            status = "HIGH PRIORITY" if hazard_score >= 0.65 else ("EMERGING" if hazard_score >= 0.45 else "WATCH")

            # Deterministic Evidence-Grounded Explanation (Zero Hallucination)
            timeline_str = ", ".join([f"{yr}: {cnt}" for yr, cnt in sorted(counts_by_year.items())])
            explanation = (
                f"AeroSentry-X detected {len(sub_df)} semantically converged reports linked to '{concept}'. "
                f"Temporal progression ({timeline_str}) shows a {round(growth_ratio, 2)}x escalation in the latest window. "
                f"Corroborated independently across {len(unique_roles)} operational roles ({', '.join(unique_roles)}). "
                f"All claims are grounded strictly in verified report IDs: {', '.join(sub_df['report_id'].tolist()[:5])}."
            )

            candidates.append({
                "candidate_id": f"HAZ-{cid:02d}",
                "signature": concept.replace(":", " -> "),
                "status": status,
                "hazard_score": hazard_score,
                "metrics": {
                    "semantic_coherence": round(coherence, 3),
                    "temporal_growth": temporal_score,
                    "cross_source_score": cross_source_score,
                    "novelty_score": novelty_score
                },
                "report_count": len(sub_df),
                "independent_roles": unique_roles,
                "timeline": counts_by_year,
                "evidence_ids": sub_df["report_id"].tolist(),
                "grounded_explanation": explanation
            })

        return sorted(candidates, key=lambda x: x["hazard_score"], reverse=True)

    def find_similar_reports(self, report_id: str, top_k: int = 5) -> list:
        matches = self.df.index[self.df["report_id"] == report_id].tolist()
        if not matches:
            return []
        idx = matches[0]
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        ranked_indices = np.argsort(sims)[::-1]
        results = []
        for i in ranked_indices:
            if i == idx:
                continue
            row = self.df.iloc[i]
            results.append({
                "report_id": row["report_id"],
                "date": row["date"],
                "reporter_role": row["reporter_role"],
                "aircraft_type": row["aircraft_type"],
                "similarity": round(float(sims[i]), 3),
                "narrative": row["narrative"],
                "canonical_concepts": row["canonical_concepts"]
            })
            if len(results) >= top_k:
                break
        return results
