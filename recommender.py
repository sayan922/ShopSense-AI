from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = Path(__file__).parent / "data"


@dataclass
class Recommendation:
    product_id: int
    name: str
    category: str
    brand: str
    price: float
    score: float


class RecommendationEngine:
    def __init__(self) -> None:
        self.products = pd.read_csv(DATA_DIR / "products.csv")
        self.events = pd.read_csv(DATA_DIR / "customer_events.csv")
        self.products["content"] = (
            self.products["category"].astype(str)
            + " "
            + self.products["brand"].astype(str)
            + " "
            + self.products["description"].astype(str)
        )

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.product_matrix = self.vectorizer.fit_transform(self.products["content"])
        self.product_index = {
            int(row.product_id): idx for idx, row in self.products.iterrows()
        }
        self.customer_ids = sorted(self.events["customer_id"].astype(str).unique().tolist())
        self.stats = self._build_stats()
        self.popular_products = self._build_popularity_ranking()

    def _build_stats(self) -> Dict[str, int]:
        return {
            "products": int(self.products.shape[0]),
            "customers": int(self.events["customer_id"].nunique()),
            "events": int(self.events.shape[0]),
        }

    def _build_popularity_ranking(self) -> List[int]:
        weights = {"view": 1, "purchase": 3}
        scored = (
            self.events.assign(weight=self.events["event_type"].map(weights).fillna(1))
            .groupby("product_id")["weight"]
            .sum()
            .sort_values(ascending=False)
        )
        return [int(product_id) for product_id in scored.index.tolist()]

    def get_customer_history(self, customer_id: str) -> List[Dict[str, str]]:
        history = self.events[self.events["customer_id"].astype(str) == str(customer_id)]
        merged = history.merge(self.products, on="product_id", how="left")
        rows = []
        for _, row in merged.sort_values("timestamp", ascending=False).iterrows():
            rows.append(
                {
                    "event_type": str(row["event_type"]),
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                    "brand": str(row["brand"]),
                    "image_file": str(row.get("image_file", "")),
                }
            )
        return rows

    def recommend_for_customer(self, customer_id: str, top_n: int = 5) -> List[Dict[str, str]]:
        history = self.events[self.events["customer_id"].astype(str) == str(customer_id)]
        if history.empty:
            return self._popular_fallback(top_n)

        user_vector = None
        interacted_product_ids = set()
        weights = {"view": 1.0, "purchase": 3.0}

        for _, event in history.iterrows():
            product_id = int(event["product_id"])
            interacted_product_ids.add(product_id)
            idx = self.product_index.get(product_id)
            if idx is None:
                continue
            product_vector = self.product_matrix[idx]
            weight = weights.get(str(event["event_type"]), 1.0)
            user_vector = product_vector * weight if user_vector is None else user_vector + product_vector * weight

        if user_vector is None:
            return self._popular_fallback(top_n)

        scores = cosine_similarity(user_vector, self.product_matrix).flatten()
        ranked_indices = scores.argsort()[::-1]

        recommendations: List[Dict[str, str]] = []
        for idx in ranked_indices:
            product_id = int(self.products.iloc[idx]["product_id"])
            if product_id in interacted_product_ids:
                continue
            recommendations.append(self._format_recommendation(idx, float(scores[idx])))
            if len(recommendations) >= top_n:
                break

        if len(recommendations) < top_n:
            needed = top_n - len(recommendations)
            existing_ids = {item["product_id"] for item in recommendations}
            for fallback in self._popular_fallback(top_n * 2):
                if fallback["product_id"] in interacted_product_ids or fallback["product_id"] in existing_ids:
                    continue
                recommendations.append(fallback)
                if len(recommendations) >= top_n:
                    break

        return recommendations[:top_n]

    def _popular_fallback(self, top_n: int) -> List[Dict[str, str]]:
        results = []
        for product_id in self.popular_products:
            idx = self.product_index.get(product_id)
            if idx is None:
                continue
            results.append(self._format_recommendation(idx, score=0.0))
            if len(results) >= top_n:
                break
        return results

    def _format_recommendation(self, product_idx: int, score: float) -> Dict[str, str]:
        row = self.products.iloc[product_idx]
        return {
            "product_id": int(row["product_id"]),
            "name": str(row["name"]),
            "category": str(row["category"]),
            "brand": str(row["brand"]),
            "price": float(row["price"]),
            "image_file": str(row.get("image_file", "")),
            "score": round(score, 4),
        }
