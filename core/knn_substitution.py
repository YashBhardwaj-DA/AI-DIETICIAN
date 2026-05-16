"""
KNN Ingredient Substitution Engine.

Uses K-Nearest Neighbors on normalized macro-nutritional features to find
the closest safe alternatives when a preferred ingredient is unavailable
(due to allergy, medical condition, or dietary preference).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass


# Features used for similarity matching
MACRO_FEATURES = ["calories", "protein_g", "carbs_g", "fat_g", "fiber_g", "sugar_g"]


@dataclass
class SubstitutionResult:
    target_food: str
    reason: str
    substitutes: list[dict]  # [{food_name, food_group, similarity_pct, macros...}]


class KNNSubstitutionEngine:
    """
    Trains a KNN model on normalized macro features of the SAFE (filtered) food database.
    Can then find the closest safe substitutes for any food that was removed.
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.scaler = StandardScaler()
        self.knn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="ball_tree")
        self.feature_matrix: np.ndarray | None = None
        self.safe_df: pd.DataFrame | None = None
        self._fitted = False

    def fit(self, safe_df: pd.DataFrame) -> "KNNSubstitutionEngine":
        """Fit the KNN model on the safe (filtered) food database."""
        if len(safe_df) < self.n_neighbors:
            raise ValueError(
                f"Safe food database too small ({len(safe_df)} items). "
                f"Need at least {self.n_neighbors}."
            )
        self.safe_df = safe_df.copy().reset_index(drop=True)
        X = self.safe_df[MACRO_FEATURES].fillna(0).values
        X_scaled = self.scaler.fit_transform(X)
        self.feature_matrix = X_scaled
        self.knn.fit(X_scaled)
        self._fitted = True
        return self

    def find_substitutes(
        self,
        target_food_row: pd.Series,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Given a food row (from the full DB, possibly unsafe), find the top_k
        closest safe alternatives by Euclidean distance in macro-feature space.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before find_substitutes().")

        # Build a feature vector for the target food
        x = np.array([[target_food_row.get(f, 0) for f in MACRO_FEATURES]], dtype=float)
        x_scaled = self.scaler.transform(x)

        distances, indices = self.knn.kneighbors(x_scaled, n_neighbors=min(top_k, len(self.safe_df)))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            row = self.safe_df.iloc[idx]

            # Compute cosine-distance-based similarity percentage
            # Map Euclidean dist [0, ∞] → similarity [100%, 0%] using exp decay
            similarity_pct = round(float(np.exp(-0.1 * dist) * 100), 1)

            results.append({
                "food_name": row["food_name"],
                "food_group": row["food_group"],
                "similarity_pct": similarity_pct,
                "calories": row["calories"],
                "protein_g": row["protein_g"],
                "carbs_g": row["carbs_g"],
                "fat_g": row["fat_g"],
                "fiber_g": row["fiber_g"],
            })

        return results

    def get_substitutions_for_removed(
        self,
        full_df: pd.DataFrame,
        removed_foods: dict[str, list[str]],
        top_k: int = 3,
    ) -> list[SubstitutionResult]:
        """
        For each removed food, find KNN-based substitutes from the safe pool.
        Returns a list of SubstitutionResult objects.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before get_substitutions_for_removed().")

        results = []
        processed = set()

        for reason, food_names in removed_foods.items():
            for food_name in food_names:
                if food_name in processed:
                    continue
                processed.add(food_name)

                rows = full_df[full_df["food_name"] == food_name]
                if rows.empty:
                    continue

                target_row = rows.iloc[0]
                try:
                    substitutes = self.find_substitutes(target_row, top_k=top_k)
                    results.append(SubstitutionResult(
                        target_food=food_name,
                        reason=reason,
                        substitutes=substitutes,
                    ))
                except Exception:
                    continue

        return results

    def get_high_protein_alternatives(
        self,
        profile_protein_target_g: float,
        top_k: int = 8,
    ) -> list[dict]:
        """
        Specialized query: find foods with protein closest to target from safe pool.
        Uses KNN with a protein-weighted feature vector.
        """
        if not self._fitted or self.safe_df is None:
            raise RuntimeError("Call fit() first.")

        # Create a "target" food with desired protein, average everything else
        avg = self.safe_df[MACRO_FEATURES].mean()
        target = avg.copy()
        target["protein_g"] = profile_protein_target_g

        x = np.array([[target[f] for f in MACRO_FEATURES]])
        x_scaled = self.scaler.transform(x)

        distances, indices = self.knn.kneighbors(x_scaled, n_neighbors=min(top_k, len(self.safe_df)))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            row = self.safe_df.iloc[idx]
            similarity_pct = round(float(np.exp(-0.1 * dist) * 100), 1)
            results.append({
                "food_name": row["food_name"],
                "food_group": row["food_group"],
                "similarity_pct": similarity_pct,
                "calories": row["calories"],
                "protein_g": row["protein_g"],
                "carbs_g": row["carbs_g"],
                "fat_g": row["fat_g"],
                "fiber_g": row["fiber_g"],
            })
        return results
