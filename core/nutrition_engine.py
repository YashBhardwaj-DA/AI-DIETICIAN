"""
Nutrition Engine: BMR/TDEE computation, macro target calculation, and disease-based filtering.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


# ─── Constants ────────────────────────────────────────────────────────────────

ACTIVITY_MULTIPLIERS = {
    "Sedentary (desk job, little exercise)": 1.2,
    "Lightly Active (1-3 days/week)": 1.375,
    "Moderately Active (3-5 days/week)": 1.55,
    "Very Active (6-7 days/week)": 1.725,
    "Extremely Active (athlete/physical job)": 1.9,
}

GOAL_ADJUSTMENTS = {
    "Lose Weight (aggressive -500 kcal)": -500,
    "Lose Weight (moderate -250 kcal)": -250,
    "Maintain Weight": 0,
    "Gain Muscle (moderate +250 kcal)": +250,
    "Gain Muscle (aggressive +500 kcal)": +500,
}

# Macro split presets per goal (protein%, carbs%, fat%)
MACRO_PRESETS = {
    "Lose Weight (aggressive -500 kcal)": (0.35, 0.35, 0.30),
    "Lose Weight (moderate -250 kcal)": (0.30, 0.40, 0.30),
    "Maintain Weight": (0.25, 0.45, 0.30),
    "Gain Muscle (moderate +250 kcal)": (0.30, 0.45, 0.25),
    "Gain Muscle (aggressive +500 kcal)": (0.35, 0.40, 0.25),
}

# Medical condition → allergen column mapping
CONDITION_ALLERGEN_MAP = {
    "Lactose Intolerance": "is_dairy",
    "Celiac Disease / Gluten Intolerance": "is_gluten",
    "Nut Allergy": "is_nuts",
    "Shellfish Allergy": "is_shellfish",
    "Egg Allergy": "is_eggs",
    "Soy Allergy": "is_soy",
    "Diabetes (Type 2)": None,          # handled via GI filter
    "Hypertension (High BP)": None,     # handled via sodium filter
    "Kidney Disease": None,             # handled via protein cap
    "Heart Disease (Low Fat)": None,    # handled via fat filter
}

DIET_PREFERENCE_MAP = {
    "No Restriction": None,
    "Vegetarian": "is_vegetarian",
    "Vegan": "is_vegan",
}


# ─── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class UserProfile:
    name: str
    age: int
    gender: str          # "Male" | "Female"
    weight_kg: float
    height_cm: float
    activity_level: str
    goal: str
    medical_conditions: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    diet_preference: str = "No Restriction"

    @property
    def bmr(self) -> float:
        """Mifflin-St Jeor equation."""
        if self.gender == "Male":
            return 10 * self.weight_kg + 6.25 * self.height_cm - 5 * self.age + 5
        else:
            return 10 * self.weight_kg + 6.25 * self.height_cm - 5 * self.age - 161

    @property
    def tdee(self) -> float:
        return self.bmr * ACTIVITY_MULTIPLIERS[self.activity_level]

    @property
    def target_calories(self) -> float:
        return max(1200, self.tdee + GOAL_ADJUSTMENTS[self.goal])

    @property
    def macro_targets(self) -> dict[str, float]:
        """Returns macro targets in grams."""
        p_pct, c_pct, f_pct = MACRO_PRESETS[self.goal]
        cal = self.target_calories
        return {
            "protein_g": round((cal * p_pct) / 4, 1),   # 4 kcal/g
            "carbs_g":   round((cal * c_pct) / 4, 1),
            "fat_g":     round((cal * f_pct) / 9, 1),   # 9 kcal/g
        }

    @property
    def bmi(self) -> float:
        return round(self.weight_kg / ((self.height_cm / 100) ** 2), 1)

    @property
    def bmi_category(self) -> str:
        bmi = self.bmi
        if bmi < 18.5: return "Underweight"
        elif bmi < 25.0: return "Normal weight"
        elif bmi < 30.0: return "Overweight"
        else: return "Obese"


@dataclass
class FilterReport:
    original_count: int
    filtered_count: int
    removed_foods: dict[str, list[str]]  # reason → [food names]

    @property
    def removal_pct(self) -> float:
        removed = self.original_count - self.filtered_count
        return round(removed / self.original_count * 100, 1)


# ─── Filtering Engine ─────────────────────────────────────────────────────────

def apply_disease_and_allergy_filters(
    df: pd.DataFrame,
    profile: UserProfile,
) -> tuple[pd.DataFrame, FilterReport]:
    """
    Strictly filters out unsafe foods based on medical conditions, allergies,
    and dietary preferences. Returns filtered DataFrame + detailed report.
    """
    removed: dict[str, list[str]] = {}
    mask = pd.Series(True, index=df.index)

    all_conditions = list(profile.medical_conditions) + list(profile.allergies)

    for condition in all_conditions:
        col = CONDITION_ALLERGEN_MAP.get(condition)
        if col and col in df.columns:
            condition_mask = df[col].astype(bool)
            newly_removed = df[mask & condition_mask]["food_name"].tolist()
            if newly_removed:
                removed[condition] = newly_removed
            mask = mask & ~condition_mask

    # Special medical filters
    if "Diabetes (Type 2)" in all_conditions:
        gi_mask = (df["glycemic_index"] > 55) & (df["glycemic_index"] != 0)
        newly_removed = df[mask & gi_mask]["food_name"].tolist()
        if newly_removed:
            removed["Diabetes (High-GI foods >55)"] = newly_removed
        mask = mask & ~gi_mask

    if "Hypertension (High BP)" in all_conditions:
        sodium_mask = df["sodium_mg"] > 400
        newly_removed = df[mask & sodium_mask]["food_name"].tolist()
        if newly_removed:
            removed["Hypertension (High sodium >400mg)"] = newly_removed
        mask = mask & ~sodium_mask

    if "Heart Disease (Low Fat)" in all_conditions:
        fat_mask = df["fat_g"] > 20
        newly_removed = df[mask & fat_mask]["food_name"].tolist()
        if newly_removed:
            removed["Heart Disease (High-fat >20g)"] = newly_removed
        mask = mask & ~fat_mask

    # Dietary preference filter
    pref_col = DIET_PREFERENCE_MAP.get(profile.diet_preference)
    if pref_col and pref_col in df.columns:
        pref_mask = ~df[pref_col].astype(bool)
        newly_removed = df[mask & pref_mask]["food_name"].tolist()
        if newly_removed:
            removed[f"Diet Preference ({profile.diet_preference})"] = newly_removed
        mask = mask & ~pref_mask

    filtered_df = df[mask].reset_index(drop=True)

    report = FilterReport(
        original_count=len(df),
        filtered_count=len(filtered_df),
        removed_foods=removed,
    )
    return filtered_df, report
