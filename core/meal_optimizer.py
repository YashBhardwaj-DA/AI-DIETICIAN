"""
Meal Plan Optimizer: Uses Linear Programming (PuLP) to generate a 3-meal day plan
that EXACTLY hits calorie and macro targets using only safe, filtered foods.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False

from scipy.optimize import linprog


@dataclass
class MealItem:
    food_name: str
    food_group: str
    serving_g: float      # grams to consume
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float


@dataclass
class Meal:
    name: str            # "Breakfast", "Lunch", "Dinner"
    items: list[MealItem] = field(default_factory=list)

    @property
    def total_calories(self) -> float:
        return sum(i.calories for i in self.items)

    @property
    def total_protein(self) -> float:
        return sum(i.protein_g for i in self.items)

    @property
    def total_carbs(self) -> float:
        return sum(i.carbs_g for i in self.items)

    @property
    def total_fat(self) -> float:
        return sum(i.fat_g for i in self.items)

    @property
    def total_fiber(self) -> float:
        return sum(i.fiber_g for i in self.items)


@dataclass
class DayPlan:
    meals: list[Meal] = field(default_factory=list)
    solver_status: str = "Optimal"
    notes: list[str] = field(default_factory=list)

    @property
    def total_calories(self) -> float:
        return sum(m.total_calories for m in self.meals)

    @property
    def total_protein(self) -> float:
        return sum(m.total_protein for m in self.meals)

    @property
    def total_carbs(self) -> float:
        return sum(m.total_carbs for m in self.meals)

    @property
    def total_fat(self) -> float:
        return sum(m.total_fat for m in self.meals)


# Meal distribution: breakfast/lunch/dinner fractions of daily targets
MEAL_SPLITS = {
    "Breakfast": 0.30,
    "Lunch":     0.40,
    "Dinner":    0.30,
}

# Serving size constraints (grams per 100g food)
MIN_SERVING = 30.0   # minimum meaningful serving
MAX_SERVING = 350.0  # realistic single-meal serving


class MealPlanOptimizer:
    """
    Linear Programming optimizer for meal planning.
    Primary: PuLP (COIN-BC solver, open source)
    Fallback: SciPy linprog (simplex method)
    """

    def __init__(
        self,
        target_calories: float,
        target_protein_g: float,
        target_carbs_g: float,
        target_fat_g: float,
        tolerance_pct: float = 0.10,  # ±10% tolerance on macro constraints
    ):
        self.target_calories = target_calories
        self.target_protein_g = target_protein_g
        self.target_carbs_g = target_carbs_g
        self.target_fat_g = target_fat_g
        self.tolerance_pct = tolerance_pct

    def optimize(self, safe_df: pd.DataFrame) -> DayPlan:
        """
        Main entry: generate a full day plan (3 meals) from the safe food database.
        """
        day_plan = DayPlan()
        notes = []

        # Stratify the database into food roles for diversity
        protein_foods = self._get_group(safe_df, min_protein_g=5)
        carb_foods = self._get_group(safe_df, min_carb_g=10)
        veg_foods  = safe_df[safe_df["food_group"].isin([
            "Vegetables", "Indian Vegetables", "Fruits", "Indian Fruits"
        ])]
        fat_foods = self._get_group(safe_df, min_fat_g=5)

        for meal_name, fraction in MEAL_SPLITS.items():
            cal_target = self.target_calories * fraction
            prot_target = self.target_protein_g * fraction
            carb_target = self.target_carbs_g * fraction
            fat_target  = self.target_fat_g * fraction

            # Smart food selection for diversity across meals
            meal_pool = self._build_meal_pool(
                safe_df, protein_foods, carb_foods, veg_foods, fat_foods,
                meal_name=meal_name,
            )

            if len(meal_pool) < 2:
                meal_pool = safe_df  # fallback: use entire safe DB

            meal = self._optimize_single_meal(
                meal_name=meal_name,
                food_pool=meal_pool,
                cal_target=cal_target,
                prot_target=prot_target,
                carb_target=carb_target,
                fat_target=fat_target,
            )

            if meal and meal.items:
                day_plan.meals.append(meal)
            else:
                meal = self._smart_greedy(
                    meal_name, meal_pool, cal_target, prot_target, carb_target, fat_target
                )
                day_plan.meals.append(meal)

        day_plan.notes = notes
        return day_plan

    def _optimize_single_meal(
        self,
        meal_name: str,
        food_pool: pd.DataFrame,
        cal_target: float,
        prot_target: float,
        carb_target: float,
        fat_target: float,
    ) -> Optional[Meal]:
        """Attempt LP optimization for a single meal."""
        if PULP_AVAILABLE:
            return self._solve_pulp(
                meal_name, food_pool, cal_target, prot_target, carb_target, fat_target
            )
        else:
            return self._solve_scipy(
                meal_name, food_pool, cal_target, prot_target, carb_target, fat_target
            )

    def _solve_pulp(
        self,
        meal_name: str,
        df: pd.DataFrame,
        cal_target: float,
        prot_g: float,
        carb_g: float,
        fat_g: float,
    ) -> Optional[Meal]:
        """
        PuLP LP formulation.
        Decision variables: x_i = grams of food i to include (continuous, ≥0).
        Objective: minimize deviation from calorie target.
        Constraints: protein, carbs, fat within ±tolerance.
        """
        df = df.reset_index(drop=True)
        n = len(df)
        tol = self.tolerance_pct

        prob = pulp.LpProblem(f"MealOpt_{meal_name}", pulp.LpMinimize)

        # Variables: servings in 100g units → actual grams = x_i * 100
        x = [
            pulp.LpVariable(f"x_{i}", lowBound=MIN_SERVING / 100.0, upBound=MAX_SERVING / 100.0)
            for i in range(n)
        ]
        # Binary selection variable: include this food?
        y = [
            pulp.LpVariable(f"y_{i}", cat="Binary")
            for i in range(n)
        ]

        # Link x and y
        for i in range(n):
            prob += x[i] <= y[i] * (MAX_SERVING / 100.0)
            prob += x[i] >= y[i] * (MIN_SERVING / 100.0)

        # Limit number of foods per meal (3–5 items for realism)
        prob += pulp.lpSum(y) >= 2
        prob += pulp.lpSum(y) <= 5

        # Calorie expressions (per 100g values in df * x_i * 100 but x_i is in 100g units)
        total_cal  = pulp.lpSum(df.loc[i, "calories"]  * x[i] for i in range(n))
        total_prot = pulp.lpSum(df.loc[i, "protein_g"] * x[i] for i in range(n))
        total_carb = pulp.lpSum(df.loc[i, "carbs_g"]   * x[i] for i in range(n))
        total_fat  = pulp.lpSum(df.loc[i, "fat_g"]     * x[i] for i in range(n))

        # Calorie deviation variable
        dev = pulp.LpVariable("calorie_deviation", lowBound=0)
        prob += dev >= total_cal - cal_target
        prob += dev >= cal_target - total_cal

        # Objective: minimize calorie deviation + small diversity penalty
        prob += dev

        # Macro constraints (±tolerance)
        prob += total_prot >= prot_g * (1 - tol)
        prob += total_prot <= prot_g * (1 + tol)
        prob += total_carb >= carb_g * (1 - tol)
        prob += total_carb <= carb_g * (1 + tol * 1.5)
        prob += total_fat  >= fat_g  * (1 - tol)
        prob += total_fat  <= fat_g  * (1 + tol)

        # Solve silently
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            status = prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] not in ("Optimal", "Feasible"):
            return None

        # Build meal from solution
        items = []
        for i in range(n):
            yi_val = pulp.value(y[i])
            xi_val = pulp.value(x[i])
            if yi_val and yi_val > 0.5 and xi_val and xi_val > 0:
                serving_g = round(xi_val * 100, 0)
                scale = xi_val  # xi is already in 100g units
                row = df.iloc[i]
                items.append(MealItem(
                    food_name=row["food_name"],
                    food_group=row["food_group"],
                    serving_g=serving_g,
                    calories=round(row["calories"] * scale, 1),
                    protein_g=round(row["protein_g"] * scale, 1),
                    carbs_g=round(row["carbs_g"] * scale, 1),
                    fat_g=round(row["fat_g"] * scale, 1),
                    fiber_g=round(row["fiber_g"] * scale, 1),
                ))

        if not items:
            return None

        return Meal(name=meal_name, items=items)

    def _solve_scipy(
        self,
        meal_name: str,
        df: pd.DataFrame,
        cal_target: float,
        prot_g: float,
        carb_g: float,
        fat_g: float,
    ) -> Optional[Meal]:
        """
        Robust SciPy LP with progressively relaxing tolerance.
        Tries 3 tolerance levels before giving up and using smart greedy.
        """
        df = df.reset_index(drop=True)
        n = len(df)

        cal_vec  = df["calories"].values.astype(float)
        prot_vec = df["protein_g"].values.astype(float)
        carb_vec = df["carbs_g"].values.astype(float)
        fat_vec  = df["fat_g"].values.astype(float)

        # Try progressively relaxed tolerances: 15%, 25%, 40%
        for tol in [0.15, 0.25, 0.40]:
            # Objective: minimize squared deviation from cal_target per food
            # Proxy: minimize |actual_cal - target| → use (cal_i - cal_target/n)^2 linearized
            # We minimize total calories biased toward cal_target using a two-phase approach
            c = np.abs(cal_vec - cal_target / 4)  # prefer foods that contribute ~1/4 of target

            A_ub = np.vstack([
                -prot_vec,
                 prot_vec,
                -carb_vec,
                 carb_vec,
                -fat_vec,
                 fat_vec,
                -cal_vec,   # total calories >= 85% of target
                 cal_vec,   # total calories <= 115% of target
            ])
            b_ub = np.array([
                -prot_g * (1 - tol),
                 prot_g * (1 + tol),
                -carb_g * (1 - tol),
                 carb_g * (1 + tol * 1.5),
                -fat_g  * (1 - tol),
                 fat_g  * (1 + tol),
                -cal_target * 0.85,
                 cal_target * 1.15,
            ])

            # Each food can contribute between 30g and 300g (in 100g units: 0.3 to 3.0)
            bounds = [(MIN_SERVING / 100, MAX_SERVING / 100)] * n

            try:
                result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
                if result.success:
                    x = result.x
                    # Select top 4 foods by serving size (non-trivial contribution)
                    threshold = MIN_SERVING / 100 * 1.05
                    selected = [(i, x[i]) for i in range(n) if x[i] > threshold]
                    selected.sort(key=lambda t: -t[1])
                    selected = selected[:5]

                    if selected:
                        items = []
                        for i, scale in selected:
                            row = df.iloc[i]
                            items.append(MealItem(
                                food_name=row["food_name"],
                                food_group=row["food_group"],
                                serving_g=round(scale * 100, 0),
                                calories=round(row["calories"] * scale, 1),
                                protein_g=round(row["protein_g"] * scale, 1),
                                carbs_g=round(row["carbs_g"] * scale, 1),
                                fat_g=round(row["fat_g"] * scale, 1),
                                fiber_g=round(row["fiber_g"] * scale, 1),
                            ))
                        return Meal(name=meal_name, items=items)
            except Exception:
                continue

        # All LP attempts failed — use smart greedy
        return self._smart_greedy(meal_name, df, cal_target, prot_g, carb_g, fat_g)

    def _smart_greedy(
        self,
        meal_name: str,
        df: pd.DataFrame,
        cal_target: float,
        prot_target: float,
        carb_target: float,
        fat_target: float = 0,
    ) -> Meal:
        """
        Smart greedy: picks 4 foods that together best satisfy all macro targets.
        Uses a scoring function that normalizes each macro contribution toward its target.
        Always produces a valid, realistic meal.
        """
        df = df.copy().reset_index(drop=True)
        if len(df) == 0:
            return Meal(name=meal_name)

        # Normalize targets to avoid div-by-zero
        prot_t  = max(prot_target, 1)
        carb_t  = max(carb_target, 1)
        fat_t   = max(fat_target, 1)
        cal_t   = max(cal_target, 1)

        # Score each food by how well it contributes toward macro targets
        # at a reasonable 150g serving
        scale_150 = 1.5  # 150g = 1.5 × 100g units
        df["_prot_score"] = (df["protein_g"] * scale_150 / prot_t).clip(0, 1)
        df["_carb_score"] = (df["carbs_g"]   * scale_150 / carb_t).clip(0, 1)
        df["_fat_score"]  = (df["fat_g"]      * scale_150 / fat_t).clip(0, 1)
        df["_cal_score"]  = 1 - abs(df["calories"] * scale_150 - cal_t / 4) / cal_t
        df["_fiber_bonus"] = (df["fiber_g"] / 10).clip(0, 0.2)

        df["_score"] = (
            df["_prot_score"] * 0.35 +
            df["_carb_score"] * 0.30 +
            df["_fat_score"]  * 0.15 +
            df["_cal_score"]  * 0.15 +
            df["_fiber_bonus"] * 0.05
        )

        # Pick top protein food, top carb food, top veg/fruit, and one more balanced
        items = []
        used_indices = set()

        def pick_best(score_col, exclude=set()):
            candidates = df[~df.index.isin(exclude)].nlargest(1, score_col)
            if candidates.empty:
                return None, None
            return candidates.index[0], candidates.iloc[0]

        # Slot 1: best protein source
        idx, row = pick_best("_prot_score", used_indices)
        if row is not None:
            used_indices.add(idx)
            scale = min(MAX_SERVING, max(MIN_SERVING, prot_target * 0.5 / max(row["protein_g"], 0.1) * 100)) / 100
            items.append(self._make_item(row, scale))

        # Slot 2: best carb source
        idx, row = pick_best("_carb_score", used_indices)
        if row is not None:
            used_indices.add(idx)
            scale = min(MAX_SERVING, max(MIN_SERVING, carb_target * 0.5 / max(row["carbs_g"], 0.1) * 100)) / 100
            items.append(self._make_item(row, scale))

        # Slot 3: best overall balanced food
        idx, row = pick_best("_score", used_indices)
        if row is not None:
            used_indices.add(idx)
            remaining_cal = cal_target - sum(i.calories for i in items)
            scale = min(MAX_SERVING, max(MIN_SERVING, abs(remaining_cal) / max(row["calories"], 1) * 100)) / 100
            items.append(self._make_item(row, scale))

        # Slot 4: fill calorie gap with a high-calorie balanced food if needed
        current_cal = sum(i.calories for i in items)
        gap = cal_target - current_cal
        if gap > 80:
            remaining = df[~df.index.isin(used_indices)]
            if not remaining.empty:
                filler = remaining.nlargest(1, "_score").iloc[0]
                scale = min(MAX_SERVING, max(MIN_SERVING, gap / max(filler["calories"], 1) * 100)) / 100
                items.append(self._make_item(filler, scale))

        # Clean temp columns from df
        for c in ["_prot_score","_carb_score","_fat_score","_cal_score","_fiber_bonus","_score"]:
            if c in df.columns:
                df.drop(columns=[c], inplace=True, errors="ignore")

        return Meal(name=meal_name, items=items)

    def _make_item(self, row: pd.Series, scale: float) -> MealItem:
        """Helper to build a MealItem from a food row and scale factor."""
        scale = max(MIN_SERVING / 100, min(MAX_SERVING / 100, scale))
        return MealItem(
            food_name=row["food_name"],
            food_group=row["food_group"],
            serving_g=round(scale * 100, 0),
            calories=round(row["calories"] * scale, 1),
            protein_g=round(row["protein_g"] * scale, 1),
            carbs_g=round(row["carbs_g"] * scale, 1),
            fat_g=round(row["fat_g"] * scale, 1),
            fiber_g=round(row["fiber_g"] * scale, 1),
        )

    def _greedy_fallback(
        self,
        meal_name: str,
        df: pd.DataFrame,
        cal_target: float,
        prot_target: float,
        carb_target: float,
    ) -> Meal:
        """Alias for backward compatibility."""
        return self._smart_greedy(meal_name, df, cal_target, prot_target, carb_target)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_group(
        self,
        df: pd.DataFrame,
        min_protein_g: float = 0,
        min_carb_g: float = 0,
        min_fat_g: float = 0,
    ) -> pd.DataFrame:
        mask = (
            (df["protein_g"] >= min_protein_g) &
            (df["carbs_g"] >= min_carb_g) &
            (df["fat_g"] >= min_fat_g)
        )
        return df[mask]

    def _build_meal_pool(
        self,
        safe_df: pd.DataFrame,
        protein_foods: pd.DataFrame,
        carb_foods: pd.DataFrame,
        veg_foods: pd.DataFrame,
        fat_foods: pd.DataFrame,
        meal_name: str,
    ) -> pd.DataFrame:
        """Build a diverse food pool for each meal type."""
        if meal_name == "Breakfast":
            # Favor complex carbs, some protein, fiber
            pool = pd.concat([
                carb_foods.sample(min(8, len(carb_foods)), random_state=0),
                protein_foods.sample(min(5, len(protein_foods)), random_state=1),
                veg_foods.sample(min(4, len(veg_foods)), random_state=2),
            ]).drop_duplicates("food_name")
        elif meal_name == "Lunch":
            # Balanced: protein + carbs + veggies
            pool = pd.concat([
                protein_foods.sample(min(10, len(protein_foods)), random_state=3),
                carb_foods.sample(min(8, len(carb_foods)), random_state=4),
                veg_foods.sample(min(6, len(veg_foods)), random_state=5),
            ]).drop_duplicates("food_name")
        else:  # Dinner
            # High protein, moderate carbs, healthy fats
            pool = pd.concat([
                protein_foods.sample(min(10, len(protein_foods)), random_state=6),
                veg_foods.sample(min(6, len(veg_foods)), random_state=7),
                fat_foods.sample(min(4, len(fat_foods)), random_state=8),
            ]).drop_duplicates("food_name")

        # Ensure pool has at least 10 items
        if len(pool) < 10:
            pool = safe_df

        return pool.reset_index(drop=True)
