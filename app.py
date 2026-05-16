"""
AI Dietician & Personalized Meal Optimizer
==========================================
A sophisticated recommendation and optimization engine built with:
- scikit-learn (KNN) for ingredient substitution
- PuLP / SciPy for linear programming meal optimization
- Streamlit + Plotly for interactive visualization
- pandas / numpy for data processing

DATA SWAP GUIDE:
  To switch from USDA → IFCT (Indian Food Composition Tables):
  1. Replace the CSV path in DATA_PATH below.
  2. Ensure your CSV has the same columns (or update MACRO_FEATURES in knn_substitution.py).
  3. Re-run the app — all engines auto-adapt.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import streamlit as st

from data.generate_dataset import generate_usda_dataset
from core.nutrition_engine import (
    UserProfile, apply_disease_and_allergy_filters,
    ACTIVITY_MULTIPLIERS, GOAL_ADJUSTMENTS, MACRO_PRESETS,
    CONDITION_ALLERGEN_MAP, DIET_PREFERENCE_MAP,
)
from core.knn_substitution import KNNSubstitutionEngine
from core.meal_optimizer import MealPlanOptimizer
from core.charts import (
    macro_pie_chart, macro_target_vs_actual_bar, calorie_gauge,
    food_group_distribution, meal_macro_stacked_bar,
    knn_similarity_bar, nutrient_radar, bmi_gauge,
)

# ─── Config ───────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Dietician",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "usda_nutrition.csv")

# ─── Styling ──────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

  :root {
    --bg: #0a0f1e;
    --surface: #111827;
    --card: #1a2235;
    --border: #1e3a5f;
    --cyan: #22d3ee;
    --violet: #a78bfa;
    --orange: #fb923c;
    --green: #4ade80;
    --pink: #f472b6;
    --text: #f0f6ff;
    --muted: #7c9cbf;
  }

  html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background: var(--bg) !important;
    color: var(--text);
  }

  .stApp { background: var(--bg); }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
  }
  [data-testid="stSidebar"] * { color: var(--text) !important; }

  /* Cards */
  .metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  .metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(34,211,238,0.12);
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    font-family: 'DM Mono', monospace;
    line-height: 1.1;
  }
  .metric-label {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
  }

  /* Section headers */
  .section-header {
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    padding: 10px 0 6px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
    color: var(--cyan);
  }

  /* Meal cards */
  .meal-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
  }
  .meal-header {
    font-size: 1rem;
    font-weight: 600;
    color: var(--cyan);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .food-item {
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid rgba(30,58,95,0.5);
    font-size: 0.88rem;
  }
  .food-item:last-child { border-bottom: none; }
  .food-name { color: var(--text); }
  .food-macros { color: var(--muted); font-family: 'DM Mono', monospace; font-size: 0.8rem; }

  /* Filter badges */
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 3px 3px;
  }
  .badge-red { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
  .badge-cyan { background: rgba(34,211,238,0.12); color: var(--cyan); border: 1px solid rgba(34,211,238,0.3); }
  .badge-violet { background: rgba(167,139,250,0.12); color: var(--violet); border: 1px solid rgba(167,139,250,0.3); }
  .badge-green { background: rgba(74,222,128,0.12); color: var(--green); border: 1px solid rgba(74,222,128,0.3); }

  /* Warning box */
  .info-box {
    background: rgba(34,211,238,0.07);
    border: 1px solid rgba(34,211,238,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.88rem;
    margin: 8px 0;
  }
  .warning-box {
    background: rgba(251,146,60,0.08);
    border: 1px solid rgba(251,146,60,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.88rem;
    margin: 8px 0;
  }

  /* Streamlit overrides */
  .stButton > button {
    background: linear-gradient(135deg, #0891b2, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.88 !important; }

  .stSelectbox > div > div, .stMultiselect > div > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
  }
  .stSlider > div { color: var(--muted); }

  h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 6px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
  }
  .stTabs [aria-selected="true"] {
    background: var(--card) !important;
    color: var(--cyan) !important;
  }

  div[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    """Load nutrition database. Swap DATA_PATH for IFCT or custom CSV."""
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    # Generate synthetic dataset if CSV not found
    df = generate_usda_dataset()
    df.to_csv(DATA_PATH, index=False)
    return df


# ─── Sidebar — User Profile ───────────────────────────────────────────────────

def render_sidebar() -> UserProfile | None:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 12px 0 20px 0;'>
          <div style='font-size:2.2rem;'>🥗</div>
          <div style='font-size:1.15rem; font-weight:700; color:#22d3ee; letter-spacing:0.05em;'>AI DIETICIAN</div>
          <div style='font-size:0.72rem; color:#7c9cbf; letter-spacing:0.12em; text-transform:uppercase;'>Personalized Meal Optimizer</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">👤 Personal Profile</div>', unsafe_allow_html=True)

        name = st.text_input("Your Name", value="Alex", placeholder="Enter your name")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=15, max_value=90, value=30, step=1)
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])

        col3, col4 = st.columns(2)
        with col3:
            weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
        with col4:
            height = st.number_input("Height (cm)", min_value=130.0, max_value=220.0, value=175.0, step=0.5)

        st.markdown('<div class="section-header" style="margin-top:16px;">🎯 Goals & Activity</div>', unsafe_allow_html=True)

        activity = st.selectbox("Activity Level", list(ACTIVITY_MULTIPLIERS.keys()), index=2)
        goal     = st.selectbox("Fitness Goal", list(GOAL_ADJUSTMENTS.keys()), index=2)
        diet_pref = st.selectbox("Diet Preference", list(DIET_PREFERENCE_MAP.keys()))

        st.markdown('<div class="section-header" style="margin-top:16px;">🏥 Medical & Allergies</div>', unsafe_allow_html=True)

        conditions = st.multiselect(
            "Medical Conditions",
            options=[
                "Diabetes (Type 2)",
                "Hypertension (High BP)",
                "Heart Disease (Low Fat)",
                "Kidney Disease",
            ],
            default=[],
            help="Foods will be strictly filtered based on your conditions.",
        )

        allergies = st.multiselect(
            "Food Allergies / Intolerances",
            options=[
                "Lactose Intolerance",
                "Celiac Disease / Gluten Intolerance",
                "Nut Allergy",
                "Shellfish Allergy",
                "Egg Allergy",
                "Soy Allergy",
            ],
            default=[],
        )

        st.markdown('<div class="section-header" style="margin-top:16px;">⚙️ Optimizer Settings</div>', unsafe_allow_html=True)

        n_knn = st.slider("KNN Neighbors (k)", min_value=3, max_value=10, value=5)
        tolerance = st.slider("LP Macro Tolerance (%)", min_value=5, max_value=25, value=10, step=5)

        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("🚀  GENERATE MY MEAL PLAN", use_container_width=True)

        if run:
            profile = UserProfile(
                name=name, age=age, gender=gender,
                weight_kg=weight, height_cm=height,
                activity_level=activity, goal=goal,
                medical_conditions=conditions,
                allergies=allergies,
                diet_preference=diet_pref,
            )
            st.session_state["profile"] = profile
            st.session_state["n_knn"] = n_knn
            st.session_state["tolerance"] = tolerance / 100

        return st.session_state.get("profile")


# ─── Helper Renderers ─────────────────────────────────────────────────────────

def metric_card(value: str, label: str, color: str = "#22d3ee") -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-value" style="color:{color};">{value}</div>
      <div class="metric-label">{label}</div>
    </div>
    """

def render_meal_card(meal, icon: str = "🍽️"):
    st.markdown(f"""
    <div class="meal-card">
      <div class="meal-header">{icon} {meal.name}
        <span style="margin-left:auto; font-size:0.8rem; color:#7c9cbf; font-family:'DM Mono', monospace;">
          {meal.total_calories:.0f} kcal | P:{meal.total_protein:.0f}g  C:{meal.total_carbs:.0f}g  F:{meal.total_fat:.0f}g
        </span>
      </div>
    """, unsafe_allow_html=True)

    for item in meal.items:
        st.markdown(f"""
        <div class="food-item">
          <span class="food-name">
            {item.food_name}
            <span style="color:#1e3a5f; margin: 0 6px;">|</span>
            <span style="color:#7c9cbf; font-size:0.78rem;">{item.serving_g:.0f}g serving</span>
          </span>
          <span class="food-macros">
            {item.calories:.0f} kcal &nbsp; P:{item.protein_g:.1f} &nbsp; C:{item.carbs_g:.1f} &nbsp; F:{item.fat_g:.1f}
          </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    df_full = load_data()
    profile = render_sidebar()

    # Hero header
    st.markdown("""
    <div style='padding: 10px 0 24px 0;'>
      <h1 style='font-size:1.9rem; font-weight:700; margin:0; letter-spacing:-0.01em;'>
        AI Dietician &amp; Meal Optimizer
        <span style='font-size:0.9rem; color:#7c9cbf; font-weight:400; margin-left:12px;'>
          KNN + Linear Programming Engine
        </span>
      </h1>
      <p style='color:#7c9cbf; margin:4px 0 0 0; font-size:0.88rem;'>
        Personalized nutrition recommendations powered by machine learning and mathematical optimization
      </p>
    </div>
    """, unsafe_allow_html=True)

    if profile is None:
        # Landing state
        st.markdown("""
        <div class="info-box">
          👈 <b>Configure your profile</b> in the sidebar and click <b>Generate My Meal Plan</b> to begin.
          The engine will filter foods for your medical conditions, use KNN for ingredient substitutions,
          and run linear programming to hit your exact macro targets.
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
            <div class="metric-card">
              <div style='font-size:1.8rem;'>🧬</div>
              <div class="metric-value" style='font-size:1rem; color:#22d3ee;'>Dynamic Filtering</div>
              <div class="metric-label" style='margin-top:8px;'>Strict allergen & disease-based<br>food database filtering</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="metric-card">
              <div style='font-size:1.8rem;'>🤖</div>
              <div class="metric-value" style='font-size:1rem; color:#a78bfa;'>KNN Substitution</div>
              <div class="metric-label" style='margin-top:8px;'>K-Nearest Neighbors finds<br>nutritionally similar alternatives</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown("""
            <div class="metric-card">
              <div style='font-size:1.8rem;'>📐</div>
              <div class="metric-value" style='font-size:1rem; color:#fb923c;'>LP Optimization</div>
              <div class="metric-label" style='margin-top:8px;'>Linear programming generates<br>macro-perfect meal plans</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Show raw database preview
        st.markdown('<div class="section-header">📊 Food Database Preview</div>', unsafe_allow_html=True)
        c_a, c_b = st.columns([2, 1])
        with c_a:
            st.dataframe(
                df_full[["food_name", "food_group", "calories", "protein_g", "carbs_g", "fat_g", "fiber_g"]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        with c_b:
            fig = food_group_distribution(df_full)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        return

    # ── RESULTS: Profile is set ───────────────────────────────────────────────

    n_knn    = st.session_state.get("n_knn", 5)
    tolerance = st.session_state.get("tolerance", 0.10)

    # Step 1: Filter
    with st.spinner("🔬 Applying medical & allergy filters..."):
        safe_df, filter_report = apply_disease_and_allergy_filters(df_full, profile)

    # Step 2: KNN
    with st.spinner("🤖 Training KNN substitution engine..."):
        knn_engine = KNNSubstitutionEngine(n_neighbors=n_knn)
        try:
            knn_engine.fit(safe_df)
            substitutions = knn_engine.get_substitutions_for_removed(
                df_full, filter_report.removed_foods, top_k=4
            )
            high_protein_alts = knn_engine.get_high_protein_alternatives(
                profile.macro_targets["protein_g"] * 0.35, top_k=6
            )
        except ValueError as e:
            st.error(f"KNN Error: {e}")
            substitutions = []
            high_protein_alts = []

    # Step 3: LP Optimization
    macros = profile.macro_targets
    with st.spinner("📐 Running linear programming optimizer..."):
        optimizer = MealPlanOptimizer(
            target_calories=profile.target_calories,
            target_protein_g=macros["protein_g"],
            target_carbs_g=macros["carbs_g"],
            target_fat_g=macros["fat_g"],
            tolerance_pct=tolerance,
        )
        try:
            day_plan = optimizer.optimize(safe_df)
        except Exception as e:
            st.error(f"Optimizer error: {e}")
            return

    # ── TABS ─────────────────────────────────────────────────────────────────

    tabs = st.tabs([
        "📊 Dashboard",
        "🍽️ Meal Plan",
        "🤖 KNN Substitutes",
        "🧬 Food Explorer",
        "⚗️ LP Analysis",
    ])

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 1: DASHBOARD
    # ═══════════════════════════════════════════════════════════════════════
    with tabs[0]:
        st.markdown(f"""
        <div style='font-size:1rem; color:#7c9cbf; margin-bottom:16px;'>
          Nutrition profile for <span style='color:#22d3ee; font-weight:600;'>{profile.name}</span>
          — {profile.age}y {profile.gender}, {profile.weight_kg}kg, {profile.height_cm}cm
        </div>
        """, unsafe_allow_html=True)

        # Row 1: Key metrics
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        colors = ["#22d3ee", "#a78bfa", "#fb923c", "#4ade80", "#f472b6", "#fbbf24"]
        metrics = [
            (f"{profile.bmr:.0f}", "BMR (kcal)"),
            (f"{profile.tdee:.0f}", "TDEE (kcal)"),
            (f"{profile.target_calories:.0f}", "Target (kcal)"),
            (f"{macros['protein_g']:.0f}g", "Protein"),
            (f"{macros['carbs_g']:.0f}g", "Carbohydrates"),
            (f"{macros['fat_g']:.0f}g", "Fat"),
        ]
        for col, (val, lab), color in zip([c1,c2,c3,c4,c5,c6], metrics, colors):
            with col:
                st.markdown(metric_card(val, lab, color), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 2: Charts
        ca, cb, cc = st.columns([1, 1, 1])
        with ca:
            fig = macro_pie_chart(macros["protein_g"], macros["carbs_g"], macros["fat_g"], "Target Macros")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with cb:
            # Actual from meal plan
            actual = dict(
                protein_g=day_plan.total_protein,
                carbs_g=day_plan.total_carbs,
                fat_g=day_plan.total_fat,
            )
            fig2 = macro_pie_chart(actual["protein_g"], actual["carbs_g"], actual["fat_g"], "Meal Plan Macros")
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        with cc:
            fig3 = bmi_gauge(profile.bmi)
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})
            st.markdown(f"""
            <div style='text-align:center; margin-top:-10px;'>
              <span style='font-size:0.9rem; color:#7c9cbf;'>BMI {profile.bmi} —
                <b style='color:#4ade80;'>{profile.bmi_category}</b>
              </span>
            </div>
            """, unsafe_allow_html=True)

        # Calorie gauge + filter summary
        cd, ce = st.columns([1.3, 1])
        with cd:
            fig4 = calorie_gauge(day_plan.total_calories, profile.target_calories)
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

        with ce:
            st.markdown('<div class="section-header">🔬 Filter Summary</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
              <b>{filter_report.original_count}</b> total foods →
              <b style='color:#22d3ee;'>{filter_report.filtered_count}</b> safe foods
              &nbsp;(<b style='color:#f87171;'>{filter_report.removal_pct}%</b> removed)
            </div>
            """, unsafe_allow_html=True)

            if filter_report.removed_foods:
                for reason, foods in filter_report.removed_foods.items():
                    with st.expander(f"🚫 {reason} ({len(foods)} foods removed)", expanded=False):
                        for f in foods:
                            st.markdown(f'<span class="badge badge-red">✗ {f}</span>', unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="info-box">✅ No foods were filtered — your profile has no restrictions.</div>
                """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 2: MEAL PLAN
    # ═══════════════════════════════════════════════════════════════════════
    with tabs[1]:
        meal_icons = {"Breakfast": "🌅", "Lunch": "☀️", "Dinner": "🌙"}

        if day_plan.notes:
            for note in day_plan.notes:
                st.markdown(f'<div class="warning-box">{note}</div>', unsafe_allow_html=True)

        # Macro comparison chart
        ca, cb = st.columns([1.4, 1])
        with ca:
            fig = macro_target_vs_actual_bar(macros, {
                "protein_g": day_plan.total_protein,
                "carbs_g": day_plan.total_carbs,
                "fat_g": day_plan.total_fat,
            })
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with cb:
            if day_plan.meals:
                fig2 = meal_macro_stacked_bar(day_plan.meals)
                st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        # Meal cards
        st.markdown('<div class="section-header">📋 Daily Meal Plan</div>', unsafe_allow_html=True)
        cols = st.columns(len(day_plan.meals))
        for col, meal in zip(cols, day_plan.meals):
            with col:
                render_meal_card(meal, meal_icons.get(meal.name, "🍽️"))

        # Daily totals
        st.markdown('<div class="section-header">📊 Daily Totals</div>', unsafe_allow_html=True)
        t1, t2, t3, t4, t5 = st.columns(5)
        delta_cal = day_plan.total_calories - profile.target_calories
        adh_color = "#4ade80" if abs(delta_cal) < 100 else "#fb923c"
        totals = [
            (f"{day_plan.total_calories:.0f}", "Total Calories", "#22d3ee"),
            (f"{day_plan.total_protein:.1f}g", "Total Protein", "#a78bfa"),
            (f"{day_plan.total_carbs:.1f}g", "Total Carbs", "#fb923c"),
            (f"{day_plan.total_fat:.1f}g", "Total Fat", "#4ade80"),
            (f"{delta_cal:+.0f}", "Cal Delta", adh_color),
        ]
        for col, (v, l, c) in zip([t1,t2,t3,t4,t5], totals):
            with col:
                st.markdown(metric_card(v, l, c), unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 3: KNN SUBSTITUTES
    # ═══════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.markdown("""
        <div class="info-box">
          🤖 <b>KNN Ingredient Substitution</b> uses K-Nearest Neighbors on normalized macro features
          (calories, protein, carbs, fat, fiber, sugar) to mathematically find the closest
          nutritionally similar alternatives for every food you can't eat.
        </div>
        """, unsafe_allow_html=True)

        if not substitutions:
            st.markdown("""
            <div class="info-box" style='border-color:rgba(74,222,128,0.3); background:rgba(74,222,128,0.07);'>
              ✅ No substitutions needed — all foods in the database are safe for you!
            </div>
            """, unsafe_allow_html=True)
        else:
            # Substitution selector
            removed_names = [s.target_food for s in substitutions]
            selected_food = st.selectbox(
                "Select a removed food to see KNN substitutes:",
                options=removed_names,
            )

            sel_result = next((s for s in substitutions if s.target_food == selected_food), None)
            if sel_result:
                st.markdown(f"""
                <div class="warning-box">
                  🚫 <b>{sel_result.target_food}</b> removed due to: <i>{sel_result.reason}</i>
                </div>
                """, unsafe_allow_html=True)

                fig = knn_similarity_bar(sel_result.substitutes, sel_result.target_food)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

                # Table
                sub_df = pd.DataFrame(sel_result.substitutes)
                if not sub_df.empty:
                    st.dataframe(
                        sub_df.rename(columns={
                            "food_name": "Food", "food_group": "Group",
                            "similarity_pct": "Similarity %",
                            "calories": "Cal", "protein_g": "Protein (g)",
                            "carbs_g": "Carbs (g)", "fat_g": "Fat (g)", "fiber_g": "Fiber (g)"
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )

        # High-protein alternatives (always shown)
        st.markdown('<div class="section-header" style="margin-top:20px;">💪 High-Protein Alternatives (KNN Query)</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="info-box">
          Foods closest to your protein target of <b style='color:#22d3ee;'>{macros['protein_g'] * 0.35:.0f}g/meal</b>
          in your safe food pool, ranked by KNN macro similarity.
        </div>
        """, unsafe_allow_html=True)

        if high_protein_alts:
            fig_hp = knn_similarity_bar(high_protein_alts, f"Protein Target ({macros['protein_g']*0.35:.0f}g/meal)")
            st.plotly_chart(fig_hp, use_container_width=True, config={"displayModeBar": False})

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 4: FOOD EXPLORER
    # ═══════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown('<div class="section-header">🔍 Safe Food Database Explorer</div>', unsafe_allow_html=True)

        # Search + filter
        col_s, col_g = st.columns([2, 1])
        with col_s:
            search = st.text_input("Search foods", placeholder="e.g. salmon, lentil, paneer...")
        with col_g:
            groups = ["All"] + sorted(safe_df["food_group"].unique().tolist())
            sel_group = st.selectbox("Filter by group", groups)

        display_df = safe_df.copy()
        if search:
            display_df = display_df[display_df["food_name"].str.contains(search, case=False)]
        if sel_group != "All":
            display_df = display_df[display_df["food_group"] == sel_group]

        st.markdown(f"<p style='color:#7c9cbf; font-size:0.85rem;'>Showing {len(display_df)} of {len(safe_df)} safe foods</p>", unsafe_allow_html=True)

        st.dataframe(
            display_df[[
                "food_name", "food_group", "calories", "protein_g",
                "carbs_g", "fat_g", "fiber_g", "sugar_g", "sodium_mg", "glycemic_index"
            ]].rename(columns={
                "food_name": "Food", "food_group": "Group",
                "calories": "Kcal", "protein_g": "Protein(g)",
                "carbs_g": "Carbs(g)", "fat_g": "Fat(g)",
                "fiber_g": "Fiber(g)", "sugar_g": "Sugar(g)",
                "sodium_mg": "Sodium(mg)", "glycemic_index": "GI"
            }),
            use_container_width=True,
            hide_index=True,
            height=320,
        )

        # Radar chart
        st.markdown('<div class="section-header" style="margin-top:12px;">📡 Nutrient Profile Radar</div>', unsafe_allow_html=True)
        food_options = display_df["food_name"].tolist()
        if len(food_options) >= 2:
            selected_for_radar = st.multiselect(
                "Select 2–4 foods to compare",
                options=food_options,
                default=food_options[:min(3, len(food_options))],
                max_selections=4,
            )
            if selected_for_radar:
                radar_data = safe_df[safe_df["food_name"].isin(selected_for_radar)].to_dict("records")
                fig_radar = nutrient_radar(radar_data, selected_for_radar)
                if fig_radar:
                    st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})

        # Distribution chart
        col_d, _ = st.columns([1, 1])
        with col_d:
            fig_dist = food_group_distribution(safe_df)
            st.plotly_chart(fig_dist, use_container_width=True, config={"displayModeBar": False})

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 5: LP ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    with tabs[4]:
        st.markdown('<div class="section-header">⚗️ Linear Programming Optimization Report</div>', unsafe_allow_html=True)

        solver_name = "PuLP (COIN-BC)" if True else "SciPy (HiGHS)"
        try:
            import pulp
            solver_name = "PuLP (COIN-BC open-source LP solver)"
        except ImportError:
            solver_name = "SciPy HiGHS (fallback)"

        st.markdown(f"""
        <div class="info-box">
          <b>Solver:</b> {solver_name}<br>
          <b>Decision variables:</b> Continuous serving sizes (30g – 350g) per food item<br>
          <b>Objective:</b> Minimize deviation from calorie target<br>
          <b>Constraints:</b> Protein, Carbs, Fat within ±{int(tolerance*100)}% of target per meal<br>
          <b>Meal splits:</b> Breakfast 30% · Lunch 40% · Dinner 30%
        </div>
        """, unsafe_allow_html=True)

        # LP formulation display
        with st.expander("📐 LP Formulation (Mathematical)", expanded=False):
            st.markdown(r"""
            **Minimize:** $\delta = |calories_{actual} - calories_{target}|$

            **Subject to:**
            - $\sum_i x_i \cdot p_i \in [(1-\epsilon) \cdot P_{target},\ (1+\epsilon) \cdot P_{target}]$ — Protein
            - $\sum_i x_i \cdot c_i \in [(1-\epsilon) \cdot C_{target},\ (1+\epsilon) \cdot C_{target}]$ — Carbohydrates
            - $\sum_i x_i \cdot f_i \in [(1-\epsilon) \cdot F_{target},\ (1+\epsilon) \cdot F_{target}]$ — Fat
            - $y_i \in \{0,1\}$, $\frac{30}{100} \cdot y_i \leq x_i \leq \frac{350}{100} \cdot y_i$ — serving bounds
            - $2 \leq \sum_i y_i \leq 5$ — foods per meal
            - $x_i \geq 0$ — non-negativity

            Where $x_i$ = 100g-unit servings, $p_i, c_i, f_i$ = per-100g macro values, $\epsilon$ = tolerance
            """)

        # Per-meal optimization results
        st.markdown('<div class="section-header">📊 Per-Meal Optimization Results</div>', unsafe_allow_html=True)
        for meal in day_plan.meals:
            meal_target_cal = profile.target_calories * {"Breakfast": 0.30, "Lunch": 0.40, "Dinner": 0.30}[meal.name]
            meal_target_prot = macros["protein_g"] * {"Breakfast": 0.30, "Lunch": 0.40, "Dinner": 0.30}[meal.name]

            cal_delta = meal.total_calories - meal_target_cal
            adherence = 100 - abs(cal_delta) / meal_target_cal * 100

            st.markdown(f"""
            <div class="meal-card">
              <div class="meal-header">
                {meal.name}
                <span style='margin-left:auto; font-size:0.8rem;'>
                  Adherence: <b style='color:{"#4ade80" if adherence > 90 else "#fb923c"};'>{adherence:.1f}%</b>
                </span>
              </div>
              <div style='display:flex; gap:16px; font-size:0.85rem; color:#7c9cbf;'>
                <span>Target: <b style='color:#f1f5f9;'>{meal_target_cal:.0f} kcal</b></span>
                <span>Actual: <b style='color:#22d3ee;'>{meal.total_calories:.0f} kcal</b></span>
                <span>Delta: <b style='color:{"#4ade80" if abs(cal_delta)<50 else "#fb923c"};'>{cal_delta:+.0f} kcal</b></span>
                <span>Foods: <b style='color:#f1f5f9;'>{len(meal.items)}</b></span>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Solver info
        st.markdown(f"""
        <div class="info-box" style="margin-top:16px;">
          <b>Overall Plan Adherence:</b>
          {100 - abs(day_plan.total_calories - profile.target_calories) / profile.target_calories * 100:.1f}% calorie match
          &nbsp;|&nbsp;
          Protein gap: {day_plan.total_protein - macros['protein_g']:+.1f}g
          &nbsp;|&nbsp;
          Carbs gap: {day_plan.total_carbs - macros['carbs_g']:+.1f}g
          &nbsp;|&nbsp;
          Fat gap: {day_plan.total_fat - macros['fat_g']:+.1f}g
        </div>
        """, unsafe_allow_html=True)

        if day_plan.notes:
            for note in day_plan.notes:
                st.markdown(f'<div class="warning-box">{note}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
