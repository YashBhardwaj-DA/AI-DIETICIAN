"""
Chart Factory: All Plotly visualizations for the AI Dietician dashboard.
"""
from __future__ import annotations
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional

# Design tokens — dark medical/scientific theme
COLORS = {
    "protein": "#22d3ee",    # cyan
    "carbs":   "#a78bfa",    # violet
    "fat":     "#fb923c",    # orange
    "fiber":   "#4ade80",    # green
    "sugar":   "#f472b6",    # pink
    "bg":      "#0f172a",    # slate-900
    "surface": "#1e293b",    # slate-800
    "border":  "#334155",    # slate-700
    "text":    "#f1f5f9",    # slate-100
    "muted":   "#94a3b8",    # slate-400
}

MACRO_COLORS = [COLORS["protein"], COLORS["carbs"], COLORS["fat"]]

CHART_THEME = dict(
    plot_bgcolor=COLORS["surface"],
    paper_bgcolor=COLORS["bg"],
    font=dict(color=COLORS["text"], family="'DM Mono', monospace"),
    margin=dict(l=20, r=20, t=40, b=20),
)


def macro_pie_chart(
    protein_g: float,
    carbs_g: float,
    fat_g: float,
    title: str = "Macro Distribution",
) -> go.Figure:
    """Donut chart of macro breakdown by calories."""
    protein_cal = protein_g * 4
    carbs_cal   = carbs_g   * 4
    fat_cal     = fat_g     * 9
    total_cal   = protein_cal + carbs_cal + fat_cal

    fig = go.Figure(go.Pie(
        labels=["Protein", "Carbohydrates", "Fat"],
        values=[protein_cal, carbs_cal, fat_cal],
        hole=0.55,
        marker=dict(
            colors=MACRO_COLORS,
            line=dict(color=COLORS["bg"], width=3),
        ),
        textinfo="label+percent",
        textfont=dict(size=13, color=COLORS["text"]),
        hovertemplate="<b>%{label}</b><br>%{value:.0f} kcal (%{percent})<extra></extra>",
    ))

    fig.add_annotation(
        text=f"<b>{total_cal:.0f}</b><br>kcal",
        x=0.5, y=0.5,
        font=dict(size=18, color=COLORS["text"]),
        showarrow=False,
        align="center",
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15), x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=-0.05,
            font=dict(size=12),
        ),
        height=320,
        **CHART_THEME,
    )
    return fig


def macro_target_vs_actual_bar(
    target: dict[str, float],
    actual: dict[str, float],
) -> go.Figure:
    """Grouped bar chart comparing target vs actual macros."""
    macros = ["Protein (g)", "Carbs (g)", "Fat (g)"]
    target_vals = [target["protein_g"], target["carbs_g"], target["fat_g"]]
    actual_vals = [actual.get("protein_g", 0), actual.get("carbs_g", 0), actual.get("fat_g", 0)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Target",
        x=macros,
        y=target_vals,
        marker_color=COLORS["muted"],
        opacity=0.6,
        text=[f"{v:.0f}g" for v in target_vals],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Meal Plan",
        x=macros,
        y=actual_vals,
        marker_color=MACRO_COLORS,
        text=[f"{v:.0f}g" for v in actual_vals],
        textposition="outside",
    ))

    fig.update_layout(
        title=dict(text="Target vs Meal Plan Macros", font=dict(size=15), x=0.5, xanchor="center"),
        barmode="group",
        yaxis=dict(title="Grams", gridcolor=COLORS["border"]),
        xaxis=dict(gridcolor=COLORS["border"]),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.15),
        height=340,
        **CHART_THEME,
    )
    return fig


def calorie_gauge(
    actual_cal: float,
    target_cal: float,
) -> go.Figure:
    """Gauge chart for calorie adherence."""
    pct = min(actual_cal / target_cal * 100, 130) if target_cal > 0 else 0

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=actual_cal,
        delta=dict(reference=target_cal, valueformat=".0f", suffix=" kcal"),
        number=dict(suffix=" kcal", font=dict(size=28, color=COLORS["text"])),
        gauge=dict(
            axis=dict(range=[0, target_cal * 1.3], tickcolor=COLORS["text"], tickfont=dict(size=10)),
            bar=dict(color=COLORS["protein"], thickness=0.35),
            bgcolor=COLORS["surface"],
            borderwidth=0,
            steps=[
                dict(range=[0, target_cal * 0.85], color=COLORS["border"]),
                dict(range=[target_cal * 0.85, target_cal * 1.15], color="#166534"),  # green zone
                dict(range=[target_cal * 1.15, target_cal * 1.3], color="#7f1d1d"),  # red zone
            ],
            threshold=dict(
                line=dict(color=COLORS["fat"], width=3),
                thickness=0.8,
                value=target_cal,
            ),
        ),
    ))

    fig.update_layout(
        title=dict(text="Daily Calories", font=dict(size=15), x=0.5, xanchor="center"),
        height=260,
        **CHART_THEME,
    )
    return fig


def food_group_distribution(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of food count by group in safe DB."""
    counts = df["food_group"].value_counts().reset_index()
    counts.columns = ["food_group", "count"]
    counts = counts.sort_values("count")

    fig = go.Figure(go.Bar(
        x=counts["count"],
        y=counts["food_group"],
        orientation="h",
        marker=dict(
            color=counts["count"],
            colorscale="Teal",
            showscale=False,
        ),
        text=counts["count"],
        textposition="outside",
    ))

    fig.update_layout(
        title=dict(text="Safe Foods by Group", font=dict(size=15), x=0.5, xanchor="center"),
        xaxis=dict(title="# Foods", gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"]),
        height=max(300, len(counts) * 28),
        **CHART_THEME,
    )
    return fig


def meal_macro_stacked_bar(meals: list) -> go.Figure:
    """
    Stacked bar chart showing macro composition across Breakfast, Lunch, Dinner.
    meals: list of Meal objects.
    """
    meal_names = [m.name for m in meals]
    proteins = [m.total_protein for m in meals]
    carbs    = [m.total_carbs   for m in meals]
    fats     = [m.total_fat     for m in meals]

    fig = go.Figure()
    for label, vals, color in [
        ("Protein (g)", proteins, COLORS["protein"]),
        ("Carbs (g)",   carbs,    COLORS["carbs"]),
        ("Fat (g)",     fats,     COLORS["fat"]),
    ]:
        fig.add_trace(go.Bar(
            name=label,
            x=meal_names,
            y=vals,
            marker_color=color,
            text=[f"{v:.0f}g" for v in vals],
            textposition="inside",
        ))

    fig.update_layout(
        title=dict(text="Macro Breakdown by Meal", font=dict(size=15), x=0.5, xanchor="center"),
        barmode="stack",
        yaxis=dict(title="Grams", gridcolor=COLORS["border"]),
        xaxis=dict(gridcolor=COLORS["border"]),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.12),
        height=340,
        **CHART_THEME,
    )
    return fig


def knn_similarity_bar(substitutes: list[dict], target_food: str) -> go.Figure:
    """Bar chart for KNN substitute similarity scores."""
    if not substitutes:
        return go.Figure()

    names = [s["food_name"] for s in substitutes]
    scores = [s["similarity_pct"] for s in substitutes]
    proteins = [s["protein_g"] for s in substitutes]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(
            color=scores,
            colorscale="Teal",
            showscale=True,
            colorbar=dict(title="Similarity %", tickfont=dict(size=10)),
        ),
        text=[f"{s:.1f}% | {p:.1f}g prot" for s, p in zip(scores, proteins)],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Similarity: %{x:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=f"KNN Substitutes for: {target_food}",
            font=dict(size=14),
            x=0.5, xanchor="center",
        ),
        xaxis=dict(title="Macro Similarity %", range=[0, 110], gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"]),
        height=300,
        **CHART_THEME,
    )
    return fig


def nutrient_radar(foods: list[dict], selected_foods: list[str]) -> Optional[go.Figure]:
    """Radar chart comparing macro profiles of up to 4 selected foods."""
    categories = ["Protein", "Carbs", "Fat", "Fiber", "Sugar"]
    food_rows = [f for f in foods if f["food_name"] in selected_foods][:4]

    if not food_rows:
        return None

    fig = go.Figure()
    palette = [COLORS["protein"], COLORS["carbs"], COLORS["fat"], COLORS["fiber"]]

    for row, color in zip(food_rows, palette):
        vals = [
            row["protein_g"], row["carbs_g"], row["fat_g"],
            row["fiber_g"], row["sugar_g"],
        ]
        # Normalize to 0–100 scale for display
        max_val = max(vals) if max(vals) > 0 else 1
        vals_norm = [v / max_val * 100 for v in vals]
        vals_norm.append(vals_norm[0])  # close radar
        cats = categories + [categories[0]]

        fig.add_trace(go.Scatterpolar(
            r=vals_norm,
            theta=cats,
            fill="toself",
            name=row["food_name"][:25],
            line=dict(color=color, width=2),
            fillcolor=color,
            opacity=0.25,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor=COLORS["surface"],
            radialaxis=dict(visible=True, range=[0, 100], tickcolor=COLORS["muted"]),
            angularaxis=dict(tickcolor=COLORS["text"], tickfont=dict(size=12)),
        ),
        title=dict(text="Macro Profile Comparison", font=dict(size=15), x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(font=dict(size=11), x=1.05),
        height=360,
        **CHART_THEME,
    )
    return fig


def bmi_gauge(bmi: float) -> go.Figure:
    """BMI indicator gauge."""
    bmi_color = "#4ade80" if 18.5 <= bmi < 25 else "#fb923c" if bmi < 30 else "#f87171"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=bmi,
        number=dict(font=dict(size=32, color=bmi_color), suffix=""),
        gauge=dict(
            axis=dict(range=[10, 40], tick0=10, dtick=5, tickcolor=COLORS["text"]),
            bar=dict(color=bmi_color, thickness=0.35),
            bgcolor=COLORS["surface"],
            borderwidth=0,
            steps=[
                dict(range=[10, 18.5], color="#1e3a5f"),   # underweight
                dict(range=[18.5, 25], color="#14532d"),   # normal
                dict(range=[25, 30],   color="#7c2d12"),   # overweight
                dict(range=[30, 40],   color="#450a0a"),   # obese
            ],
        ),
    ))
    fig.update_layout(
        title=dict(text="BMI", font=dict(size=14), x=0.5, xanchor="center"),
        height=220,
        **CHART_THEME,
    )
    return fig
