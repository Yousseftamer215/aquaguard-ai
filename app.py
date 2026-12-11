from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
ASSET_DIR = ROOT / "assets"
DATA_PATH = ROOT / "data" / "raw" / "water_potability.csv"

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]
DISPLAY = {
    "ph": "pH", "Hardness": "Hardness", "Solids": "Total dissolved solids",
    "Chloramines": "Chloramines", "Sulfate": "Sulfate",
    "Conductivity": "Conductivity", "Organic_carbon": "Organic carbon",
    "Trihalomethanes": "Trihalomethanes", "Turbidity": "Turbidity"
}
DEFAULTS = {
    "ph": 7.0, "Hardness": 196.0, "Solids": 22000.0,
    "Chloramines": 7.0, "Sulfate": 333.0, "Conductivity": 425.0,
    "Organic_carbon": 14.0, "Trihalomethanes": 66.0, "Turbidity": 4.0
}
BOUNDS = {
    "ph": (0.0, 14.0), "Hardness": (0.0, 1000.0),
    "Solids": (0.0, 100000.0), "Chloramines": (0.0, 30.0),
    "Sulfate": (0.0, 1500.0), "Conductivity": (0.0, 2000.0),
    "Organic_carbon": (0.0, 100.0), "Trihalomethanes": (0.0, 300.0),
    "Turbidity": (0.0, 20.0)
}

st.set_page_config(
    page_title="AquaGuard AI | Water Quality Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Explicitly set foreground colours: the previous theme inherited white text on
# pale backgrounds, making sidebar labels and KPI values almost invisible.
st.markdown("""
<style>
:root {
  --aqua-navy: #12324a;
  --aqua-blue: #087eaa;
  --aqua-cyan: #16a6bd;
  --aqua-pale: #eef7fb;
  --aqua-border: #d8e7ef;
  --aqua-muted: #587184;
}
.stApp {
  background: #f7fafc;
  color: var(--aqua-navy);
}
[data-testid="stHeader"] {
  background: rgba(247,250,252,.96);
  border-bottom: 1px solid #e4edf2;
}
[data-testid="stToolbar"] { right: 1rem; }
.block-container {
  max-width: 1440px;
  padding-top: 2.0rem;
  padding-bottom: 3rem;
}
h1, h2, h3, h4, p, label, span, div {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
h1, h2, h3 { color: var(--aqua-navy) !important; letter-spacing: -0.025em; }
p, li, label, [data-testid="stMarkdownContainer"] { color: #29485d; }
small, .muted { color: var(--aqua-muted) !important; }

/* Sidebar: dark navy with high-contrast labels and controls. */
[data-testid="stSidebar"] {
  background: #102f46;
  border-right: 1px solid #1d4963;
}
[data-testid="stSidebar"] * { color: #f4fbff !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #c8dce8 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
  background: transparent;
  border-radius: 10px;
  padding: 8px 10px;
  margin: 2px 0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: #1a4964;
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
  color: #f4fbff !important;
  font-weight: 550;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: #c8dce8 !important;
}

/* Inputs and buttons. */
.stTextInput input, .stNumberInput input, .stSelectbox div,
[data-baseweb="select"] > div {
  color: #17384e !important;
}
.stNumberInput input {
  background: #ffffff !important;
  border-color: #cbdde7 !important;
}
.stButton button, .stFormSubmitButton button {
  border-radius: 10px;
  font-weight: 650;
  min-height: 2.7rem;
}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
  background: #087eaa;
  border: 1px solid #087eaa;
}
.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover {
  background: #06678b;
  border-color: #06678b;
}

/* Reusable dashboard components. */
.aqua-hero {
  background: linear-gradient(120deg, #10334c 0%, #075d7d 58%, #0b8ca5 100%);
  color: #ffffff;
  padding: 30px 34px;
  border-radius: 20px;
  margin: 0 0 22px 0;
  box-shadow: 0 12px 30px rgba(14,66,91,.13);
}
.aqua-hero h1 { color: #ffffff !important; font-size: 2.2rem; margin: 0 0 8px 0; }
.aqua-hero p { color: #e3f5fb !important; margin: 0; font-size: 1.02rem; }
.aqua-eyebrow {
  color: #9ce6f1 !important;
  text-transform: uppercase;
  letter-spacing: .12em;
  font-size: .76rem;
  font-weight: 750;
  margin-bottom: 10px;
}
.aqua-note {
  background: #eaf5fa;
  border: 1px solid #d4eaf3;
  border-left: 4px solid #0b91b5;
  padding: 15px 18px;
  border-radius: 12px;
  color: #23465c !important;
  margin: 12px 0 20px 0;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin: 16px 0 26px 0;
}
.kpi-card {
  background: #ffffff;
  border: 1px solid #dce8ef;
  border-radius: 15px;
  padding: 18px 19px;
  min-height: 112px;
  box-shadow: 0 3px 12px rgba(20,55,75,.035);
  overflow: hidden;
}
.kpi-label {
  color: #587184 !important;
  font-size: .83rem;
  font-weight: 650;
  margin-bottom: 9px;
}
.kpi-value {
  color: #12324a !important;
  font-size: clamp(1.35rem, 2vw, 2rem);
  line-height: 1.15;
  font-weight: 760;
  overflow-wrap: anywhere;
}
.kpi-foot {
  color: #78909f !important;
  font-size: .76rem;
  margin-top: 7px;
}
.section-card {
  background: #ffffff;
  border: 1px solid #dce8ef;
  border-radius: 16px;
  padding: 20px 22px;
  margin: 10px 0 18px 0;
}
.step-row {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  margin: 12px 0;
  color: #29485d;
}
.step-number {
  display: inline-flex;
  min-width: 28px;
  height: 28px;
  justify-content: center;
  align-items: center;
  border-radius: 50%;
  background: #e3f3f8;
  color: #087eaa;
  font-weight: 750;
}
div[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid #dce8ef;
  border-radius: 14px;
  padding: 15px 17px;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label p,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div {
  color: #12324a !important;
}
div[data-testid="stMetricDelta"] { color: #587184 !important; }
div[data-testid="stDataFrame"] { border: 1px solid #dce8ef; border-radius: 12px; }
hr { border-color: #e1ebf0; }
@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .aqua-hero { padding: 24px; }
}
@media (max-width: 520px) {
  .kpi-grid { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model_path = MODEL_DIR / "best_pipeline.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        return None
    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def make_prediction_frame(values):
    return pd.DataFrame([{feature: float(values[feature]) for feature in FEATURES}])


def make_local_shap(pipeline, row):
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset CSV is missing; run the notebook first.")
    estimator = pipeline.named_steps["model"]
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    train_raw = pd.read_csv(DATA_PATH)[FEATURES]
    background_raw = train_raw.sample(min(80, len(train_raw)), random_state=42)
    background = scaler.transform(imputer.transform(background_raw))
    row_scaled = scaler.transform(imputer.transform(row))
    model_name = estimator.__class__.__name__

    if model_name in ("RandomForestClassifier", "GradientBoostingClassifier"):
        explainer = shap.TreeExplainer(
            estimator, data=background, model_output="probability"
        )
        explanation = explainer(row_scaled)
    elif model_name == "LogisticRegression":
        explainer = shap.LinearExplainer(estimator, background)
        explanation = explainer(row_scaled)
    else:
        raise ValueError(f"No SHAP explainer configured for {model_name}.")

    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    values = values.reshape(-1)
    return pd.DataFrame({
        "Feature": [DISPLAY[f] for f in FEATURES],
        "SHAP contribution": values
    }).sort_values("SHAP contribution", key=lambda s: s.abs(), ascending=False)


def show_hero(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="aqua-hero"><div class="aqua-eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )


def show_kpis(items):
    cards = []
    for label, value, foot in items:
        cards.append(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot">{foot}</div></div>'
        )
    st.markdown('<div class="kpi-grid">' + "".join(cards) + '</div>',
                unsafe_allow_html=True)


def show_missing_model_message():
    st.warning(
        "The trained model artifacts are not available yet. Open "
        "`notebooks/AquaGuard_AI.ipynb` and run all cells from top to bottom. "
        "The training section creates `models/best_pipeline.joblib` and "
        "`models/model_metadata.json`."
    )



# ---------------- Gemini tool-calling agent ----------------
"""Gemini-powered tool-calling agent for AquaGuard AI.

The LLM does not calculate scientific predictions itself. It calls deterministic
Python tools that use the trained Scikit-learn pipeline, saved metadata, dataset,
and SHAP to obtain grounded results.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap


FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]
DISPLAY = {
    "ph": "pH",
    "Hardness": "Hardness",
    "Solids": "Total dissolved solids",
    "Chloramines": "Chloramines",
    "Sulfate": "Sulfate",
    "Conductivity": "Conductivity",
    "Organic_carbon": "Organic carbon",
    "Trihalomethanes": "Trihalomethanes",
    "Turbidity": "Turbidity",
}
BOUNDS = {
    "ph": (0.0, 14.0),
    "Hardness": (0.0, 1000.0),
    "Solids": (0.0, 100000.0),
    "Chloramines": (0.0, 30.0),
    "Sulfate": (0.0, 1500.0),
    "Conductivity": (0.0, 2000.0),
    "Organic_carbon": (0.0, 100.0),
    "Trihalomethanes": (0.0, 300.0),
    "Turbidity": (0.0, 20.0),
}

SYSTEM_INSTRUCTION = """
You are AquaGuard AI, an educational water-quality analysis assistant.

You MUST use the provided tools whenever the user asks to predict a sample,
explain a prediction, compare samples, inspect the dataset, or report model
performance. Never invent predictions, probabilities, metrics, dataset
statistics, or SHAP contributions. Base your answer on tool outputs.

Explain results in clear language for university students. Distinguish:
- the model's learned dataset label from real-world drinking-water safety;
- probability estimates from certified safety measurements;
- SHAP associations/contributions from causation.

Never say water is safe to drink based on this model. Recommend accredited
laboratory testing and relevant local standards for real decisions. If a
question is unrelated to the project, answer briefly and state the scope.

When a tool returns errors or missing artifacts, explain what is missing and
how to fix it. Do not pretend a tool succeeded.
"""


class AquaGuardAgent:
    """Gemini chat agent with restricted, project-specific Python tools."""

    def __init__(
        self,
        pipeline,
        metadata: dict[str, Any],
        project_root: str | Path,
        api_key: str | None = None,
        model_name: str = "gemini-3.8-flash",
    ):
        self.pipeline = pipeline
        self.metadata = metadata
        self.root = Path(project_root)
        self.data_path = self.root / "data" / "raw" / "water_potability.csv"
        self.report_dir = self.root / "reports"
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key not found. Add GEMINI_API_KEY to .env or Streamlit secrets."
            )

        # Import lazily so the rest of AquaGuard can run without an API key.
        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(api_key=self.api_key)
        self.latest_prediction: dict[str, Any] | None = None

        self.tools = [
            self.predict_water_quality,
            self.explain_latest_prediction,
            self.compare_water_samples,
            self.get_model_performance,
            self.get_dataset_overview,
        ]
        self.chat = self.client.chats.create(
            model=self.model_name,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=self.tools,
                temperature=0.25,
            ),
        )

    def _validate_sample(self, values: dict[str, Any]) -> pd.DataFrame:
        missing = [name for name in FEATURES if name not in values]
        if missing:
            raise ValueError(f"Missing required measurements: {missing}")

        clean = {}
        for name in FEATURES:
            try:
                value = float(values[name])
            except (TypeError, ValueError):
                raise ValueError(f"{DISPLAY[name]} must be a number.")
            low, high = BOUNDS[name]
            if not np.isfinite(value) or value < low or value > high:
                raise ValueError(
                    f"{DISPLAY[name]} must be between {low:g} and {high:g} "
                    "for this application's input guardrails."
                )
            clean[name] = value
        return pd.DataFrame([clean], columns=FEATURES)

    def predict_water_quality(
        self,
        ph: float,
        hardness: float,
        solids: float,
        chloramines: float,
        sulfate: float,
        conductivity: float,
        organic_carbon: float,
        trihalomethanes: float,
        turbidity: float,
    ) -> dict[str, Any]:
        """Predict the dataset potability class for a sample's nine measurements.

        Args:
            ph: pH value, from 0 to 14.
            hardness: Hardness measurement.
            solids: Total dissolved solids measurement.
            chloramines: Chloramines measurement.
            sulfate: Sulfate measurement.
            conductivity: Conductivity measurement.
            organic_carbon: Organic carbon measurement.
            trihalomethanes: Trihalomethanes measurement.
            turbidity: Turbidity measurement.
        """
        sample = self._validate_sample({
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity,
        })
        probabilities = self.pipeline.predict_proba(sample)[0]
        potable_probability = float(probabilities[1])
        threshold = float(self.metadata.get("decision_threshold", 0.5))
        predicted_class = int(potable_probability >= threshold)

        self.latest_prediction = {
            "measurements": sample.iloc[0].to_dict(),
            "predicted_class": predicted_class,
            "predicted_label": "Potable (dataset class 1)" if predicted_class else "Non-potable (dataset class 0)",
            "potable_probability": potable_probability,
            "nonpotable_probability": float(probabilities[0]),
            "decision_threshold": threshold,
        }
        return self.latest_prediction

    def explain_latest_prediction(self) -> dict[str, Any]:
        """Calculate local SHAP contributions for the most recent agent prediction.

        Positive contributions move the explained model output toward potable;
        negative contributions move it away. These are not causal effects.
        """
        if self.latest_prediction is None:
            return {"error": "No sample has been predicted in this chat yet. Call predict_water_quality first."}
        if not self.data_path.exists():
            return {"error": "Dataset file is missing. Run the notebook dataset download and training steps first."}

        estimator = self.pipeline.named_steps["model"]
        imputer = self.pipeline.named_steps["imputer"]
        scaler = self.pipeline.named_steps["scaler"]
        sample = pd.DataFrame([self.latest_prediction["measurements"]], columns=FEATURES)
        background_raw = pd.read_csv(self.data_path)[FEATURES].sample(
            n=min(80, len(pd.read_csv(self.data_path))),
            random_state=42
        )
        background = scaler.transform(imputer.transform(background_raw))
        sample_scaled = scaler.transform(imputer.transform(sample))
        model_name = estimator.__class__.__name__

        if model_name in ("RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier"):
            explainer = shap.TreeExplainer(
                estimator, data=background, model_output="probability"
            )
            explanation = explainer(sample_scaled)
        elif model_name == "LogisticRegression":
            explainer = shap.LinearExplainer(estimator, background)
            explanation = explainer(sample_scaled)
        else:
            return {"error": f"SHAP is not configured for {model_name}."}

        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[:, :, 1]
        contributions = values.reshape(-1)
        result = [
            {
                "feature": DISPLAY[name],
                "shap_contribution": float(value),
                "direction": "toward potable" if value > 0 else "away from potable" if value < 0 else "neutral",
            }
            for name, value in zip(FEATURES, contributions)
        ]
        result.sort(key=lambda item: abs(item["shap_contribution"]), reverse=True)
        return {
            "explained_class": "potable class (1)",
            "model": model_name,
            "contributions": result,
            "interpretation_note": (
                "For Logistic Regression these SHAP values are on the model's linear "
                "output scale; tree model probability explanations use probability scale. "
                "Contributions are model explanations, not causal effects."
            ),
        }

    def compare_water_samples(self, sample_a_json: str, sample_b_json: str) -> dict[str, Any]:
        """Compare two water samples. Supply each sample as JSON with the nine feature names.

        Args:
            sample_a_json: JSON object with ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity.
            sample_b_json: JSON object with the same nine feature names.
        """
        sample_a = json.loads(sample_a_json)
        sample_b = json.loads(sample_b_json)

        def run(values):
            frame = self._validate_sample(values)
            probabilities = self.pipeline.predict_proba(frame)[0]
            p = float(probabilities[1])
            threshold = float(self.metadata.get("decision_threshold", 0.5))
            return {
                "predicted_class": int(p >= threshold),
                "potable_probability": p,
                "nonpotable_probability": float(probabilities[0]),
                "decision_threshold": threshold,
            }

        return {"sample_a": run(sample_a), "sample_b": run(sample_b)}

    def get_model_performance(self) -> dict[str, Any]:
        """Return measured held-out test metrics and model comparison from saved reports."""
        metrics = self.metadata.get("metrics", {})
        comparison_path = self.report_dir / "model_comparison.csv"
        comparison = []
        if comparison_path.exists():
            frame = pd.read_csv(comparison_path)
            comparison = frame.replace({np.nan: None}).to_dict(orient="records")
        return {
            "selected_model": self.metadata.get("best_model", "Unknown"),
            "decision_threshold": self.metadata.get("decision_threshold", 0.5),
            "held_out_test_metrics": metrics,
            "model_comparison": comparison,
            "warning": "These are dataset evaluation metrics, not water-safety guarantees.",
        }

    def get_dataset_overview(self) -> dict[str, Any]:
        """Return real dataset dimensions, missing values, target balance and feature statistics."""
        if not self.data_path.exists():
            return {"error": "Dataset file not found. Run the notebook's dataset download step."}
        frame = pd.read_csv(self.data_path)
        target_counts = {}
        if "Potability" in frame:
            target_counts = {
                str(key): int(value)
                for key, value in frame["Potability"].value_counts(dropna=False).items()
            }
        return {
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items()},
            "duplicate_rows": int(frame.duplicated().sum()),
            "target_counts": target_counts,
            "feature_summary": frame[FEATURES].describe().round(3).to_dict(),
        }

    def ask(self, message: str) -> str:
        """Send a user message; Gemini may call the registered Python tools automatically."""
        response = self.chat.send_message(message)
        return response.text or "I couldn't generate a text response. Please rephrase your question."

# -----------------------------------------------------------

loaded = load_artifacts()
with st.sidebar:
    st.markdown("## 💧 AquaGuard AI")
    st.caption("WATER QUALITY INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Home Dashboard",
            "Water Quality Prediction",
            "Explainable AI",
            "Model Performance",
            "Dataset Exploration",
            "AquaGuard AI Agent"
        ],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("Educational machine-learning project")
    st.caption("Not a certified water-safety assessment.")

if page == "Home Dashboard":
    show_hero(
        "EXPLAINABLE MACHINE LEARNING",
        "Understand your water quality",
        "Explore nine water-quality measurements, estimate the dataset's potability label, and understand which features influence the model."
    )
    st.markdown(
        '<div class="aqua-note"><b>Educational use only.</b> AquaGuard AI predicts labels learned '
        'from a public dataset. It is not a laboratory test, regulatory assessment, or guarantee '
        'that a real-world sample is safe to drink.</div>',
        unsafe_allow_html=True
    )

    if loaded is None:
        show_missing_model_message()
    else:
        pipeline, metadata = loaded
        metrics = metadata.get("metrics", {})
        sample_count = "—"
        if DATA_PATH.exists():
            sample_count = f"{len(pd.read_csv(DATA_PATH)):,}"
        model_name = metadata.get("best_model", "Not available")
        accuracy = metrics.get("accuracy")
        f1_value = metrics.get("f1")
        show_kpis([
            ("DATASET SAMPLES", sample_count, "Records in the source dataset"),
            ("SELECTED MODEL", model_name, "Chosen using test-set F1, then ROC-AUC"),
            ("TEST ACCURACY", f"{accuracy:.1%}" if accuracy is not None else "—", "Held-out test set"),
            ("TEST F1-SCORE", f"{f1_value:.1%}" if f1_value is not None else "—", "Potable class")
        ])
        if accuracy is not None and accuracy < 0.65:
            st.warning(
                "The current model has modest test performance. Treat predictions as "
                "experimental and discuss this limitation in your project evaluation."
            )
        st.subheader("How AquaGuard AI works")
        steps = [
            ("1", "Enter measurements", "Provide the nine water-quality measurements."),
            ("2", "Preprocess", "The saved pipeline applies training-fitted imputation and scaling."),
            ("3", "Predict", "The classifier estimates potable and non-potable class probabilities."),
            ("4", "Explain", "SHAP estimates how each feature contributes to the model output.")
        ]
        for number, title, detail in steps:
            st.markdown(
                f'<div class="step-row"><span class="step-number">{number}</span>'
                f'<div><b>{title}</b><br><span style="color:#587184">{detail}</span></div></div>',
                unsafe_allow_html=True
            )
        st.subheader("Model evaluation snapshot")
        st.dataframe(pd.DataFrame([metrics]), use_container_width=True, hide_index=True)
    st.caption("Potability labels reproduce the dataset target; they do not establish real-world drinking-water safety.")

elif page == "Water Quality Prediction":
    show_hero(
        "SAMPLE ANALYSIS",
        "Water quality prediction",
        "Enter the nine measurements to receive the model's predicted class and estimated probabilities."
    )
    if loaded is None:
        show_missing_model_message()
        st.stop()
    pipeline, metadata = loaded

    st.markdown("### Enter sample measurements")
    st.caption("Use the measurement units and conventions represented by the source dataset.")
    with st.form("prediction_form", border=True):
        columns = st.columns(3)
        values = {}
        for index, feature in enumerate(FEATURES):
            low, high = BOUNDS[feature]
            with columns[index % 3]:
                values[feature] = st.number_input(
                    DISPLAY[feature],
                    min_value=float(low),
                    max_value=float(high),
                    value=float(DEFAULTS[feature]),
                    step=0.1,
                    format="%.3f",
                    help=f"Allowed input range for this interface: {low:g} to {high:g}."
                )
        submitted = st.form_submit_button(
            "Analyze water sample", type="primary", use_container_width=True
        )

    if submitted:
        try:
            row = make_prediction_frame(values)
            probabilities = pipeline.predict_proba(row)[0]
            decision_threshold = float(metadata.get("decision_threshold", 0.50))
            prediction = int(float(probabilities[1]) >= decision_threshold)
            potable_probability = float(probabilities[1])
            nonpotable_probability = float(probabilities[0])
            st.session_state["last_prediction"] = values
            st.session_state["last_pred_class"] = prediction
            st.session_state["last_prob"] = potable_probability

            st.markdown("### Prediction result")
            if prediction == 1:
                st.success("Model classification: POTABLE (dataset class 1)")
            else:
                st.error("Model classification: NON-POTABLE (dataset class 0)")
            a, b = st.columns(2)
            a.metric("Potable-class probability", f"{potable_probability:.1%}")
            b.metric("Non-potable-class probability", f"{nonpotable_probability:.1%}")
            st.progress(potable_probability, text="Estimated probability of dataset class 1")
            st.caption(f"Classification threshold selected on validation data: {decision_threshold:.2f}")
            st.info(
                "These are model probabilities, not a certified water-safety result. "
                "A real sample requires appropriate laboratory testing."
            )
            with st.expander("View submitted measurements"):
                st.dataframe(row.rename(columns=DISPLAY), use_container_width=True)
        except Exception as error:
            st.error(f"Prediction failed: {error}")

elif page == "Explainable AI":
    show_hero(
        "MODEL TRANSPARENCY",
        "Why did the model predict this?",
        "Global SHAP plots show overall model behavior. A local explanation shows how features contribute to your latest prediction."
    )
    if loaded is None:
        show_missing_model_message()
        st.stop()
    pipeline, metadata = loaded

    global_bar = ASSET_DIR / "shap_bar.png"
    global_summary = ASSET_DIR / "shap_summary.png"
    left, right = st.columns(2)
    with left:
        st.markdown("### Global feature importance")
        if global_bar.exists():
            st.image(str(global_bar), use_container_width=True)
        else:
            st.info("Run the SHAP section of the notebook to generate this plot.")
    with right:
        st.markdown("### SHAP summary")
        if global_summary.exists():
            st.image(str(global_summary), use_container_width=True)
        else:
            st.info("Run the SHAP section of the notebook to generate this plot.")

    st.markdown(
        '<div class="aqua-note">Positive SHAP contributions move the explained model output '
        'toward the potable class; negative contributions move it away. SHAP explains model '
        'behavior, not physical causation or water safety.</div>',
        unsafe_allow_html=True
    )
    if "last_prediction" not in st.session_state:
        st.info("First make a prediction on the Water Quality Prediction page.")
    else:
        st.markdown("### Explanation for your latest sample")
        try:
            row = make_prediction_frame(st.session_state["last_prediction"])
            local = make_local_shap(pipeline, row)
            fig, ax = plt.subplots(figsize=(9, 4.8))
            plot_data = local.sort_values("SHAP contribution")
            bar_colors = [
                "#d66b58" if value < 0 else "#1597a5"
                for value in plot_data["SHAP contribution"]
            ]
            ax.barh(plot_data["Feature"], plot_data["SHAP contribution"], color=bar_colors)
            ax.axvline(0, color="#38566a", linewidth=1)
            ax.set_xlabel("SHAP contribution (model-output scale)")
            ax.set_title("Feature contributions for this sample", color="#12324a")
            ax.grid(axis="x", alpha=.18)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            st.dataframe(
                local.drop(columns=[]).rename(
                    columns={"SHAP contribution": "Contribution (positive = toward potable)"}
                ),
                use_container_width=True,
                hide_index=True
            )
        except Exception as error:
            st.error(f"Could not calculate the local SHAP explanation: {error}")

elif page == "Model Performance":
    show_hero(
        "EVALUATION",
        "Compare model performance",
        "Review held-out test metrics, confusion matrix, and ROC curves generated by the training notebook."
    )
    comparison_path = REPORT_DIR / "model_comparison.csv"
    if not comparison_path.exists():
        st.warning("Run the training and evaluation section of the notebook first.")
        st.stop()
    results = pd.read_csv(comparison_path)
    numeric_metrics = [
        "validation_f1", "validation_accuracy", "decision_threshold",
        "test_accuracy", "test_precision", "test_recall", "test_f1",
        "test_roc_auc", "test_accuracy_at_0_50", "test_f1_at_0_50"
    ]
    st.dataframe(
        results.style.format({column: "{:.3f}" for column in numeric_metrics if column in results}),
        use_container_width=True,
        hide_index=True
    )
    metric_labels = {
        "test_accuracy": "Test Accuracy",
        "test_precision": "Test Precision",
        "test_recall": "Test Recall",
        "test_f1": "Test F1-score",
        "test_roc_auc": "Test ROC-AUC",
        "test_accuracy_at_0_50": "Test Accuracy at 0.50",
        "test_f1_at_0_50": "Test F1-score at 0.50"
    }
    available_metrics = [key for key in metric_labels if key in results.columns]
    selected_metric = st.selectbox(
        "Metric to visualize", available_metrics,
        format_func=lambda x: metric_labels[x]
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(results["model"], results[selected_metric], color="#0b89a8", width=.58)
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric_labels[selected_metric])
    ax.set_title(f"Model comparison — {metric_labels[selected_metric]}", color="#12324a")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    cm_path = ASSET_DIR / "best_confusion_matrix.png"
    roc_path = ASSET_DIR / "roc_curves.png"
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Selected model confusion matrix")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("Confusion matrix image will appear after training.")
    with c2:
        st.markdown("### ROC curves")
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
        else:
            st.info("ROC curves will appear after training.")
    st.caption("All metrics must come from the held-out test split, not the training data.")

elif page == "Dataset Exploration":
    show_hero(
        "DATA UNDERSTANDING",
        "Explore the water dataset",
        "Inspect the source records, feature distributions, missing values, and relationships between variables."
    )
    if not DATA_PATH.exists():
        st.warning("Dataset file not found. Run the first section of the notebook to download it.")
        st.stop()
    dataset = pd.read_csv(DATA_PATH)
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(dataset):,}")
    c2.metric("Columns", f"{dataset.shape[1]}")
    c3.metric("Duplicate rows", f"{int(dataset.duplicated().sum()):,}")

    tab_preview, tab_stats, tab_missing, tab_charts = st.tabs(
        ["Preview", "Statistics", "Missing values", "Visualizations"]
    )
    with tab_preview:
        st.dataframe(dataset.head(50), use_container_width=True, hide_index=True)
    with tab_stats:
        st.dataframe(dataset.describe().T, use_container_width=True)
    with tab_missing:
        missing = pd.DataFrame({
            "Missing count": dataset.isna().sum(),
            "Missing (%)": (dataset.isna().mean() * 100).round(2)
        })
        st.dataframe(missing, use_container_width=True)
        missing_chart = ASSET_DIR / "missing_values.png"
        if missing_chart.exists():
            st.image(str(missing_chart), use_container_width=True)
    with tab_charts:
        dist_chart = ASSET_DIR / "feature_distributions.png"
        corr_chart = ASSET_DIR / "correlation_heatmap.png"
        if dist_chart.exists():
            st.image(str(dist_chart), use_container_width=True)
        else:
            st.info("Feature distribution charts will appear after running EDA.")
        if corr_chart.exists():
            st.image(str(corr_chart), use_container_width=True)
        else:
            st.info("Correlation heatmap will appear after running EDA.")
        selected_feature = st.selectbox("Inspect a feature", FEATURES)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.hist(dataset[selected_feature].dropna(), bins=30, color="#0b89a8", edgecolor="white")
        ax.set_title(f"Distribution: {DISPLAY[selected_feature]}", color="#12324a")
        ax.set_xlabel(DISPLAY[selected_feature])
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", alpha=.16)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)


elif page == "AquaGuard AI Agent":
    show_hero(
        "GEMINI TOOL-CALLING AGENT",
        "Chat with AquaGuard AI",
        "Ask questions, request a water-quality prediction, explain a result with SHAP, compare samples, or inspect the real dataset and model metrics."
    )
    st.markdown(
        '<div class="aqua-note"><b>How the agent works:</b> Gemini interprets your request and can call '
        'restricted Python tools that access the trained model, SHAP explainer, dataset and evaluation reports. '
        'The LLM does not invent the numerical prediction.</div>',
        unsafe_allow_html=True
    )

    if loaded is None:
        show_missing_model_message()
        st.stop()

    def get_gemini_key():
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        try:
            key = key or st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass
        return key

    api_key = get_gemini_key()
    if not api_key:
        st.warning("Gemini API key is not configured yet.")
        st.markdown("""
        **Set up your Gemini API key**

        1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
        2. In your project root, create a file named `.env` (do not upload or commit it).
        3. Add this line:

        ```text
        GEMINI_API_KEY=your_actual_api_key
        ```

        4. Install `python-dotenv` or instead export the variable in the terminal:

        ```bash
        export GEMINI_API_KEY="your_actual_api_key"
        streamlit run app.py
        ```

        You can also use `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your_actual_api_key"`.
        """)
        st.stop()

    current_pipeline, current_metadata = loaded
    if "aqua_agent" not in st.session_state:
        try:
            st.session_state["aqua_agent"] = AquaGuardAgent(
                pipeline=current_pipeline,
                metadata=current_metadata,
                project_root=ROOT,
                api_key=api_key,
                model_name=os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            )
            st.session_state["aqua_agent_key"] = api_key
            st.session_state["aqua_agent_error"] = None
        except Exception as error:
            st.session_state["aqua_agent_error"] = str(error)

    if st.session_state.get("aqua_agent_key") != api_key:
        st.session_state.pop("aqua_agent", None)
        st.session_state["aqua_agent_key"] = api_key
        st.rerun()

    if st.session_state.get("aqua_agent_error"):
        st.error(f"Could not initialize Gemini agent: {st.session_state['aqua_agent_error']}")
        st.stop()

    agent = st.session_state.get("aqua_agent")
    if agent is None:
        st.error("Agent initialization failed. Check the Gemini key and installed google-genai package.")
        st.stop()

    # Reuse the most recent sample submitted on the Prediction page, if present.
    if agent.latest_prediction is None and "last_prediction" in st.session_state:
        try:
            prior = st.session_state["last_prediction"]
            agent.predict_water_quality(
                ph=prior["ph"],
                hardness=prior["Hardness"],
                solids=prior["Solids"],
                chloramines=prior["Chloramines"],
                sulfate=prior["Sulfate"],
                conductivity=prior["Conductivity"],
                organic_carbon=prior["Organic_carbon"],
                trihalomethanes=prior["Trihalomethanes"],
                turbidity=prior["Turbidity"],
            )
        except Exception:
            pass

    with st.expander("What can I ask the agent?"):
        st.markdown("""
        - **Predict:** "Predict this sample: pH 7.1, hardness 180, solids 15000, chloramines 7, sulfate 300, conductivity 400, organic carbon 12, trihalomethanes 60, turbidity 3."
        - **Explain:** "Explain the SHAP contributions for my latest prediction."
        - **Compare:** "Compare these two samples..." (provide both sets of nine measurements).
        - **Dataset:** "How many missing values are in the dataset? What is the class balance?"
        - **Performance:** "Show the model's held-out accuracy, F1 and ROC-AUC."
        """)

    if "aqua_agent_messages" not in st.session_state:
        st.session_state["aqua_agent_messages"] = []

    header_col, clear_col = st.columns([5, 1])
    with header_col:
        st.caption(f"Connected model: {os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')} · Tools: prediction, SHAP, sample comparison, model metrics, dataset inspection")
    with clear_col:
        if st.button("Clear chat", use_container_width=True):
            st.session_state["aqua_agent_messages"] = []
            st.session_state.pop("aqua_agent", None)
            st.rerun()

    for message in st.session_state["aqua_agent_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask AquaGuard AI about a sample, SHAP, the dataset, or model performance...")
    if prompt:
        st.session_state["aqua_agent_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("AquaGuard is reasoning and calling tools when needed..."):
                try:
                    answer = agent.ask(prompt)
                    st.markdown(answer)
                    st.session_state["aqua_agent_messages"].append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as error:
                    message = str(error)
                    st.error(
                        "The Gemini request failed. Check your API key, internet connection, "
                        f"model availability and API quota. Details: {message}"
                    )
