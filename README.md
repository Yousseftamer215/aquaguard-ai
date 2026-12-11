# AquaGuard AI
## Explainable Water Quality Prediction and Contamination Risk Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) ![SHAP](https://img.shields.io/badge/SHAP-FF0051?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A complete educational machine-learning project that predicts the dataset label (0 = non-potable, 1 = potable) from nine water-quality measurements, compares three classifiers, and explains model behavior with SHAP.

> **Important safety limitation:** This is an educational model trained on a public historical dataset. It is not a laboratory test, regulatory compliance tool, or certified drinking-water safety assessment. Never use it alone to decide whether water is safe to drink.

## Project layout

```text
AquaGuard_AI/
├── app.py                         # Streamlit application (Python)
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                       # Original downloaded CSV
│   └── processed/
├── notebooks/
│   └── AquaGuard_AI.ipynb         # All ML, EDA, training and SHAP work
├── models/                        # Generated model artifacts
├── reports/                       # Dataset and evaluation reports
└── assets/                        # Generated charts
```

There is **one Jupyter notebook** containing all project analysis and machine-learning stages, and a separate **`app.py`** for Streamlit. The dashboard uses a high-contrast navy sidebar, readable KPI cards, responsive layout, and clear model-performance warnings.

## Quick start — VS Code on macOS

1. Extract the ZIP and open the `AquaGuard_AI` folder in VS Code.
2. Open Terminal → New Terminal.
3. Create and activate an environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install the project dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Install the VS Code **Python** and **Jupyter** extensions. Select `.venv/bin/python` as the interpreter and notebook kernel.
6. Open `notebooks/AquaGuard_AI.ipynb`.
7. Run **all cells from top to bottom**. The notebook performs dataset download/inspection, EDA, preprocessing, model training/evaluation, and SHAP analysis in sequence.
8. Once the notebook finishes, launch the dashboard from the project root:

   ```bash
   streamlit run app.py
   ```

9. Open http://localhost:8501 if the browser does not open automatically.

## Dataset

Source: https://huggingface.co/datasets/revis77/water_potability

Notebook part 1 downloads `water_potability.csv` into `data/raw/` if it is not already present. It checks the expected nine features and target column, then calculates actual local statistics. Do not assume reported metrics until the notebook has run successfully.

Expected input features:
- pH
- Hardness
- Solids
- Chloramines
- Sulfate
- Conductivity
- Organic Carbon
- Trihalomethanes
- Turbidity

Target: `Potability` (0 = non-potable, 1 = potable).

## What the single notebook contains

### Part 1 — Dataset Inspection and EDA
- Downloads and validates the source CSV.
- Calculates shape, dtypes, missing values, duplicate rows, target distribution and descriptive statistics.
- Audits IQR outliers without automatically deleting unusual measurements.
- Generates missing-value, class-distribution, feature-distribution and correlation charts.
- Saves dataset inspection and outlier reports.

### Part 2 — Preprocessing, Training and Evaluation
- Uses a stratified train/test split.
- Fits median imputation and standard scaling only on training data inside Scikit-learn pipelines.
- Trains Logistic Regression, Random Forest and Gradient Boosting.
- Calculates accuracy, precision, recall, F1-score, ROC-AUC, classification report and confusion matrix.
- Compares ROC curves and selects the best model using potable-class F1-score, with ROC-AUC as a tie-breaker.
- Saves the fitted pipeline, metadata, model comparison, and test split.

### Part 3 — SHAP Explainability
- Uses TreeExplainer for tree models and LinearExplainer for Logistic Regression.
- Calculates global feature importance and generates SHAP summary and bar plots.
- The Streamlit app calculates local SHAP contributions for the latest submitted sample.

## Streamlit dashboard pages

1. **Home Dashboard:** dataset size, selected model and held-out performance.
2. **Water Quality Prediction:** nine numeric inputs, predicted class and class probabilities.
3. **Explainable AI:** global SHAP plots and individual feature contributions.
4. **Model Performance:** model comparison, metric chart, confusion matrix and ROC curves.
5. **Dataset Exploration:** dataset preview, statistics, missing values, distributions and correlation chart.

## Algorithms in simple terms

- **Logistic Regression:** a linear probabilistic classifier and baseline model. Scaling helps optimization; class weights can account for imbalance.
- **Random Forest:** combines many decision trees trained on bootstrap samples and feature subsets. It can learn nonlinear patterns.
- **Gradient Boosting:** builds trees sequentially, with later trees focusing on errors made by earlier ones.

## SHAP in simple terms

SHAP assigns each input feature a contribution relative to a baseline model output. Positive contributions push the model's potable-class output upward; negative contributions push it downward. Global importance is based on mean absolute SHAP values across explained samples. SHAP explains model behavior, not physical causation or scientific proof of safety.

## Why preprocessing avoids leakage

The dataset is split before preprocessing is fitted. The imputer and scaler are inside a Scikit-learn pipeline and are fitted only on training data. The held-out test data is reserved for evaluation.

## Limitations

- The dataset is relatively small and its representativeness is unknown.
- Dataset labels do not replace laboratory tests or regulatory water-quality standards.
- A single holdout split has uncertainty; future work should use repeated stratified cross-validation and calibration.
- Measurement noise, missingness and distribution shift may affect predictions.
- SHAP explains the model, not the underlying physical or causal mechanisms.
- UI input bounds are broad plausibility guardrails, not legal or health thresholds.

## Future improvements

- Repeated stratified cross-validation and confidence intervals.
- Probability calibration and decision-threshold analysis.
- External validation on independent laboratory datasets.
- Model monitoring and drift detection.
- Unit-aware validation and regulatory reference comparisons with authoritative citations.
- Prediction history and downloadable reports.

## Troubleshooting

- If dataset download fails, manually download `water_potability.csv` from the Hugging Face dataset page and place it in `data/raw/`.
- If the app reports missing model artifacts, run the complete notebook from the beginning, especially the training and SHAP parts.
- If a module is missing, confirm VS Code uses `.venv` and rerun `pip install -r requirements.txt`.
- Stop Streamlit with `Ctrl+C` in the terminal.

## Professor discussion questions

**Why stratify the split?** To preserve target-class proportions in both training and test subsets.

**Why median imputation?** It is robust to skew and outliers and is fitted on training data only.

**Why scale features?** Logistic Regression benefits from comparable feature scales. Tree models are less sensitive, but a consistent pipeline simplifies comparison.

**Why tune the probability threshold?** A classifier's default 0.50 cutoff is not always best for F1. We choose the cutoff using validation data and then report final performance on a separate untouched test set. The test data is never used to pick the model or threshold.

**Can you guarantee a specific accuracy?** No. A valid score depends on the data split, dataset signal and model generalization. The project should report its measured held-out metrics honestly.

**What is data leakage?** Information from the test set influencing training or preprocessing. The pipeline is fitted only on training data.

**What does SHAP explain?** How input features contribute to this model's output relative to a reference background, not why water is scientifically safe or unsafe.

**Does a potable prediction guarantee safe water?** No. It predicts the historical dataset label and is not a substitute for laboratory testing.

**Why compare three models?** Logistic Regression provides a linear baseline; Random Forest and Gradient Boosting can learn nonlinear relationships.

## Gemini Generative AI agent

AquaGuard AI includes an optional Gemini-powered tool-calling agent in the Streamlit navigation.

### Agent tools

The agent can call these local Python functions:
- `predict_water_quality`: validates nine measurements and calls the saved ML pipeline. Uses the decision threshold saved during training.
- `explain_latest_prediction`: calculates local SHAP contributions for the latest sample predicted by the agent.
- `compare_water_samples`: runs the same saved pipeline on two user-provided JSON samples.
- `get_model_performance`: reads the saved held-out test metrics and model comparison report.
- `get_dataset_overview`: reads actual dataset dimensions, missing values, duplicates, class counts and feature statistics.

Gemini decides which tool to call based on the user's request. Tool results—not LLM guesses—supply the numerical predictions, SHAP values, dataset statistics and model metrics. The system instruction tells Gemini not to claim that model output certifies drinking-water safety.

### Configure Gemini

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`.
3. Replace the placeholder with your key:

   ```text
   GEMINI_API_KEY=your_actual_api_key
   GEMINI_MODEL=gemini-3.8-flash
   ```

4. Keep `.env` private. It is included in `.gitignore` and must never be uploaded to GitHub or shared.
5. Install updated dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Run the notebook first to create model artifacts, then launch:

   ```bash
   streamlit run app.py
   ```

7. Open **AquaGuard AI Agent** in the sidebar and ask a question.

You can alternatively export the key in the terminal:

```bash
export GEMINI_API_KEY="your_actual_api_key"
streamlit run app.py
```

For Streamlit hosting, add `GEMINI_API_KEY` to the app's secrets settings rather than committing a secrets file.

### Agent architecture

The agent is a tool-calling orchestrator, not a second predictive model. Gemini interprets natural-language requests and selects among the registered tools. The tools execute locally using the trained Scikit-learn pipeline, SHAP, and saved dataset/report files. Gemini then explains the returned evidence in natural language.

### Tests

The local tool layer was smoke-tested with a deterministic fake pipeline for input validation, saved-threshold handling, sample comparison and metrics retrieval. This does not validate live Gemini API connectivity; a real API key and internet connection are required for that. The full agent class is also included as a reference code cell in the single project notebook, while its runtime copy is embedded in `app.py`.

## Author

**Youssef Tamer Faisal** — AI & Data Science, AASTMT
[LinkedIn](https://www.linkedin.com/in/youssef-tamer-812b162b5/) · [GitHub](https://github.com/Yousseftamer215)

## License

Released under the [MIT License](LICENSE).
