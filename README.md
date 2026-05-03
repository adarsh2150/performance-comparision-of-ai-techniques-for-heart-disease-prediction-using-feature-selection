# Heart Disease Prediction with XAI-Guided Feature Selection

## 🫀 Project Overview

This project implements **Explainability-Guided Feature Selection (XAI-FS)** and a novel **Explanation Stability Score (ESS)** for heart disease prediction using machine learning.

### Key Features:
- Multiple ML models (Logistic Regression, Random Forest, SVM, XGBoost)
- SHAP-based feature importance and selection
- LIME local explanations
- Novel ESS metric for measuring explanation reliability
- Risk stratification (Low/Medium/High)
- Publication-ready visualizations

## 📁 Project Structure

```
heart/
├── data/                  # Place your dataset here
│   └── heart.csv
├── src/
│   ├── data_preprocessing.py
│   ├── baseline_models.py
│   ├── shap_analysis.py
│   ├── feature_selection.py
│   ├── lime_analysis.py
│   ├── ess_calculator.py
│   └── visualization.py
├── outputs/
│   ├── figures/           # Generated plots
│   └── results/           # CSV results
├── main.py                # Main execution script
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add Your Dataset
Place your heart disease CSV file in the `data/` directory:
```
data/heart.csv
```

The dataset should contain:
- Feature columns (age, sex, chest pain type, etc.)
- Target column (named `target`, `HeartDisease`, or `output`)

### 3. Run the Pipeline
```bash
python main.py
```

## 📊 Pipeline Steps

| Step | Description |
|------|-------------|
| 1 | Dataset Loading & Understanding |
| 2 | Data Cleaning & Preprocessing |
| 3 | Risk Stratification Setup |
| 4 | Train-Test Split (80/20) |
| 5 | Baseline Model Training |
| 6 | SHAP Explainability Analysis |
| 7 | XAI-Guided Feature Selection |
| 8 | Retrain Models with Selected Features |
| 9 | LIME Local Explanations |
| 10 | Explanation Stability Score (ESS) |
| 11 | Final Model Comparison |
| 12 | Visualization Generation |
| 13 | Workflow Diagram |
| 14 | Result Analysis & Conclusions |
| 15 | Future Scope |

## 📈 Explanation Stability Score (ESS)

The novel ESS metric measures how consistent model explanations are:

```
ESS = 1 / (1 + variance of SHAP importance)
```

**Interpretation:**
- ESS ≥ 0.8 → Highly stable explanations ✅
- ESS ≥ 0.6 → Moderately stable 🟡
- ESS < 0.6 → Unstable explanations ⚠️

## 🔧 Configuration

Modify these parameters in `main.py`:
- `top_k`: Number of features to select (default: 10)
- `n_bootstrap`: Bootstrap samples for ESS (default: 30)
- `test_size`: Test split ratio (default: 0.2)

## 📝 Output Files

After running, find results in `outputs/`:

### Results (CSV)
- `baseline_results.csv` - Before XAI-FS metrics
- `xai_results.csv` - After XAI-FS metrics
- `comparison.csv` - Before vs After comparison
- `ess_results.csv` - ESS scores
- `final_comparison.csv` - Complete comparison table
- `risk_stratification.csv` - Patient risk categories

### Figures (PNG)
- SHAP summary plots
- ESS comparison chart
- Model performance comparisons
- Workflow diagram
- LIME explanations

## 📚 Technology Stack

- **Python 3.x**
- **pandas, numpy** - Data manipulation
- **scikit-learn** - ML models
- **SHAP** - Global explainability
- **LIME** - Local explainability
- **XGBoost** - Gradient boosting
- **matplotlib, seaborn** - Visualization

## 🏥 Healthcare Relevance

- Explainable predictions for clinical trust
- Risk stratification for patient triage
- Stable explanations for consistent decision-making
- Feature insights for understanding heart disease factors

## 📄 License

This project is for educational and research purposes.

## 👥 Contributors

Heart Disease Prediction with XAI-FS Project
