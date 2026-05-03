"""
Heart Disease Prediction - Complete XAI Dashboard
==================================================
Model Comparison | Feature Selection | SHAP | LIME
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
import shap
import lime
import lime.lime_tabular
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Heart Disease XAI Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Styling
st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
    h1 { color: #e94560; text-align: center; font-weight: 700; }
    h2 { color: #0f3460; border-bottom: 3px solid #e94560; padding-bottom: 10px; }
    h3 { color: #16213e; }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; padding: 15px; border-radius: 10px;
        text-align: center; margin: 5px 0;
    }
    .success-card { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .warning-card { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .danger-card { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); }
    
    .prediction-card {
        padding: 30px; border-radius: 20px; text-align: center;
        margin: 20px 0; box-shadow: 0 10px 40px rgba(0,0,0,0.2);
    }
    .low-risk { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); color: white; }
    .medium-risk { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; }
    .high-risk { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); color: white; }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; border: none; border-radius: 15px;
        padding: 10px 25px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load and prepare data."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'heart.csv')
    
    if not os.path.exists(data_path):
        return None, None, None
    
    df = pd.read_csv(data_path)
    target_col = 'target' if 'target' in df.columns else df.columns[-1]
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    return X, y, df


@st.cache_data
def get_feature_selection_results(_X, _y, feature_names):
    """Apply multiple feature selection methods."""
    results = {}
    
    # 1. ANOVA F-test
    selector_anova = SelectKBest(f_classif, k='all')
    selector_anova.fit(_X, _y)
    results['ANOVA F-test'] = pd.DataFrame({
        'Feature': feature_names,
        'Score': selector_anova.scores_
    }).sort_values('Score', ascending=False)
    
    # 2. Mutual Information
    mi_scores = mutual_info_classif(_X, _y, random_state=42)
    results['Mutual Information'] = pd.DataFrame({
        'Feature': feature_names,
        'Score': mi_scores
    }).sort_values('Score', ascending=False)
    
    # 3. Random Forest Importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(_X, _y)
    results['Random Forest'] = pd.DataFrame({
        'Feature': feature_names,
        'Score': rf.feature_importances_
    }).sort_values('Score', ascending=False)
    
    # 4. RFE with Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rfe = RFE(lr, n_features_to_select=len(feature_names))
    rfe.fit(_X, _y)
    results['RFE (LogReg)'] = pd.DataFrame({
        'Feature': feature_names,
        'Score': rfe.ranking_
    }).sort_values('Score')  # Lower rank = more important
    
    return results


@st.cache_data
def train_and_evaluate_models(_X_train, _X_test, _y_train, _y_test):
    """Train models and get metrics."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        model.fit(_X_train, _y_train)
        y_pred = model.predict(_X_test)
        y_prob = model.predict_proba(_X_test)[:, 1]
        
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(_y_test, y_pred),
            'Precision': precision_score(_y_test, y_pred, average='weighted'),
            'Recall': recall_score(_y_test, y_pred, average='weighted'),
            'F1-Score': f1_score(_y_test, y_pred, average='weighted'),
            'ROC-AUC': roc_auc_score(_y_test, y_prob)
        })
        trained_models[name] = model
    
    return pd.DataFrame(results), trained_models


def plot_model_comparison(results_df, title="Model Performance Comparison"):
    """Create model comparison bar chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    x = np.arange(len(results_df))
    width = 0.15
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']
    
    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i*width, results_df[metric], width, label=metric, color=colors[i], alpha=0.8)
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df['Model'], rotation=15, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_feature_importance_comparison(fs_results, top_k=10):
    """Compare feature rankings across methods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, top_k))
    
    for idx, (method, df) in enumerate(fs_results.items()):
        ax = axes[idx]
        top_features = df.head(top_k)
        
        bars = ax.barh(range(len(top_features)), top_features['Score'], color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['Feature'])
        ax.invert_yaxis()
        ax.set_xlabel('Score')
        ax.set_title(f'{method}', fontsize=12, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.suptitle('Feature Selection Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_shap_plot(model, model_name, X_train, X_test, feature_names):
    """Generate SHAP plot."""
    try:
        if model_name in ['Random Forest', 'XGBoost']:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test[:50])
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            background = shap.sample(X_train, 30)
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_test[:30])
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        
        # Create importance plot
        mean_shap = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'SHAP Importance': mean_shap
        }).sort_values('SHAP Importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(importance_df)))[::-1]
        
        ax.barh(importance_df['Feature'], importance_df['SHAP Importance'], color=colors)
        ax.set_xlabel('Mean |SHAP Value|', fontsize=12, fontweight='bold')
        ax.set_title(f'SHAP Feature Importance - {model_name}', fontsize=14, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig, importance_df
    except Exception as e:
        st.error(f"SHAP Error: {e}")
        return None, None


def create_lime_plot(model, X_train, X_test, feature_names, sample_idx=0):
    """Generate LIME explanation."""
    try:
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=feature_names,
            class_names=['No Disease', 'Heart Disease'],
            mode='classification'
        )
        
        explanation = explainer.explain_instance(
            data_row=X_test[sample_idx],
            predict_fn=model.predict_proba,
            num_features=10
        )
        
        exp_list = explanation.as_list()
        features = [e[0] for e in exp_list]
        values = [e[1] for e in exp_list]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#e74c3c' if v > 0 else '#3498db' for v in values]
        
        ax.barh(range(len(features)), values, color=colors)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.set_xlabel('Contribution', fontsize=12, fontweight='bold')
        ax.set_title('LIME Explanation\n(Red = Increases Risk, Blue = Decreases Risk)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig, exp_list
    except Exception as e:
        st.error(f"LIME Error: {e}")
        return None, None


def get_risk_category(prob):
    if prob <= 0.33:
        return "Low Risk", "low-risk", "🟢"
    elif prob <= 0.66:
        return "Medium Risk", "medium-risk", "🟡"
    else:
        return "High Risk", "high-risk", "🔴"


def main():
    st.markdown("<h1>🫀 Heart Disease Prediction - XAI Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#666;'>Model Comparison | Feature Selection | SHAP | LIME</p>", unsafe_allow_html=True)
    
    # Load data
    X, y, df = load_data()
    if X is None:
        st.error("Dataset not found! Please ensure 'data/heart.csv' exists.")
        return
    
    feature_names = X.columns.tolist()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Model Comparison", 
        "🎯 Feature Selection", 
        "🔍 SHAP Analysis",
        "🔬 LIME Analysis",
        "🫀 Predict"
    ])
    
    # ==================== TAB 1: Model Comparison ====================
    with tab1:
        st.markdown("## 📊 AI Model Performance Comparison")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🚀 Train & Compare All Models", key="train_models"):
                with st.spinner("Training models..."):
                    results_df, trained_models = train_and_evaluate_models(
                        X_train, X_test, y_train, y_test
                    )
                    st.session_state['results_df'] = results_df
                    st.session_state['trained_models'] = trained_models
                    st.session_state['X_train'] = X_train
                    st.session_state['X_test'] = X_test
                    
                    st.success("✅ All models trained successfully!")
                    
                    # Show comparison chart
                    fig = plot_model_comparison(results_df)
                    st.pyplot(fig)
                    
                    # Show metrics table
                    st.markdown("### 📋 Detailed Metrics")
                    st.dataframe(results_df.set_index('Model').style.format("{:.4f}").background_gradient(cmap='RdYlGn', axis=0))
                    
                    # Best model
                    best_model = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
                    best_acc = results_df['Accuracy'].max()
                    st.markdown(f"""
                    <div class="metric-card success-card">
                        <h3>🏆 Best Model: {best_model}</h3>
                        <p style="font-size:24px;">Accuracy: {best_acc:.2%}</p>
                    </div>
                    """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### ℹ️ Models Used")
            st.info("""
            **1. Logistic Regression**
            - Linear model for classification
            - Fast and interpretable
            
            **2. Random Forest**
            - Ensemble of decision trees
            - Handles non-linearity
            
            **3. Support Vector Machine**
            - Kernel-based classification
            - Good for complex boundaries
            
            **4. XGBoost**
            - Gradient boosting framework
            - High performance
            """)
    
    # ==================== TAB 2: Feature Selection ====================
    with tab2:
        st.markdown("## 🎯 Feature Selection Methods Comparison")
        
        if st.button("🔄 Compare Feature Selection Methods", key="fs_compare"):
            with st.spinner("Analyzing features..."):
                fs_results = get_feature_selection_results(X, y, feature_names)
                st.session_state['fs_results'] = fs_results
                
                # Plot comparison
                fig = plot_feature_importance_comparison(fs_results)
                st.pyplot(fig)
                
                # Show top features from each method
                st.markdown("### 🏆 Top 5 Features by Each Method")
                cols = st.columns(4)
                
                for idx, (method, df) in enumerate(fs_results.items()):
                    with cols[idx]:
                        st.markdown(f"**{method}**")
                        for i, row in df.head(5).iterrows():
                            st.write(f"• {row['Feature']}")
                
                # Consensus features
                st.markdown("### 🎯 Consensus Top Features")
                all_top5 = []
                for method, df in fs_results.items():
                    all_top5.extend(df.head(5)['Feature'].tolist())
                
                from collections import Counter
                feature_counts = Counter(all_top5)
                consensus = [f for f, c in feature_counts.most_common(5)]
                
                st.success(f"**Features appearing in multiple methods:** {', '.join(consensus)}")
        
        st.markdown("---")
        st.markdown("### 📖 Feature Selection Methods Explained")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **ANOVA F-test**
            - Statistical test measuring variance between classes
            - Higher score = more discriminative feature
            
            **Mutual Information**
            - Measures dependency between feature and target
            - Captures non-linear relationships
            """)
        with col2:
            st.markdown("""
            **Random Forest Importance**
            - Based on impurity decrease in trees
            - Considers feature interactions
            
            **Recursive Feature Elimination (RFE)**
            - Recursively removes least important features
            - Model-based ranking
            """)
    
    # ==================== TAB 3: SHAP Analysis ====================
    with tab3:
        st.markdown("## 🔍 SHAP Explainability Analysis")
        
        st.markdown("""
        <div style="background: #e8f4f8; padding: 15px; border-radius: 10px; border-left: 4px solid #3498db;">
            <b>SHAP (SHapley Additive exPlanations)</b> uses game theory to explain model predictions.
            Each feature gets a SHAP value showing its contribution to the prediction.
        </div>
        """, unsafe_allow_html=True)
        
        selected_model = st.selectbox(
            "Select Model for SHAP Analysis",
            ['Random Forest', 'XGBoost', 'Logistic Regression'],
            key="shap_model"
        )
        
        if st.button("📊 Generate SHAP Analysis", key="shap_btn"):
            with st.spinner(f"Computing SHAP values for {selected_model}..."):
                # Train model
                if selected_model == 'Random Forest':
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                elif selected_model == 'XGBoost':
                    model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
                else:
                    model = LogisticRegression(max_iter=1000, random_state=42)
                
                model.fit(X_train, y_train)
                
                fig, importance_df = create_shap_plot(model, selected_model, X_train, X_test, feature_names)
                if fig:
                    st.pyplot(fig)
                    
                    st.markdown("### 📋 SHAP Feature Rankings")
                    st.dataframe(importance_df.sort_values('SHAP Importance', ascending=False))
    
    # ==================== TAB 4: LIME Analysis ====================
    with tab4:
        st.markdown("## 🔬 LIME Local Explanations")
        
        st.markdown("""
        <div style="background: #f8e8e8; padding: 15px; border-radius: 10px; border-left: 4px solid #e74c3c;">
            <b>LIME (Local Interpretable Model-agnostic Explanations)</b> explains individual predictions
            by fitting a simple model around that specific instance.
        </div>
        """, unsafe_allow_html=True)
        
        sample_idx = st.slider("Select Test Sample Index", 0, min(50, len(X_test)-1), 0)
        
        if st.button("🔬 Generate LIME Explanation", key="lime_btn"):
            with st.spinner("Computing LIME explanation..."):
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                fig, exp_list = create_lime_plot(model, X_train, X_test, feature_names, sample_idx)
                if fig:
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.pyplot(fig)
                    
                    with col2:
                        st.markdown("### Feature Contributions")
                        st.markdown("**🔴 Increasing Risk:**")
                        for feat, val in exp_list:
                            if val > 0:
                                st.write(f"• {feat}: +{val:.3f}")
                        
                        st.markdown("**🔵 Decreasing Risk:**")
                        for feat, val in exp_list:
                            if val < 0:
                                st.write(f"• {feat}: {val:.3f}")
    
    # ==================== TAB 5: Prediction ====================
    with tab5:
        st.markdown("## 🫀 Heart Disease Risk Prediction")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### Enter Patient Data")
            
            age = st.slider("Age", 20, 90, 50)
            sex = st.selectbox("Sex", ["Male", "Female"])
            cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal", "Asymptomatic"])
            trestbps = st.slider("Blood Pressure (mm Hg)", 80, 200, 120)
            chol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
            fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])
            restecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
            thalach = st.slider("Max Heart Rate", 60, 220, 150)
            exang = st.selectbox("Exercise Angina", ["No", "Yes"])
            oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0, 0.1)
            slope = st.selectbox("ST Slope", ["Upsloping", "Flat", "Downsloping"])
            ca = st.slider("Major Vessels (0-4)", 0, 4, 0)
            thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
        
        with col2:
            st.markdown("### Prediction Result")
            
            model_choice = st.selectbox("Select Model", ["Random Forest", "XGBoost", "Logistic Regression", "SVM"])
            
            if st.button("🔮 Predict", key="predict_btn"):
                # Prepare input
                input_data = np.array([[
                    age, 
                    1 if sex == "Male" else 0,
                    ["Typical Angina", "Atypical Angina", "Non-anginal", "Asymptomatic"].index(cp),
                    trestbps, chol,
                    1 if fbs == "Yes" else 0,
                    ["Normal", "ST-T Abnormality", "LV Hypertrophy"].index(restecg),
                    thalach,
                    1 if exang == "Yes" else 0,
                    oldpeak,
                    ["Upsloping", "Flat", "Downsloping"].index(slope),
                    ca,
                    ["Normal", "Fixed Defect", "Reversible Defect"].index(thal) + 1
                ]])
                
                input_scaled = scaler.transform(input_data)
                
                # Train and predict
                if model_choice == "Random Forest":
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                elif model_choice == "XGBoost":
                    model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
                elif model_choice == "SVM":
                    model = SVC(probability=True, random_state=42)
                else:
                    model = LogisticRegression(max_iter=1000, random_state=42)
                
                model.fit(X_scaled, y)
                probability = model.predict_proba(input_scaled)[0][1]
                risk_cat, risk_class, emoji = get_risk_category(probability)
                
                st.markdown(f"""
                <div class="prediction-card {risk_class}">
                    <h1 style="font-size: 50px; margin: 0;">{emoji}</h1>
                    <h2 style="color: white; margin: 10px 0;">{risk_cat}</h2>
                    <p style="font-size: 36px; font-weight: bold;">{probability*100:.1f}%</p>
                    <p>Probability of Heart Disease</p>
                </div>
                """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 10px;">
        <p style="color: #e94560;">⚠️ For educational purposes only. Consult healthcare professionals.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
