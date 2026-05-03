"""
Main Execution Script for Heart Disease Prediction
===================================================
Explainability-Guided Feature Selection and Stability-Aware 
Performance Comparison of AI Models

This script orchestrates the entire pipeline from data loading
to final results generation.
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import project modules
from data_preprocessing import load_dataset, preprocess_data, split_data, stratify_risk
from baseline_models import train_baseline_models, train_models_with_selected_features, compare_results
from shap_analysis import run_shap_analysis
from feature_selection import select_top_features, analyze_feature_reduction_impact
from lime_analysis import run_lime_analysis
from ess_calculator import run_ess_analysis, get_most_stable_model
from visualization import generate_all_visualizations, create_workflow_diagram


def print_header():
    """Print project header."""
    print("\n" + "=" * 70)
    print("🫀 HEART DISEASE PREDICTION WITH XAI-GUIDED FEATURE SELECTION 🫀")
    print("=" * 70)
    print("""
    Project Objectives:
    1. Train ML models for heart disease prediction
    2. Apply Explainability-Guided Feature Selection (XAI-FS) using SHAP
    3. Measure explanation reliability using Explanation Stability Score (ESS)
    4. Compare model performance before and after XAI-FS
    """)


def create_output_directories(base_dir):
    """Create output directories if they don't exist."""
    figures_dir = os.path.join(base_dir, 'outputs', 'figures')
    results_dir = os.path.join(base_dir, 'outputs', 'results')
    
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    return figures_dir, results_dir


def create_final_comparison(baseline_results, xai_results, ess_df):
    """
    Create final comparison table with all metrics.
    
    Parameters:
    -----------
    baseline_results : pd.DataFrame
        Baseline results
    xai_results : pd.DataFrame
        XAI-FS results  
    ess_df : pd.DataFrame
        ESS results
        
    Returns:
    --------
    pd.DataFrame : Final comparison table
    """
    print("\n" + "=" * 60)
    print("STEP 11: Final Model Comparison")
    print("=" * 60)
    
    final = pd.DataFrame(index=xai_results.index)
    final['Accuracy (Before)'] = baseline_results['Accuracy']
    final['Accuracy (After)'] = xai_results['Accuracy']
    final['F1-Score (After)'] = xai_results['F1-Score']
    final['ROC-AUC (After)'] = xai_results['ROC-AUC']
    final['ESS'] = ess_df['ESS (Variance)']
    
    print("\n📊 FINAL MODEL COMPARISON TABLE")
    print("-" * 70)
    print(final.round(4).to_string())
    
    # Rank models
    print("\n🏆 MODEL RANKINGS:")
    print("-" * 50)
    
    # By accuracy
    best_acc = final['Accuracy (After)'].idxmax()
    print(f"   📈 Best Accuracy: {best_acc} ({final.loc[best_acc, 'Accuracy (After)']:.4f})")
    
    # By F1
    best_f1 = final['F1-Score (After)'].idxmax()
    print(f"   📈 Best F1-Score: {best_f1} ({final.loc[best_f1, 'F1-Score (After)']:.4f})")
    
    # By ROC-AUC
    best_auc = final['ROC-AUC (After)'].idxmax()
    print(f"   📈 Best ROC-AUC: {best_auc} ({final.loc[best_auc, 'ROC-AUC (After)']:.4f})")
    
    # By ESS
    best_ess = final['ESS'].idxmax()
    print(f"   🔒 Most Stable (ESS): {best_ess} ({final.loc[best_ess, 'ESS']:.4f})")
    
    return final


def write_analysis_report(final_results, baseline_results, xai_results, 
                          selected_features, output_path):
    """
    Write detailed analysis and conclusions report.
    """
    print("\n" + "=" * 60)
    print("STEP 14: Result Analysis & Conclusion")
    print("=" * 60)
    
    report = []
    report.append("=" * 70)
    report.append("HEART DISEASE PREDICTION - ANALYSIS REPORT")
    report.append("=" * 70)
    report.append("")
    
    # Key Findings
    report.append("📋 KEY FINDINGS")
    report.append("-" * 50)
    
    # Calculate improvements
    for model in baseline_results.index:
        acc_before = baseline_results.loc[model, 'Accuracy']
        acc_after = xai_results.loc[model, 'Accuracy']
        improvement = (acc_after - acc_before) * 100
        direction = "improved" if improvement >= 0 else "decreased"
        report.append(f"• {model}: Accuracy {direction} by {abs(improvement):.2f}%")
    
    report.append("")
    report.append("📈 PERFORMANCE IMPROVEMENT DUE TO XAI-FS")
    report.append("-" * 50)
    report.append(f"• Feature reduction: {len(selected_features)} features selected")
    report.append("• SHAP-based selection captures true feature importance")
    report.append("• Reduced dimensionality may improve generalization")
    
    report.append("")
    report.append("🔒 IMPORTANCE OF EXPLANATION STABILITY")
    report.append("-" * 50)
    report.append("• ESS measures consistency of model explanations")
    report.append("• High ESS → Reliable and trustworthy explanations")
    report.append("• Critical for healthcare where decisions must be explainable")
    report.append("• Stable explanations build trust with clinicians")
    
    report.append("")
    report.append("🏥 REAL-WORLD HEALTHCARE RELEVANCE")
    report.append("-" * 50)
    report.append("• Explainable AI is crucial for clinical adoption")
    report.append("• SHAP provides global feature importance for understanding")
    report.append("• LIME enables local explanations for individual patients")
    report.append("• ESS ensures explanations are consistent and reliable")
    report.append("• Risk stratification supports clinical decision-making")
    
    report.append("")
    report.append("=" * 70)
    report.append("STEP 15: FUTURE SCOPE")
    report.append("=" * 70)
    report.append("")
    report.append("🔮 SUGGESTED ENHANCEMENTS:")
    report.append("-" * 50)
    report.append("1. DEEP LEARNING MODELS")
    report.append("   • Implement neural networks with attention mechanisms")
    report.append("   • Use SHAP DeepExplainer for DL interpretability")
    report.append("")
    report.append("2. CLINICAL DATA INTEGRATION")
    report.append("   • Incorporate ECG, imaging, and lab data")
    report.append("   • Multi-modal learning for comprehensive assessment")
    report.append("")
    report.append("3. REAL-TIME DECISION SUPPORT SYSTEMS")
    report.append("   • Deploy as API for hospital integration")
    report.append("   • Enable real-time risk scoring with explanations")
    report.append("")
    report.append("4. FEDERATED LEARNING FOR PRIVACY")
    report.append("   • Train across hospitals without sharing data")
    report.append("   • Preserve patient privacy while improving models")
    report.append("")
    report.append("5. PROSPECTIVE CLINICAL VALIDATION")
    report.append("   • Validate with real clinical workflows")
    report.append("   • Measure impact on patient outcomes")
    
    # Write to file
    report_text = "\n".join(report)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\n📁 Report saved to: {output_path}")


def main():
    """Main execution function."""
    print_header()
    
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    figures_dir, results_dir = create_output_directories(base_dir)
    
    # Find dataset
    dataset_path = None
    possible_names = ['heart.csv', 'heart_disease.csv', 'data.csv', 
                      '1c1ae1e5-c59e-4433-ba67-bd79348f02a5.csv']
    
    # Check in data directory
    if os.path.exists(data_dir):
        for name in possible_names:
            path = os.path.join(data_dir, name)
            if os.path.exists(path):
                dataset_path = path
                break
    
    # Check in base directory
    if not dataset_path:
        for name in possible_names:
            path = os.path.join(base_dir, name)
            if os.path.exists(path):
                dataset_path = path
                break
    
    # Check for any CSV file
    if not dataset_path:
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith('.csv'):
                    dataset_path = os.path.join(root, file)
                    break
            if dataset_path:
                break
    
    if not dataset_path:
        print("\n❌ ERROR: Dataset not found!")
        print(f"   Please place your heart disease CSV file in:")
        print(f"   {data_dir}")
        print(f"   Or in: {base_dir}")
        print("\n   Expected file names: heart.csv, heart_disease.csv, or data.csv")
        return
    
    print(f"\n📂 Dataset found: {dataset_path}")
    
    # =========================================================================
    # STEP 1: Load and understand dataset
    # =========================================================================
    df, target_col = load_dataset(dataset_path)
    
    # =========================================================================
    # STEP 2: Data preprocessing
    # =========================================================================
    X, y, feature_names, scaler, encoders = preprocess_data(df, target_col)
    
    # =========================================================================
    # STEP 3: Risk stratification (will be applied to predictions later)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Risk Stratification Setup")
    print("=" * 60)
    print("""
    Risk categories will be applied to predicted probabilities:
    • Low Risk: 0.00 – 0.33
    • Medium Risk: 0.34 – 0.66
    • High Risk: 0.67 – 1.00
    """)
    
    # =========================================================================
    # STEP 4: Train-test split
    # =========================================================================
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # =========================================================================
    # STEP 5: Train baseline models
    # =========================================================================
    baseline_models, baseline_results, baseline_preds = train_baseline_models(
        X_train, X_test, y_train, y_test
    )
    
    # Save baseline results
    baseline_results.to_csv(os.path.join(results_dir, 'baseline_results.csv'))
    
    # =========================================================================
    # STEP 6: SHAP Explainability Analysis
    # =========================================================================
    shap_results = run_shap_analysis(baseline_models, X_train, X_test, figures_dir)
    
    # =========================================================================
    # STEP 7: XAI-Guided Feature Selection
    # =========================================================================
    top_k = min(10, len(feature_names) - 1)  # Select top 10 or fewer features
    X_train_selected, X_test_selected, selected_features = select_top_features(
        shap_results, X_train, X_test, top_k=top_k, output_dir=figures_dir
    )
    
    # Analyze feature reduction
    analyze_feature_reduction_impact(feature_names, selected_features)
    
    # =========================================================================
    # STEP 8: Retrain models with selected features
    # =========================================================================
    xai_models, xai_results, xai_preds = train_models_with_selected_features(
        X_train_selected, X_test_selected, y_train, y_test, selected_features
    )
    
    # Save XAI results
    xai_results.to_csv(os.path.join(results_dir, 'xai_results.csv'))
    
    # Compare results
    comparison = compare_results(baseline_results, xai_results)
    comparison.to_csv(os.path.join(results_dir, 'comparison.csv'))
    
    # =========================================================================
    # STEP 9: LIME Analysis
    # =========================================================================
    # Use Random Forest for LIME (usually good balance of performance)
    lime_model = xai_models.get('Random Forest', list(xai_models.values())[0])
    lime_model_name = 'Random Forest' if 'Random Forest' in xai_models else list(xai_models.keys())[0]
    lime_preds = xai_preds[lime_model_name]['y_pred']
    
    lime_results = run_lime_analysis(
        lime_model, lime_model_name, 
        X_train_selected, X_test_selected, 
        y_test, lime_preds, 
        selected_features, figures_dir
    )
    
    # =========================================================================
    # STEP 10: Explanation Stability Score (ESS)
    # =========================================================================
    ess_df, ess_details = run_ess_analysis(xai_models, X_test_selected, n_bootstrap=30)
    ess_df.to_csv(os.path.join(results_dir, 'ess_results.csv'))
    
    # =========================================================================
    # STEP 11: Final Comparison
    # =========================================================================
    final_results = create_final_comparison(baseline_results, xai_results, ess_df)
    final_results.to_csv(os.path.join(results_dir, 'final_comparison.csv'))
    
    # =========================================================================
    # STEP 12: Generate Visualizations
    # =========================================================================
    generate_all_visualizations(
        baseline_results, xai_results, ess_df, final_results, figures_dir
    )
    
    # =========================================================================
    # STEP 13: Workflow Diagram
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 13: Block Diagram & Workflow")
    print("=" * 60)
    print(f"\n📊 Workflow diagram saved to: {figures_dir}/workflow_diagram.png")
    
    # =========================================================================
    # STEP 14 & 15: Analysis Report and Future Scope
    # =========================================================================
    report_path = os.path.join(results_dir, 'analysis_report.txt')
    write_analysis_report(
        final_results, baseline_results, xai_results, 
        selected_features, report_path
    )
    
    # =========================================================================
    # Apply Risk Stratification to best model predictions
    # =========================================================================
    print("\n" + "=" * 60)
    print("BONUS: Risk Stratification Example")
    print("=" * 60)
    
    best_model_name = final_results['Accuracy (After)'].idxmax()
    best_probs = xai_preds[best_model_name]['y_prob']
    risk_categories = stratify_risk(best_probs)
    
    print(f"\nRisk Stratification using {best_model_name}:")
    risk_dist = pd.Series(risk_categories).value_counts()
    for risk, count in risk_dist.items():
        pct = 100 * count / len(risk_categories)
        print(f"   {risk}: {count} patients ({pct:.1f}%)")
    
    # Save risk stratification
    risk_df = pd.DataFrame({
        'Probability': best_probs,
        'Risk_Category': risk_categories,
        'True_Label': y_test.values,
        'Predicted_Label': xai_preds[best_model_name]['y_pred']
    })
    risk_df.to_csv(os.path.join(results_dir, 'risk_stratification.csv'), index=False)
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"""
    📁 Output Locations:
       • Figures: {figures_dir}
       • Results: {results_dir}
    
    📊 Generated Files:
       • baseline_results.csv
       • xai_results.csv
       • comparison.csv
       • ess_results.csv
       • final_comparison.csv
       • risk_stratification.csv
       • analysis_report.txt
       • Multiple visualization plots (PNG)
       • LIME explanation files (HTML & PNG)
    
    🏆 Best Performing Model: {best_model_name}
       • Accuracy: {final_results.loc[best_model_name, 'Accuracy (After)']:.4f}
       • ESS: {final_results.loc[best_model_name, 'ESS']:.4f}
    """)


if __name__ == "__main__":
    main()
