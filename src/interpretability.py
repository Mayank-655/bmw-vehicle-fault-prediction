"""
Model Interpretability Module

This module provides SHAP (SHapley Additive exPlanations) values
for model interpretability and feature importance visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import sys

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not installed. Install with: pip install shap")


class ModelInterpreter:
    """Provides model interpretability using SHAP values."""
    
    def __init__(self, model, preprocessor_path='data/models/preprocessor.pkl'):
        """
        Initialize the interpreter.
        
        Parameters:
        -----------
        model : sklearn/xgboost model
            Trained model to interpret
        preprocessor_path : str
            Path to preprocessor file
        """
        self.model = model
        self.preprocessor = None
        self.explainer = None
        
        if os.path.exists(preprocessor_path):
            preprocessor_data = joblib.load(preprocessor_path)
            self.preprocessor = preprocessor_data
            self.feature_names = preprocessor_data.get('feature_columns', [])
        else:
            self.feature_names = None
    
    def create_shap_explainer(self, X_sample, model_type='tree'):
        """
        Create SHAP explainer for the model.
        
        Parameters:
        -----------
        X_sample : np.array
            Sample data for explainer
        model_type : str
            Type of model ('tree', 'linear', 'kernel')
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not installed. Install with: pip install shap")
        
        if model_type == 'tree':
            self.explainer = shap.TreeExplainer(self.model)
        elif model_type == 'linear':
            self.explainer = shap.LinearExplainer(self.model, X_sample)
        else:
            self.explainer = shap.KernelExplainer(self.model.predict_proba, X_sample)
        
        return self.explainer
    
    def explain_prediction(self, X_instance, plot=True):
        """
        Explain a single prediction.
        
        Parameters:
        -----------
        X_instance : np.array
            Single instance to explain
        plot : bool
            Whether to plot the explanation
        
        Returns:
        --------
        shap_values : np.array
            SHAP values for the instance
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_shap_explainer first.")
        
        shap_values = self.explainer.shap_values(X_instance)
        
        if plot:
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification
            
            plt.figure(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=self.explainer.expected_value,
                    data=X_instance[0],
                    feature_names=self.feature_names
                )
            )
            plt.tight_layout()
            plt.show()
        
        return shap_values
    
    def plot_feature_importance(self, X_sample, max_display=20, save_path=None):
        """
        Plot SHAP feature importance.
        
        Parameters:
        -----------
        X_sample : np.array
            Sample data
        max_display : int
            Maximum number of features to display
        save_path : str, optional
            Path to save the plot
        """
        if self.explainer is None:
            self.create_shap_explainer(X_sample)
        
        shap_values = self.explainer.shap_values(X_sample)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # For binary classification
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_summary_bar(self, X_sample, max_display=20, save_path=None):
        """
        Plot SHAP summary bar chart.
        
        Parameters:
        -----------
        X_sample : np.array
            Sample data
        max_display : int
            Maximum number of features to display
        save_path : str, optional
            Path to save the plot
        """
        if self.explainer is None:
            self.create_shap_explainer(X_sample)
        
        shap_values = self.explainer.shap_values(X_sample)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        plt.figure(figsize=(10, 8))
        shap.plots.bar(
            shap.Explanation(
                values=shap_values,
                base_values=self.explainer.expected_value,
                data=X_sample,
                feature_names=self.feature_names
            ),
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def get_feature_importance_df(self, X_sample):
        """
        Get feature importance as DataFrame.
        
        Parameters:
        -----------
        X_sample : np.array
            Sample data
        
        Returns:
        --------
        pd.DataFrame
            Feature importance DataFrame
        """
        if self.explainer is None:
            self.create_shap_explainer(X_sample)
        
        shap_values = self.explainer.shap_values(X_sample)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Calculate mean absolute SHAP values
        importance = np.abs(shap_values).mean(axis=0)
        
        df = pd.DataFrame({
            'feature': self.feature_names or [f'feature_{i}' for i in range(len(importance))],
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df


def main():
    """Example usage."""
    if not SHAP_AVAILABLE:
        print("Please install SHAP: pip install shap")
        return
    
    # Load model and data
    model = joblib.load('data/models/xgboost_model.pkl')
    X_test = np.load('data/processed/X_test.npy')
    
    # Create interpreter
    interpreter = ModelInterpreter(model)
    
    # Create explainer
    interpreter.create_shap_explainer(X_test[:100])
    
    # Plot feature importance
    interpreter.plot_feature_importance(X_test[:100])
    
    # Explain single prediction
    interpreter.explain_prediction(X_test[0:1])


if __name__ == "__main__":
    main()

