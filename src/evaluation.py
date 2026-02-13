"""
Model Evaluation and Metrics Module

This module provides comprehensive evaluation metrics and visualization
tools for assessing model performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report, confusion_matrix
)
import os


class ModelEvaluator:
    """Comprehensive model evaluation and visualization."""
    
    def __init__(self):
        """Initialize the evaluator."""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
    def calculate_metrics(self, y_true, y_pred, y_proba=None, average='weighted'):
        """
        Calculate comprehensive classification metrics.
        
        Parameters:
        -----------
        y_true : np.array
            True labels
        y_pred : np.array
            Predicted labels
        y_proba : np.array, optional
            Prediction probabilities
        average : str
            Averaging method for multi-class metrics
        
        Returns:
        --------
        dict
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
        
        if y_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    # Binary classification
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    # Multi-class classification
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average=average
                    )
            except:
                pass
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, label_names=None, 
                            title="Confusion Matrix", save_path=None):
        """
        Plot confusion matrix.
        
        Parameters:
        -----------
        y_true : np.array
            True labels
        y_pred : np.array
            Predicted labels
        label_names : list, optional
            Names of classes
        title : str
            Plot title
        save_path : str, optional
            Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=label_names, yticklabels=label_names)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_proba, label_names=None, 
                      title="ROC Curve", save_path=None):
        """
        Plot ROC curve(s).
        
        Parameters:
        -----------
        y_true : np.array
            True labels
        y_proba : np.array
            Prediction probabilities
        label_names : list, optional
            Names of classes
        title : str
            Plot title
        save_path : str, optional
            Path to save the figure
        """
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(title)
            plt.legend()
            plt.grid(True)
        else:
            # Multi-class classification
            from sklearn.preprocessing import label_binarize
            from itertools import cycle
            
            y_true_bin = label_binarize(y_true, classes=range(n_classes))
            
            plt.figure(figsize=(10, 8))
            colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green'])
            
            for i, color in zip(range(n_classes), colors):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
                label_name = label_names[i] if label_names else f'Class {i}'
                plt.plot(fpr, tpr, color=color, 
                        label=f'{label_name} (AUC = {roc_auc:.2f})')
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(title)
            plt.legend()
            plt.grid(True)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(self, importance_df, top_n=20, 
                               title="Feature Importance", save_path=None):
        """
        Plot feature importance.
        
        Parameters:
        -----------
        importance_df : pd.DataFrame
            DataFrame with 'feature' and 'importance' columns
        top_n : int
            Number of top features to display
        title : str
            Plot title
        save_path : str, optional
            Path to save the figure
        """
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Importance')
        plt.title(title, fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def compare_models(self, results_dict, metric='accuracy', 
                      title="Model Comparison", save_path=None):
        """
        Compare multiple models.
        
        Parameters:
        -----------
        results_dict : dict
            Dictionary with model names as keys and metrics dicts as values
        metric : str
            Metric to compare
        title : str
            Plot title
        save_path : str, optional
            Path to save the figure
        """
        model_names = list(results_dict.keys())
        metric_values = [results_dict[name][metric] for name in model_names]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, metric_values, color=['#3498db', '#e74c3c', '#2ecc71'])
        plt.ylabel(metric.capitalize())
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, y_true, y_pred, y_proba=None, 
                       label_names=None, model_name="Model"):
        """
        Generate comprehensive evaluation report.
        
        Parameters:
        -----------
        y_true : np.array
            True labels
        y_pred : np.array
            Predicted labels
        y_proba : np.array, optional
            Prediction probabilities
        label_names : list, optional
            Names of classes
        model_name : str
            Name of the model
        
        Returns:
        --------
        dict
            Comprehensive evaluation report
        """
        metrics = self.calculate_metrics(y_true, y_pred, y_proba)
        report = classification_report(y_true, y_pred, 
                                     target_names=label_names, 
                                     output_dict=True)
        
        return {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': report,
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }

