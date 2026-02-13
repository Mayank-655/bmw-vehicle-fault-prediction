"""
XGBoost Classifier for Vehicle Fault Prediction

This module implements an XGBoost model for classifying vehicle faults.
XGBoost is particularly effective for handling non-linear relationships
and feature interactions.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import ModelEvaluator


class XGBoostFaultPredictor:
    """XGBoost model for vehicle fault prediction."""
    
    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1, 
                 random_state=42):
        """
        Initialize the XGBoost classifier.
        
        Parameters:
        -----------
        n_estimators : int
            Number of boosting rounds
        max_depth : int
            Maximum tree depth
        learning_rate : float
            Learning rate (eta)
        random_state : int
            Random seed for reproducibility
        """
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
            eval_metric='mlogloss',
            use_label_encoder=False
        )
        self.evaluator = ModelEvaluator()
        
    def train(self, X_train, y_train, X_val=None, y_val=None, use_smote=True):
        """
        Train the XGBoost model.
        
        Parameters:
        -----------
        X_train : np.array
            Training features
        y_train : np.array
            Training labels
        X_val : np.array, optional
            Validation features for early stopping
        y_val : np.array, optional
            Validation labels for early stopping
        use_smote : bool
            Whether to use SMOTE for handling class imbalance
        """
        print("Training XGBoost model...")
        
        if use_smote:
            print("Applying SMOTE for class balancing...")
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Balanced training set: {X_train_balanced.shape}")
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
        
        # Training with optional early stopping
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train_balanced, y_train_balanced,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=20,
                verbose=True
            )
        else:
            self.model.fit(X_train_balanced, y_train_balanced)
        
        print("Training complete!")
        
    def predict(self, X):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        X : np.array
            Features
        
        Returns:
        --------
        np.array
            Predicted labels
        """
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X : np.array
            Features
        
        Returns:
        --------
        np.array
            Prediction probabilities
        """
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test, label_names=None):
        """
        Evaluate the model on test data.
        
        Parameters:
        -----------
        X_test : np.array
            Test features
        y_test : np.array
            Test labels
        label_names : list, optional
            Names of fault classes
        """
        y_pred = self.predict(X_test)
        
        print("\n" + "="*60)
        print("XGBoost Model Evaluation")
        print("="*60)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nAccuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=label_names))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Additional metrics
        self.evaluator.plot_confusion_matrix(y_test, y_pred, label_names,
                                            "XGBoost Confusion Matrix")
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test, y_pred,
                                                          target_names=label_names,
                                                          output_dict=True)
        }
    
    def get_feature_importance(self, feature_names=None, top_n=20, importance_type='gain'):
        """
        Get feature importance scores.
        
        Parameters:
        -----------
        feature_names : list, optional
            Names of features
        top_n : int
            Number of top features to return
        importance_type : str
            Type of importance ('gain', 'weight', 'cover')
        
        Returns:
        --------
        pd.DataFrame
            Feature importance scores
        """
        importances = self.model.get_booster().get_score(importance_type=importance_type)
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        # Convert to DataFrame
        importance_list = []
        for i, name in enumerate(feature_names):
            key = f'f{i}'
            if key in importances:
                importance_list.append({
                    'feature': name,
                    'importance': importances[key]
                })
        
        importance_df = pd.DataFrame(importance_list).sort_values(
            'importance', ascending=False
        )
        
        print(f"\nTop {top_n} Most Important Features ({importance_type}):")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def save_model(self, filepath='data/models/xgboost_model.pkl'):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='data/models/xgboost_model.pkl'):
        """Load a trained model from disk."""
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Train and evaluate XGBoost model."""
    print("="*60)
    print("BMW Vehicle Fault Prediction - XGBoost Model")
    print("="*60)
    
    # Load processed data
    print("\nLoading processed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_val = np.load('data/processed/y_val.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    # Load label names
    import joblib
    preprocessor = joblib.load('data/models/preprocessor.pkl')
    label_names = preprocessor['label_encoder'].classes_
    
    # Initialize and train model
    model = XGBoostFaultPredictor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05
    )
    model.train(X_train, y_train, X_val, y_val, use_smote=True)
    
    # Evaluate on validation set
    print("\n" + "-"*60)
    print("Validation Set Evaluation:")
    print("-"*60)
    model.evaluate(X_val, y_val, label_names)
    
    # Evaluate on test set
    print("\n" + "-"*60)
    print("Test Set Evaluation:")
    print("-"*60)
    model.evaluate(X_test, y_test, label_names)
    
    # Feature importance
    print("\n" + "-"*60)
    print("Feature Importance Analysis:")
    print("-"*60)
    feature_names = preprocessor.get('feature_columns', None)
    model.get_feature_importance(feature_names, top_n=20)
    
    # Save model
    model.save_model()
    
    print("\n" + "="*60)
    print("XGBoost training and evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()

