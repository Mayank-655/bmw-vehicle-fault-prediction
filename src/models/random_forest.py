"""
Random Forest Classifier for Vehicle Fault Prediction

This module implements a Random Forest model for classifying vehicle faults.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import ModelEvaluator


class RandomForestFaultPredictor:
    """Random Forest model for vehicle fault prediction."""
    
    def __init__(self, n_estimators=100, max_depth=20, random_state=42):
        """
        Initialize the Random Forest classifier.
        
        Parameters:
        -----------
        n_estimators : int
            Number of trees in the forest
        max_depth : int
            Maximum depth of trees
        random_state : int
            Random seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        self.evaluator = ModelEvaluator()
        
    def train(self, X_train, y_train, use_smote=True):
        """
        Train the Random Forest model.
        
        Parameters:
        -----------
        X_train : np.array
            Training features
        y_train : np.array
            Training labels
        use_smote : bool
            Whether to use SMOTE for handling class imbalance
        """
        print("Training Random Forest model...")
        
        if use_smote:
            print("Applying SMOTE for class balancing...")
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Balanced training set: {X_train_balanced.shape}")
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
        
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
        print("Random Forest Model Evaluation")
        print("="*60)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nAccuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=label_names))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Additional metrics
        self.evaluator.plot_confusion_matrix(y_test, y_pred, label_names, 
                                            "Random Forest Confusion Matrix")
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test, y_pred, 
                                                          target_names=label_names, 
                                                          output_dict=True)
        }
    
    def get_feature_importance(self, feature_names=None, top_n=20):
        """
        Get feature importance scores.
        
        Parameters:
        -----------
        feature_names : list, optional
            Names of features
        top_n : int
            Number of top features to return
        
        Returns:
        --------
        pd.DataFrame
            Feature importance scores
        """
        importances = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop {top_n} Most Important Features:")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def save_model(self, filepath='data/models/random_forest_model.pkl'):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='data/models/random_forest_model.pkl'):
        """Load a trained model from disk."""
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Train and evaluate Random Forest model."""
    print("="*60)
    print("BMW Vehicle Fault Prediction - Random Forest Model")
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
    model = RandomForestFaultPredictor(n_estimators=200, max_depth=25)
    model.train(X_train, y_train, use_smote=True)
    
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
    print("Random Forest training and evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()

