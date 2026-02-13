"""
LSTM Model for Vehicle Fault Prediction

This module implements an LSTM (Long Short-Term Memory) neural network
for time-series based vehicle fault prediction. LSTM is particularly
effective for capturing temporal dependencies in sensor sequences.
"""

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import ModelEvaluator


class LSTMFaultPredictor:
    """LSTM model for vehicle fault prediction using time-series data."""
    
    def __init__(self, sequence_length=10, n_features=None, n_classes=5,
                 lstm_units=128, dropout_rate=0.3, learning_rate=0.001):
        """
        Initialize the LSTM model.
        
        Parameters:
        -----------
        sequence_length : int
            Length of input sequences
        n_features : int
            Number of input features
        n_classes : int
            Number of fault classes
        lstm_units : int
            Number of LSTM units
        dropout_rate : float
            Dropout rate for regularization
        learning_rate : float
            Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = None
        self.evaluator = ModelEvaluator()
        
        if n_features is not None:
            self._build_model(n_features, n_classes, lstm_units, 
                            dropout_rate, learning_rate)
    
    def _build_model(self, n_features, n_classes, lstm_units, 
                    dropout_rate, learning_rate):
        """Build the LSTM model architecture."""
        self.model = Sequential([
            LSTM(lstm_units, return_sequences=True, 
                 input_shape=(self.sequence_length, n_features)),
            Dropout(dropout_rate),
            BatchNormalization(),
            
            LSTM(lstm_units // 2, return_sequences=False),
            Dropout(dropout_rate),
            BatchNormalization(),
            
            Dense(64, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dense(n_classes, activation='softmax')
        ])
        
        optimizer = Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
    def create_sequences(self, X, y=None):
        """
        Create sequences from time-series data.
        
        Parameters:
        -----------
        X : np.array
            Feature data
        y : np.array, optional
            Target labels
        
        Returns:
        --------
        tuple
            (X_sequences, y_sequences) if y is provided, else X_sequences
        """
        X_sequences = []
        y_sequences = []
        
        # Group by vehicle (assuming data is sorted by vehicle_id and timestamp)
        # For simplicity, we'll create sequences from consecutive rows
        for i in range(len(X) - self.sequence_length + 1):
            X_sequences.append(X[i:i+self.sequence_length])
            if y is not None:
                y_sequences.append(y[i+self.sequence_length-1])  # Use last label
        
        X_sequences = np.array(X_sequences)
        
        if y is not None:
            y_sequences = np.array(y_sequences)
            return X_sequences, y_sequences
        else:
            return X_sequences
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=50, batch_size=64, use_smote=True):
        """
        Train the LSTM model.
        
        Parameters:
        -----------
        X_train : np.array
            Training features
        y_train : np.array
            Training labels
        X_val : np.array, optional
            Validation features
        y_val : np.array, optional
            Validation labels
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        use_smote : bool
            Whether to use SMOTE (applied before sequence creation)
        """
        print("Preparing sequences for LSTM...")
        
        # Apply SMOTE before creating sequences (if needed)
        if use_smote:
            print("Applying SMOTE for class balancing...")
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Balanced training set: {X_train_balanced.shape}")
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
        
        # Reshape for LSTM: need to create sequences
        # For simplicity, reshape to (samples, timesteps, features)
        # We'll use a sliding window approach
        if len(X_train_balanced.shape) == 2:
            # Reshape to create sequences
            n_samples = len(X_train_balanced) // self.sequence_length
            X_train_seq = X_train_balanced[:n_samples * self.sequence_length]
            X_train_seq = X_train_seq.reshape(n_samples, self.sequence_length, -1)
            y_train_seq = y_train_balanced[:n_samples * self.sequence_length:self.sequence_length]
        else:
            X_train_seq = X_train_balanced
            y_train_seq = y_train_balanced
        
        # Build model if not already built
        if self.model is None:
            n_features = X_train_seq.shape[2]
            n_classes = len(np.unique(y_train_seq))
            self._build_model(n_features, n_classes, 128, 0.3, 0.001)
        
        print(f"Training sequences shape: {X_train_seq.shape}")
        print("Training LSTM model...")
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            n_val_samples = len(X_val) // self.sequence_length
            X_val_seq = X_val[:n_val_samples * self.sequence_length]
            X_val_seq = X_val_seq.reshape(n_val_samples, self.sequence_length, -1)
            y_val_seq = y_val[:n_val_samples * self.sequence_length:self.sequence_length]
            validation_data = (X_val_seq, y_val_seq)
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        # Train model
        history = self.model.fit(
            X_train_seq, y_train_seq,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training complete!")
        return history
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        X : np.array
            Features (should be in sequence format)
        
        Returns:
        --------
        np.array
            Predicted labels
        """
        if len(X.shape) == 2:
            # Reshape if needed
            n_samples = len(X) // self.sequence_length
            X_seq = X[:n_samples * self.sequence_length]
            X_seq = X_seq.reshape(n_samples, self.sequence_length, -1)
        else:
            X_seq = X
        
        predictions = self.model.predict(X_seq, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X : np.array
            Features (should be in sequence format)
        
        Returns:
        --------
        np.array
            Prediction probabilities
        """
        if len(X.shape) == 2:
            n_samples = len(X) // self.sequence_length
            X_seq = X[:n_samples * self.sequence_length]
            X_seq = X_seq.reshape(n_samples, self.sequence_length, -1)
        else:
            X_seq = X
        
        return self.model.predict(X_seq, verbose=0)
    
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
        # Prepare test sequences
        n_test_samples = len(X_test) // self.sequence_length
        X_test_seq = X_test[:n_test_samples * self.sequence_length]
        X_test_seq = X_test_seq.reshape(n_test_samples, self.sequence_length, -1)
        y_test_seq = y_test[:n_test_samples * self.sequence_length:self.sequence_length]
        
        y_pred = self.predict(X_test_seq)
        
        print("\n" + "="*60)
        print("LSTM Model Evaluation")
        print("="*60)
        
        accuracy = accuracy_score(y_test_seq, y_pred)
        print(f"\nAccuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test_seq, y_pred, target_names=label_names))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test_seq, y_pred))
        
        # Additional metrics
        self.evaluator.plot_confusion_matrix(y_test_seq, y_pred, label_names,
                                            "LSTM Confusion Matrix")
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test_seq, y_pred,
                                                         target_names=label_names,
                                                         output_dict=True)
        }
    
    def save_model(self, filepath='data/models/lstm_model.h5'):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='data/models/lstm_model.h5'):
        """Load a trained model from disk."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Train and evaluate LSTM model."""
    print("="*60)
    print("BMW Vehicle Fault Prediction - LSTM Model")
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
    model = LSTMFaultPredictor(sequence_length=10)
    history = model.train(X_train, y_train, X_val, y_val, 
                         epochs=30, batch_size=64, use_smote=True)
    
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
    
    # Save model
    model.save_model()
    
    print("\n" + "="*60)
    print("LSTM training and evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()

