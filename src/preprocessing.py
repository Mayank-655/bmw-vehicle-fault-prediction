"""
Data Preprocessing and Feature Engineering Module

This module handles data cleaning, feature engineering, and preparation
for machine learning models.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os


class DataPreprocessor:
    """Preprocess vehicle sensor data for machine learning."""
    
    def __init__(self):
        """Initialize the preprocessor."""
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        
    def create_features(self, df):
        """
        Create engineered features from raw sensor data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw sensor data with timestamp and sensor readings
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with additional engineered features
        """
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(['vehicle_id', 'timestamp'])
        
        # Time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Rolling statistics (time-series features)
        sensor_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                      'battery_voltage', 'battery_health', 'brake_pressure',
                      'transmission_temperature', 'vehicle_speed']
        
        for col in sensor_cols:
            # Rolling mean and std (last 5 readings)
            df[f'{col}_rolling_mean_5'] = df.groupby('vehicle_id')[col].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean()
            )
            df[f'{col}_rolling_std_5'] = df.groupby('vehicle_id')[col].transform(
                lambda x: x.rolling(window=5, min_periods=1).std()
            )
            
            # Rate of change
            df[f'{col}_diff'] = df.groupby('vehicle_id')[col].diff()
            
            # Z-score (anomaly indicator)
            df[f'{col}_zscore'] = df.groupby('vehicle_id')[col].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-6)
            )
        
        # Interaction features
        df['engine_stress'] = df['engine_temperature'] * df['engine_rpm'] / 1000
        df['battery_efficiency'] = df['battery_voltage'] * df['battery_health'] / 100
        df['brake_usage'] = df['brake_pressure'] * df['vehicle_speed'] / 100
        
        # Temperature differentials
        df['temp_differential'] = df['engine_temperature'] - df['transmission_temperature']
        
        # Fill NaN values from rolling operations
        df = df.bfill().fillna(0)
        
        return df
    
    def prepare_features(self, df, target_col='fault_type'):
        """
        Prepare features and target for machine learning.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with engineered features
        target_col : str
            Name of the target column
        
        Returns:
        --------
        tuple
            (X, y) where X is features and y is target labels
        """
        # Select feature columns (exclude metadata)
        exclude_cols = ['vehicle_id', 'timestamp', target_col]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        self.feature_columns = feature_cols
        
        return X, y_encoded
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """
        Split data into train, validation, and test sets.
        
        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Features
        y : pd.Series or np.array
            Target labels
        test_size : float
            Proportion of data for test set
        val_size : float
            Proportion of remaining data for validation set
        random_state : int
            Random seed
        
        Returns:
        --------
        tuple
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train, X_val=None, X_test=None, fit=True):
        """
        Scale features using StandardScaler.
        
        Parameters:
        -----------
        X_train : pd.DataFrame or np.array
            Training features
        X_val : pd.DataFrame or np.array, optional
            Validation features
        X_test : pd.DataFrame or np.array, optional
            Test features
        fit : bool
            Whether to fit the scaler on training data
        
        Returns:
        --------
        tuple
            Scaled features (X_train_scaled, X_val_scaled, X_test_scaled)
        """
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            X_train_scaled = self.scaler.transform(X_train)
        
        results = [X_train_scaled]
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            results.append(X_val_scaled)
        else:
            results.append(None)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            results.append(X_test_scaled)
        else:
            results.append(None)
        
        return tuple(results)
    
    def save_preprocessor(self, filepath='data/models/preprocessor.pkl'):
        """Save the preprocessor (scaler and label encoder) to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns
        }, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath='data/models/preprocessor.pkl'):
        """Load the preprocessor from disk."""
        preprocessor = joblib.load(filepath)
        self.scaler = preprocessor['scaler']
        self.label_encoder = preprocessor['label_encoder']
        self.feature_columns = preprocessor['feature_columns']
        print(f"Preprocessor loaded from {filepath}")


def main():
    """Example usage of the preprocessor."""
    # Load raw data (try real data first, fallback to synthetic)
    print("Loading raw data...")
    data_files = [
        'data/raw/ai4i_data_vehicle_format.csv',
        'data/raw/ai4i_data.csv',
        'data/raw/bmw_api_data.csv',
        'data/raw/vehicle_data.csv'
    ]
    
    df = None
    for file_path in data_files:
        if os.path.exists(file_path):
            print(f"Loading data from {file_path}...")
            df = pd.read_csv(file_path)
            break
    
    if df is None:
        raise FileNotFoundError(
            "No data file found. Please run: python src/data_loader.py --dataset ai4i --transform"
        )
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Create features
    print("Creating engineered features...")
    df_features = preprocessor.create_features(df)
    
    # Prepare features and target
    print("Preparing features and target...")
    X, y = preprocessor.prepare_features(df_features)
    
    # Split data
    print("Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    print("Scaling features...")
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(
        X_train, X_val, X_test
    )
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    # Save processed data
    print("Saving processed data...")
    os.makedirs('data/processed', exist_ok=True)
    
    np.save('data/processed/X_train.npy', X_train_scaled)
    np.save('data/processed/X_val.npy', X_val_scaled)
    np.save('data/processed/X_test.npy', X_test_scaled)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/y_val.npy', y_val)
    np.save('data/processed/y_test.npy', y_test)
    
    print("\nPreprocessing complete!")
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Validation set: {X_val_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")


if __name__ == "__main__":
    main()

