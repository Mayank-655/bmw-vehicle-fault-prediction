"""
Real Data Loader Module for BMW Vehicle Data

This module loads real automotive data from:
1. BMW Open Data Platform API
2. AI4I 2020 Predictive Maintenance Dataset (UCI)
3. Other public automotive datasets
"""

import pandas as pd
import numpy as np
import requests
import os
import urllib.request
import zipfile
from pathlib import Path
import argparse


class RealDataLoader:
    """Load real automotive data from various sources."""
    
    def __init__(self):
        """Initialize the data loader."""
        self.ai4i_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_ai4i_dataset(self, output_path=None):
        """
        Load AI4I 2020 Predictive Maintenance Dataset from UCI.
        
        This dataset contains real-world predictive maintenance data:
        - 10,000 data points
        - Temperature, rotational speed, torque, tool wear
        - Machine failure types (TWF, HDF, PWF, OSF, RNF)
        
        Parameters:
        -----------
        output_path : str, optional
            Path to save the downloaded dataset
        
        Returns:
        --------
        pd.DataFrame
            Loaded dataset
        """
        if output_path is None:
            output_path = self.data_dir / "ai4i_data.csv"
        
        print("Downloading AI4I 2020 Predictive Maintenance Dataset from UCI...")
        print(f"Source: {self.ai4i_url}")
        
        try:
            # Download the dataset
            urllib.request.urlretrieve(self.ai4i_url, output_path)
            print(f"Dataset downloaded successfully to {output_path}")
            
            # Load and display info
            df = pd.read_csv(output_path)
            print(f"\nDataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
            print(f"\nColumns: {list(df.columns)}")
            print(f"\nFirst few rows:")
            print(df.head())
            
            print(f"\nDataset statistics:")
            print(df.describe())
            
            # Check for machine failure types
            if 'Machine failure' in df.columns:
                print(f"\nMachine failure distribution:")
                print(df['Machine failure'].value_counts())
            
            return df
            
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("\nTrying alternative method...")
            # Alternative: try reading directly
            try:
                df = pd.read_csv(self.ai4i_url)
                df.to_csv(output_path, index=False)
                print(f"Dataset loaded and saved to {output_path}")
                return df
            except Exception as e2:
                print(f"Error: {e2}")
                raise
    
    def load_bmw_api_data(self, api_endpoint=None, output_path=None):
        """
        Load data from BMW Open Data Platform API.
        
        BMW Open Data Platform provides access to:
        - Vehicle repair and maintenance records
        - Technical configuration data
        - Vehicle telemetry (if available)
        
        Parameters:
        -----------
        api_endpoint : str, optional
            Custom API endpoint URL
        output_path : str, optional
            Path to save the fetched data
        
        Returns:
        --------
        pd.DataFrame
            Fetched data from BMW API
        """
        if output_path is None:
            output_path = self.data_dir / "bmw_api_data.csv"
        
        # Default BMW Open Data Platform endpoints
        default_endpoints = {
            'repair_maintenance': 'https://bmw-cardata.bmwgroup.com/thirdparty/public/repair-and-maintenance',
            'technical_config': 'https://bmw-cardata.bmwgroup.com/thirdparty/public/technical-configuration'
        }
        
        print("Attempting to fetch data from BMW Open Data Platform...")
        print("Note: API access may require authentication or registration.")
        
        # Try to fetch from API
        if api_endpoint:
            endpoints_to_try = [api_endpoint]
        else:
            endpoints_to_try = list(default_endpoints.values())
        
        for endpoint in endpoints_to_try:
            try:
                print(f"\nTrying endpoint: {endpoint}")
                response = requests.get(endpoint, timeout=10)
                
                if response.status_code == 200:
                    # Try to parse as JSON
                    try:
                        data = response.json()
                        df = pd.json_normalize(data)
                        df.to_csv(output_path, index=False)
                        print(f"Data fetched and saved to {output_path}")
                        return df
                    except:
                        # Try as CSV
                        df = pd.read_csv(endpoint)
                        df.to_csv(output_path, index=False)
                        print(f"Data fetched and saved to {output_path}")
                        return df
                else:
                    print(f"API returned status code: {response.status_code}")
                    
            except requests.exceptions.RequestException as e:
                print(f"Error connecting to {endpoint}: {e}")
                continue
        
        print("\n⚠️  Could not fetch data from BMW API.")
        print("This may require:")
        print("  1. API authentication/registration")
        print("  2. API key or access token")
        print("  3. Different endpoint URL")
        print("\nFalling back to AI4I dataset...")
        return self.load_ai4i_dataset()
    
    def transform_ai4i_to_vehicle_format(self, df):
        """
        Transform AI4I dataset to vehicle sensor format.
        
        Maps industrial machine data to vehicle sensor equivalents:
        - Air temperature → Engine temperature
        - Process temperature → Transmission temperature
        - Rotational speed → Engine RPM
        - Torque → Engine torque
        - Tool wear → Component wear
        - Machine failure → Fault type
        
        Parameters:
        -----------
        df : pd.DataFrame
            AI4I dataset
        
        Returns:
        --------
        pd.DataFrame
            Transformed vehicle sensor data
        """
        print("\nTransforming AI4I data to vehicle sensor format...")
        
        # Create vehicle IDs
        df['vehicle_id'] = df.index.map(lambda x: f"BMW_{str(x+1).zfill(6)}")
        
        # Map columns to vehicle sensor names
        column_mapping = {
            'Air temperature [K]': 'engine_temperature',
            'Process temperature [K]': 'transmission_temperature',
            'Rotational speed [rpm]': 'engine_rpm',
            'Torque [Nm]': 'engine_torque',
            'Tool wear [min]': 'component_wear'
        }
        
        # Rename columns
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df[new_col] = df[old_col]
        
        # Convert temperatures from Kelvin to Celsius
        if 'engine_temperature' in df.columns:
            df['engine_temperature'] = df['engine_temperature'] - 273.15
        if 'transmission_temperature' in df.columns:
            df['transmission_temperature'] = df['transmission_temperature'] - 273.15
        
        # Create fault types from machine failure
        if 'Machine failure' in df.columns:
            df['fault_type'] = 'no_fault'
            df.loc[df['Machine failure'] == 1, 'fault_type'] = 'machine_fault'
            
            # Map specific failure types if available
            if 'TWF' in df.columns:
                df.loc[df['TWF'] == 1, 'fault_type'] = 'tool_wear_fault'
            if 'HDF' in df.columns:
                df.loc[df['HDF'] == 1, 'fault_type'] = 'heat_dissipation_fault'
            if 'PWF' in df.columns:
                df.loc[df['PWF'] == 1, 'fault_type'] = 'power_fault'
            if 'OSF' in df.columns:
                df.loc[df['OSF'] == 1, 'fault_type'] = 'overstrain_fault'
            if 'RNF' in df.columns:
                df.loc[df['RNF'] == 1, 'fault_type'] = 'random_fault'
        else:
            df['fault_type'] = 'no_fault'
        
        # Add synthetic but realistic vehicle sensor columns
        # Based on correlations with existing data
        if 'engine_rpm' in df.columns:
            # Oil pressure correlates with RPM
            df['oil_pressure'] = 2.0 + (df['engine_rpm'] / 1000) * 0.5 + np.random.normal(0, 0.2, len(df))
            df['oil_pressure'] = np.clip(df['oil_pressure'], 0, 10)
            
            # Battery voltage (relatively stable)
            df['battery_voltage'] = 12.0 + np.random.normal(0, 0.3, len(df))
            df['battery_voltage'] = np.clip(df['battery_voltage'], 10, 14)
            
            # Battery health (decreases with component wear)
            if 'component_wear' in df.columns:
                df['battery_health'] = 100 - (df['component_wear'] / df['component_wear'].max()) * 20
                df['battery_health'] = np.clip(df['battery_health'], 0, 100)
            else:
                df['battery_health'] = 85 + np.random.normal(0, 5, len(df))
            
            # Brake pressure (correlates with torque)
            if 'engine_torque' in df.columns:
                df['brake_pressure'] = 30 + (df['engine_torque'] / 50) + np.random.normal(0, 3, len(df))
            else:
                df['brake_pressure'] = 50 + np.random.normal(0, 5, len(df))
            df['brake_pressure'] = np.clip(df['brake_pressure'], 0, 100)
            
            # Vehicle speed (correlates with RPM)
            df['vehicle_speed'] = (df['engine_rpm'] / 30) + np.random.normal(0, 5, len(df))
            df['vehicle_speed'] = np.clip(df['vehicle_speed'], 0, 200)
            
            # Acceleration
            df['acceleration'] = np.random.normal(0, 0.5, len(df))
        
        # Add timestamp (simulate time series)
        df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(df), freq='2H')
        
        # Select and reorder columns
        vehicle_columns = [
            'vehicle_id', 'timestamp',
            'engine_temperature', 'engine_rpm', 'oil_pressure',
            'battery_voltage', 'battery_health',
            'brake_pressure', 'transmission_temperature',
            'vehicle_speed', 'acceleration',
            'fault_type'
        ]
        
        # Keep only columns that exist
        available_columns = [col for col in vehicle_columns if col in df.columns]
        df_vehicle = df[available_columns].copy()
        
        print(f"Transformed dataset: {df_vehicle.shape[0]:,} rows, {df_vehicle.shape[1]} columns")
        print(f"\nFault distribution:")
        print(df_vehicle['fault_type'].value_counts())
        
        return df_vehicle


def main():
    """Command-line interface for data loading."""
    parser = argparse.ArgumentParser(
        description='Load real automotive data for BMW fault prediction'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['ai4i', 'bmw_api', 'both'],
        default='ai4i',
        help='Dataset to load: ai4i, bmw_api, or both (default: ai4i)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file path (default: data/raw/[dataset]_data.csv)'
    )
    parser.add_argument(
        '--transform',
        action='store_true',
        help='Transform AI4I data to vehicle sensor format'
    )
    parser.add_argument(
        '--api-endpoint',
        type=str,
        default=None,
        help='Custom BMW API endpoint URL'
    )
    
    args = parser.parse_args()
    
    loader = RealDataLoader()
    
    if args.dataset in ['ai4i', 'both']:
        output_path = args.output or 'data/raw/ai4i_data.csv'
        df = loader.load_ai4i_dataset(output_path)
        
        if args.transform:
            df_transformed = loader.transform_ai4i_to_vehicle_format(df)
            transformed_path = output_path.replace('.csv', '_vehicle_format.csv')
            df_transformed.to_csv(transformed_path, index=False)
            print(f"\n✅ Transformed data saved to {transformed_path}")
    
    if args.dataset in ['bmw_api', 'both']:
        output_path = args.output or 'data/raw/bmw_api_data.csv'
        df = loader.load_bmw_api_data(args.api_endpoint, output_path)
    
    print("\n✅ Data loading complete!")


if __name__ == "__main__":
    main()

