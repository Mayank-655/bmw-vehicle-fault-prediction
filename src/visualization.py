"""
Data Visualization Module

This module provides visualization utilities for exploring vehicle sensor data
and model results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


class DataVisualizer:
    """Visualization utilities for vehicle sensor data."""
    
    def __init__(self):
        """Initialize the visualizer."""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
    def plot_sensor_distributions(self, df, save_path=None):
        """
        Plot distributions of sensor readings.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Vehicle sensor data
        save_path : str, optional
            Path to save the figure
        """
        sensor_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                      'battery_voltage', 'battery_health', 'brake_pressure',
                      'transmission_temperature', 'vehicle_speed']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(sensor_cols):
            if col in df.columns:
                axes[i].hist(df[col], bins=50, edgecolor='black', alpha=0.7)
                axes[i].set_title(f'{col.replace("_", " ").title()}', fontweight='bold')
                axes[i].set_xlabel('Value')
                axes[i].set_ylabel('Frequency')
                axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Sensor Data Distributions', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_fault_distribution(self, df, save_path=None):
        """
        Plot distribution of fault types.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Vehicle sensor data with fault_type column
        save_path : str, optional
            Path to save the figure
        """
        fault_counts = df['fault_type'].value_counts()
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(fault_counts.index, fault_counts.values, 
                      color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'])
        plt.xlabel('Fault Type', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Distribution of Fault Types', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_sensor_correlations(self, df, save_path=None):
        """
        Plot correlation matrix of sensor readings.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Vehicle sensor data
        save_path : str, optional
            Path to save the figure
        """
        sensor_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                      'battery_voltage', 'battery_health', 'brake_pressure',
                      'transmission_temperature', 'vehicle_speed']
        
        available_cols = [col for col in sensor_cols if col in df.columns]
        corr_matrix = df[available_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Sensor Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_time_series(self, df, vehicle_id=None, save_path=None):
        """
        Plot time series of sensor readings for a vehicle.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Vehicle sensor data with timestamp
        vehicle_id : str, optional
            Specific vehicle ID to plot. If None, plots first vehicle.
        save_path : str, optional
            Path to save the figure
        """
        if vehicle_id is None:
            vehicle_id = df['vehicle_id'].iloc[0]
        
        vehicle_data = df[df['vehicle_id'] == vehicle_id].copy()
        vehicle_data = vehicle_data.sort_values('timestamp')
        
        sensor_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                      'battery_voltage', 'battery_health']
        
        fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(15, 12))
        
        for i, col in enumerate(sensor_cols):
            if col in vehicle_data.columns:
                axes[i].plot(vehicle_data['timestamp'], vehicle_data[col], 
                           linewidth=2, marker='o', markersize=3)
                axes[i].set_title(f'{col.replace("_", " ").title()} - {vehicle_id}', 
                                fontweight='bold')
                axes[i].set_xlabel('Timestamp')
                axes[i].set_ylabel('Value')
                axes[i].grid(True, alpha=0.3)
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'Time Series Sensor Data - {vehicle_id}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_fault_by_sensor(self, df, save_path=None):
        """
        Plot sensor readings grouped by fault type.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Vehicle sensor data with fault_type column
        save_path : str, optional
            Path to save the figure
        """
        sensor_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                      'battery_voltage', 'battery_health']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(sensor_cols):
            if col in df.columns:
                sns.boxplot(data=df, x='fault_type', y=col, ax=axes[i])
                axes[i].set_title(f'{col.replace("_", " ").title()} by Fault Type', 
                                fontweight='bold')
                axes[i].set_xlabel('Fault Type')
                axes[i].set_ylabel('Value')
                axes[i].tick_params(axis='x', rotation=45)
        
        # Remove empty subplot
        if len(sensor_cols) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.suptitle('Sensor Readings by Fault Type', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

