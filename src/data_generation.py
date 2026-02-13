"""
Data Generation Module for BMW Vehicle Sensor Data

This module generates synthetic vehicle telemetry data that simulates
real-world BMW vehicle sensor readings, including fault patterns.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import argparse
import os


class VehicleDataGenerator:
    """Generate synthetic vehicle sensor data with realistic fault patterns."""
    
    def __init__(self, seed=42):
        """Initialize the data generator with a random seed."""
        np.random.seed(seed)
        self.fault_types = ['no_fault', 'engine_fault', 'battery_fault', 
                           'brake_fault', 'transmission_fault']
        
    def generate_vehicle_data(self, vehicle_id, num_readings=100, 
                             fault_probability=0.15):
        """
        Generate sensor data for a single vehicle.
        
        Parameters:
        -----------
        vehicle_id : str
            Unique vehicle identifier
        num_readings : int
            Number of sensor readings to generate
        fault_probability : float
            Probability of a fault occurring (0-1)
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with sensor readings and fault labels
        """
        # Base timestamp
        base_time = datetime.now() - timedelta(days=30)
        
        # Initialize fault state
        has_fault = np.random.random() < fault_probability
        fault_type = np.random.choice(self.fault_types[1:]) if has_fault else 'no_fault'
        
        data = []
        
        for i in range(num_readings):
            timestamp = base_time + timedelta(hours=i*2)
            
            # Generate base sensor readings (normal operating conditions)
            engine_temp = np.random.normal(90, 5)  # Celsius
            engine_rpm = np.random.normal(2000, 300)
            oil_pressure = np.random.normal(4.5, 0.3)  # bar
            battery_voltage = np.random.normal(12.6, 0.2)  # volts
            battery_health = np.random.normal(85, 5)  # percentage
            brake_pressure = np.random.normal(50, 5)  # bar
            transmission_temp = np.random.normal(80, 5)  # Celsius
            vehicle_speed = np.random.normal(60, 15)  # km/h
            acceleration = np.random.normal(0, 0.5)  # m/s²
            
            # Introduce fault patterns if fault exists
            if has_fault:
                fault_severity = np.random.uniform(0.3, 1.0)
                
                if fault_type == 'engine_fault':
                    # Engine overheating, high RPM, low oil pressure
                    engine_temp += np.random.uniform(10, 30) * fault_severity
                    engine_rpm += np.random.uniform(500, 1500) * fault_severity
                    oil_pressure -= np.random.uniform(1.0, 2.0) * fault_severity
                    
                elif fault_type == 'battery_fault':
                    # Low voltage, poor health
                    battery_voltage -= np.random.uniform(1.0, 3.0) * fault_severity
                    battery_health -= np.random.uniform(20, 40) * fault_severity
                    
                elif fault_type == 'brake_fault':
                    # Low brake pressure
                    brake_pressure -= np.random.uniform(15, 30) * fault_severity
                    
                elif fault_type == 'transmission_fault':
                    # High transmission temperature
                    transmission_temp += np.random.uniform(15, 35) * fault_severity
            
            # Add some noise
            engine_temp += np.random.normal(0, 2)
            engine_rpm = max(0, engine_rpm + np.random.normal(0, 50))
            oil_pressure = max(0, oil_pressure + np.random.normal(0, 0.1))
            battery_voltage += np.random.normal(0, 0.1)
            battery_health = np.clip(battery_health + np.random.normal(0, 2), 0, 100)
            brake_pressure = max(0, brake_pressure + np.random.normal(0, 2))
            transmission_temp += np.random.normal(0, 2)
            vehicle_speed = max(0, vehicle_speed + np.random.normal(0, 3))
            
            data.append({
                'vehicle_id': vehicle_id,
                'timestamp': timestamp,
                'engine_temperature': round(engine_temp, 2),
                'engine_rpm': round(engine_rpm, 0),
                'oil_pressure': round(oil_pressure, 2),
                'battery_voltage': round(battery_voltage, 2),
                'battery_health': round(battery_health, 2),
                'brake_pressure': round(brake_pressure, 2),
                'transmission_temperature': round(transmission_temp, 2),
                'vehicle_speed': round(vehicle_speed, 2),
                'acceleration': round(acceleration, 3),
                'fault_type': fault_type
            })
        
        return pd.DataFrame(data)
    
    def generate_fleet_data(self, num_vehicles=1000, readings_per_vehicle=100,
                           fault_probability=0.15):
        """
        Generate sensor data for an entire fleet of vehicles.
        
        Parameters:
        -----------
        num_vehicles : int
            Number of vehicles in the fleet
        readings_per_vehicle : int
            Number of sensor readings per vehicle
        fault_probability : float
            Probability of a fault occurring per vehicle
        
        Returns:
        --------
        pd.DataFrame
            Combined DataFrame with all vehicle sensor data
        """
        all_data = []
        
        for i in range(num_vehicles):
            vehicle_id = f"BMW_{str(i+1).zfill(6)}"
            vehicle_data = self.generate_vehicle_data(
                vehicle_id, 
                readings_per_vehicle, 
                fault_probability
            )
            all_data.append(vehicle_data)
            
            if (i + 1) % 100 == 0:
                print(f"Generated data for {i + 1}/{num_vehicles} vehicles...")
        
        combined_data = pd.concat(all_data, ignore_index=True)
        return combined_data


def main():
    """Command-line interface for data generation."""
    parser = argparse.ArgumentParser(
        description='Generate synthetic BMW vehicle sensor data'
    )
    parser.add_argument(
        '--num_vehicles',
        type=int,
        default=1000,
        help='Number of vehicles to generate data for (default: 1000)'
    )
    parser.add_argument(
        '--readings_per_vehicle',
        type=int,
        default=100,
        help='Number of sensor readings per vehicle (default: 100)'
    )
    parser.add_argument(
        '--fault_probability',
        type=float,
        default=0.15,
        help='Probability of fault occurrence (default: 0.15)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/raw/vehicle_data.csv',
        help='Output file path (default: data/raw/vehicle_data.csv)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Generate data
    print("Generating synthetic vehicle sensor data...")
    generator = VehicleDataGenerator(seed=args.seed)
    data = generator.generate_fleet_data(
        num_vehicles=args.num_vehicles,
        readings_per_vehicle=args.readings_per_vehicle,
        fault_probability=args.fault_probability
    )
    
    # Save to CSV
    data.to_csv(args.output, index=False)
    print(f"\nData generation complete!")
    print(f"Generated {len(data):,} records for {args.num_vehicles} vehicles")
    print(f"Saved to: {args.output}")
    print(f"\nFault distribution:")
    print(data['fault_type'].value_counts())


if __name__ == "__main__":
    main()

