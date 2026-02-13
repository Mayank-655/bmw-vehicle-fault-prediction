"""
Example client code for BMW Vehicle Fault Prediction API

This script demonstrates how to use the API for fault prediction.
"""

import requests
import json
from typing import Dict, Optional


class BMWFaultPredictionClient:
    """Client for BMW Vehicle Fault Prediction API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the API client.
        
        Parameters:
        -----------
        base_url : str
            Base URL of the API server
        """
        self.base_url = base_url.rstrip('/')
    
    def health_check(self) -> Dict:
        """Check API health status."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def predict(
        self,
        engine_temperature: float,
        engine_rpm: float,
        oil_pressure: float,
        battery_voltage: float,
        battery_health: float,
        brake_pressure: float,
        transmission_temperature: float,
        vehicle_speed: float,
        acceleration: float,
        vehicle_id: Optional[str] = None
    ) -> Dict:
        """
        Predict vehicle fault from sensor data.
        
        Parameters:
        -----------
        engine_temperature : float
            Engine temperature in Celsius
        engine_rpm : float
            Engine RPM
        oil_pressure : float
            Oil pressure in bar
        battery_voltage : float
            Battery voltage in volts
        battery_health : float
            Battery health percentage (0-100)
        brake_pressure : float
            Brake pressure in bar
        transmission_temperature : float
            Transmission temperature in Celsius
        vehicle_speed : float
            Vehicle speed in km/h
        acceleration : float
            Acceleration in m/s²
        vehicle_id : str, optional
            Vehicle identifier
        
        Returns:
        --------
        dict
            Prediction result with fault type, probability, and recommendations
        """
        data = {
            "engine_temperature": engine_temperature,
            "engine_rpm": engine_rpm,
            "oil_pressure": oil_pressure,
            "battery_voltage": battery_voltage,
            "battery_health": battery_health,
            "brake_pressure": brake_pressure,
            "transmission_temperature": transmission_temperature,
            "vehicle_speed": vehicle_speed,
            "acceleration": acceleration
        }
        
        if vehicle_id:
            data["vehicle_id"] = vehicle_id
        
        response = requests.post(
            f"{self.base_url}/predict",
            json=data
        )
        response.raise_for_status()
        return response.json()
    
    def predict_batch(self, sensor_readings: list) -> list:
        """
        Predict faults for multiple sensor readings.
        
        Parameters:
        -----------
        sensor_readings : list
            List of sensor data dictionaries
        
        Returns:
        --------
        list
            List of prediction results
        """
        data = {"data": sensor_readings}
        response = requests.post(
            f"{self.base_url}/predict/batch",
            json=data
        )
        response.raise_for_status()
        return response.json()
    
    def predict_from_file(self, file_path: str) -> Dict:
        """
        Predict faults from CSV file.
        
        Parameters:
        -----------
        file_path : str
            Path to CSV file with sensor data
        
        Returns:
        --------
        dict
            Predictions for all rows in the file
        """
        with open(file_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(
                f"{self.base_url}/predict/file",
                files=files
            )
        response.raise_for_status()
        return response.json()


def main():
    """Example usage of the API client."""
    
    # Initialize client
    client = BMWFaultPredictionClient()
    
    # Check API health
    print("Checking API health...")
    health = client.health_check()
    print(f"Status: {health['status']}")
    print(f"Models loaded: {health['models_loaded']}")
    print()
    
    # Single prediction
    print("Making prediction...")
    result = client.predict(
        vehicle_id="BMW_000001",
        engine_temperature=92.5,
        engine_rpm=2100,
        oil_pressure=4.2,
        battery_voltage=12.6,
        battery_health=85,
        brake_pressure=50,
        transmission_temperature=82,
        vehicle_speed=65,
        acceleration=0.2
    )
    
    print("Prediction Result:")
    print(f"  Vehicle ID: {result['vehicle_id']}")
    print(f"  Fault Type: {result['fault_prediction']}")
    print(f"  Probability: {result['fault_probability']:.2%}")
    print(f"  Confidence: {result['confidence']}")
    print(f"  Model Used: {result['model_used']}")
    print()
    print("Recommendations:")
    for rec in result['recommendations']:
        print(f"  - {rec}")
    print()
    
    # Batch prediction example
    print("Making batch predictions...")
    batch_data = [
        {
            "vehicle_id": "BMW_000001",
            "engine_temperature": 92.5,
            "engine_rpm": 2100,
            "oil_pressure": 4.2,
            "battery_voltage": 12.6,
            "battery_health": 85,
            "brake_pressure": 50,
            "transmission_temperature": 82,
            "vehicle_speed": 65,
            "acceleration": 0.2
        },
        {
            "vehicle_id": "BMW_000002",
            "engine_temperature": 105.0,  # High temperature
            "engine_rpm": 3500,
            "oil_pressure": 2.5,  # Low oil pressure
            "battery_voltage": 12.6,
            "battery_health": 85,
            "brake_pressure": 50,
            "transmission_temperature": 95,
            "vehicle_speed": 80,
            "acceleration": 0.5
        }
    ]
    
    batch_results = client.predict_batch(batch_data)
    print(f"Batch predictions completed: {len(batch_results)} results")
    for i, result in enumerate(batch_results):
        print(f"  Vehicle {result['vehicle_id']}: {result['fault_prediction']} "
              f"({result['fault_probability']:.2%})")


if __name__ == "__main__":
    main()

