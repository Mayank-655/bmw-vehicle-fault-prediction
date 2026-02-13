# Usage Guide: BMW Vehicle Fault Prediction System

## 🎯 Quick Start Guide

### Step 1: Setup Environment

```bash
# Clone repository
git clone https://github.com/yourusername/bmw-vehicle-fault-prediction.git
cd bmw-vehicle-fault-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare Data & Train Models

```bash
# Download real data
python src/data_loader.py --dataset ai4i --transform

# Preprocess data
python src/preprocessing.py

# Train models
python src/models/random_forest.py
python src/models/xgboost_model.py
```

### Step 3: Start API Server

```bash
python start_api.py
```

The API will start at `http://localhost:8000`

## 🌐 Using the Web Dashboard

1. **Open Browser**: Navigate to `http://localhost:8000`
2. **Enter Sensor Data**: Fill in the vehicle sensor readings
3. **Click Predict**: Get instant fault prediction
4. **View Results**: See fault type, probability, and recommendations

## 🔌 Using the API

### Method 1: Python Client

```python
from api.client_example import BMWFaultPredictionClient

# Initialize client
client = BMWFaultPredictionClient(base_url="http://localhost:8000")

# Check health
health = client.health_check()
print(f"Status: {health['status']}")

# Make prediction
result = client.predict(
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

print(f"Fault: {result['fault_prediction']}")
print(f"Probability: {result['fault_probability']:.2%}")
```

### Method 2: Direct HTTP Requests

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "engine_temperature": 92.5,
        "engine_rpm": 2100,
        "oil_pressure": 4.2,
        "battery_voltage": 12.6,
        "battery_health": 85,
        "brake_pressure": 50,
        "transmission_temperature": 82,
        "vehicle_speed": 65,
        "acceleration": 0.2
    }
)

result = response.json()
print(result)
```

### Method 3: cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "engine_temperature": 92.5,
    "engine_rpm": 2100,
    "oil_pressure": 4.2,
    "battery_voltage": 12.6,
    "battery_health": 85,
    "brake_pressure": 50,
    "transmission_temperature": 82,
    "vehicle_speed": 65,
    "acceleration": 0.2
  }'
```

### Method 4: Batch Predictions

```python
# Multiple vehicles at once
batch_data = [
    {
        "vehicle_id": "BMW_000001",
        "engine_temperature": 92.5,
        "engine_rpm": 2100,
        # ... other sensors
    },
    {
        "vehicle_id": "BMW_000002",
        "engine_temperature": 105.0,
        "engine_rpm": 3500,
        # ... other sensors
    }
]

results = client.predict_batch(batch_data)
for result in results:
    print(f"{result['vehicle_id']}: {result['fault_prediction']}")
```

### Method 5: CSV File Upload

```python
# Upload CSV file with sensor data
result = client.predict_from_file("vehicle_data.csv")
print(f"Processed {result['total']} vehicles")
```

## 🐳 Docker Usage

### Build and Run

```bash
# Build image
docker build -t bmw-fault-prediction .

# Run container
docker run -p 8000:8000 bmw-fault-prediction

# Or use Docker Compose
docker-compose up
```

### Access Services

- API: http://localhost:8000
- Dashboard: http://localhost:8000/
- Docs: http://localhost:8000/docs

## 📊 Example Use Cases

### 1. Real-Time Monitoring

```python
import time
from api.client_example import BMWFaultPredictionClient

client = BMWFaultPredictionClient()

while True:
    # Get sensor data from vehicle
    sensor_data = get_vehicle_sensors()  # Your function
    
    # Predict fault
    result = client.predict(**sensor_data)
    
    # Alert if fault detected
    if result['fault_probability'] > 0.7:
        send_alert(result)
    
    time.sleep(60)  # Check every minute
```

### 2. Fleet Analysis

```python
# Analyze entire fleet
vehicles = get_fleet_sensor_data()  # Your function

results = []
for vehicle in vehicles:
    result = client.predict(**vehicle['sensors'])
    results.append({
        'vehicle_id': vehicle['id'],
        'fault': result['fault_prediction'],
        'probability': result['fault_probability']
    })

# Find vehicles needing attention
at_risk = [r for r in results if r['probability'] > 0.6]
print(f"{len(at_risk)} vehicles need attention")
```

### 3. Integration with Vehicle Systems

```python
# Example: Integrate with vehicle telemetry system
class VehicleMonitor:
    def __init__(self):
        self.client = BMWFaultPredictionClient()
    
    def check_vehicle(self, vehicle_id, sensors):
        result = self.client.predict(
            vehicle_id=vehicle_id,
            **sensors
        )
        
        if result['fault_probability'] > 0.7:
            self.schedule_maintenance(vehicle_id, result)
        
        return result
```

## 🔍 API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json
```

### Batch Prediction
```bash
POST /predict/batch
Content-Type: application/json
```

### File Upload
```bash
POST /predict/file
Content-Type: multipart/form-data
```

### Interactive Docs
```bash
GET /docs  # Swagger UI
GET /redoc # ReDoc
```

## 📝 Input Parameters

All sensor readings are required:

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `engine_temperature` | float | 0-150 | Engine temperature (°C) |
| `engine_rpm` | float | 0-8000 | Engine RPM |
| `oil_pressure` | float | 0-10 | Oil pressure (bar) |
| `battery_voltage` | float | 10-14 | Battery voltage (V) |
| `battery_health` | float | 0-100 | Battery health (%) |
| `brake_pressure` | float | 0-100 | Brake pressure (bar) |
| `transmission_temperature` | float | 0-150 | Transmission temp (°C) |
| `vehicle_speed` | float | 0-300 | Vehicle speed (km/h) |
| `acceleration` | float | -5 to 5 | Acceleration (m/s²) |
| `vehicle_id` | string | optional | Vehicle identifier |

## 🎯 Output Format

```json
{
  "vehicle_id": "BMW_000001",
  "timestamp": "2024-01-15T10:30:00",
  "fault_prediction": "no_fault",
  "fault_probability": 0.92,
  "confidence": "High",
  "model_used": "xgboost",
  "all_predictions": {
    "random_forest": {...},
    "xgboost": {...}
  },
  "recommendations": [
    "✅ Vehicle appears to be operating normally",
    "Continue regular maintenance schedule"
  ]
}
```

## 🚨 Troubleshooting

### Models Not Loaded

**Error**: "Models not loaded. Please train models first."

**Solution**:
```bash
python src/models/random_forest.py
python src/models/xgboost_model.py
```

### Port Already in Use

**Error**: "Address already in use"

**Solution**:
```bash
python start_api.py --port 8001
```

### Import Errors

**Error**: Module not found

**Solution**:
```bash
pip install -r requirements.txt
```

## 📚 Additional Resources

- [API Documentation](API_DOCUMENTATION.md)
- [Deployment Guide](deploy/README.md)
- [Problem & Solution Summary](PROBLEM_SOLUTION_SUMMARY.md)

