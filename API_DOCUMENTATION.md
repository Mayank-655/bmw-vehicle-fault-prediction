# API Documentation

## BMW Vehicle Fault Prediction API

RESTful API for real-time vehicle fault prediction using machine learning models.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, the API is open. For production, implement API key authentication.

## Endpoints

### 1. Health Check

**GET** `/health`

Check API health and model status.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": 2,
  "timestamp": "2024-01-15T10:30:00",
  "version": "1.0.0"
}
```

### 2. Single Prediction

**POST** `/predict`

Predict vehicle fault from sensor data.

**Request Body:**
```json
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
}
```

**Response:**
```json
{
  "vehicle_id": "BMW_000001",
  "timestamp": "2024-01-15T10:30:00",
  "fault_prediction": "no_fault",
  "fault_probability": 0.92,
  "confidence": "High",
  "model_used": "xgboost",
  "all_predictions": {
    "random_forest": {
      "fault_type": "no_fault",
      "probability": 0.89,
      "all_probabilities": {
        "no_fault": 0.89,
        "engine_fault": 0.05,
        "battery_fault": 0.03,
        "brake_fault": 0.02,
        "transmission_fault": 0.01
      }
    },
    "xgboost": {
      "fault_type": "no_fault",
      "probability": 0.92,
      "all_probabilities": {...}
    }
  },
  "recommendations": [
    "✅ Vehicle appears to be operating normally",
    "Continue regular maintenance schedule"
  ]
}
```

### 3. Batch Prediction

**POST** `/predict/batch`

Predict faults for multiple sensor readings.

**Request Body:**
```json
{
  "data": [
    {
      "vehicle_id": "BMW_000001",
      "engine_temperature": 92.5,
      "engine_rpm": 2100,
      ...
    },
    {
      "vehicle_id": "BMW_000002",
      "engine_temperature": 105.0,
      "engine_rpm": 3500,
      ...
    }
  ]
}
```

**Response:**
```json
[
  {
    "vehicle_id": "BMW_000001",
    "fault_prediction": "no_fault",
    "fault_probability": 0.92,
    ...
  },
  {
    "vehicle_id": "BMW_000002",
    "fault_prediction": "engine_fault",
    "fault_probability": 0.78,
    ...
  }
]
```

### 4. File Upload Prediction

**POST** `/predict/file`

Upload CSV file with sensor data for batch prediction.

**Request:**
- Content-Type: `multipart/form-data`
- File: CSV file with columns: `engine_temperature`, `engine_rpm`, `oil_pressure`, `battery_voltage`, `battery_health`, `brake_pressure`, `transmission_temperature`, `vehicle_speed`, `acceleration`

**Response:**
```json
{
  "predictions": [
    {
      "row": 0,
      "vehicle_id": "ROW_0",
      "fault_prediction": "no_fault",
      "fault_probability": 0.92,
      "model_used": "xgboost"
    },
    ...
  ],
  "total": 10
}
```

## Fault Types

The API can predict the following fault types:

- `no_fault`: Vehicle operating normally
- `engine_fault`: Engine-related issues
- `battery_fault`: Battery problems
- `brake_fault`: Brake system issues
- `transmission_fault`: Transmission problems
- `tool_wear_fault`: Component wear
- `heat_dissipation_fault`: Cooling system issues
- `power_fault`: Power system problems
- `overstrain_fault`: Overstrain conditions
- `random_fault`: Random failures

## Error Responses

### 400 Bad Request
```json
{
  "detail": "Missing required columns: ['engine_temperature']"
}
```

### 503 Service Unavailable
```json
{
  "detail": "Models not loaded. Please train models first."
}
```

### 500 Internal Server Error
```json
{
  "detail": "Prediction error: ..."
}
```

## Example Usage

### Python

```python
import requests

data = {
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

response = requests.post("http://localhost:8000/predict", json=data)
result = response.json()
print(f"Fault: {result['fault_prediction']}")
print(f"Probability: {result['fault_probability']:.2%}")
```

### cURL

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

### JavaScript

```javascript
const response = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    engine_temperature: 92.5,
    engine_rpm: 2100,
    oil_pressure: 4.2,
    battery_voltage: 12.6,
    battery_health: 85,
    brake_pressure: 50,
    transmission_temperature: 82,
    vehicle_speed: 65,
    acceleration: 0.2
  })
});

const result = await response.json();
console.log(`Fault: ${result.fault_prediction}`);
console.log(`Probability: ${result.fault_probability}`);
```

## Interactive Documentation

Visit `http://localhost:8000/docs` for interactive Swagger documentation.

Visit `http://localhost:8000/redoc` for ReDoc documentation.

## Rate Limiting

Currently unlimited. For production, implement rate limiting:
- 100 requests per minute per IP
- 1000 requests per hour per API key

## Web Dashboard

Visit `http://localhost:8000/` for the interactive web dashboard where you can:
- Input sensor data through a user-friendly form
- View predictions with visualizations
- See recommendations for maintenance

