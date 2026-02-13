"""
FastAPI Application for BMW Vehicle Fault Prediction

This API allows users to submit vehicle sensor data and receive
fault predictions in real-time.
"""

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import pandas as pd
import joblib
import os
import sys
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import DataPreprocessor
from src.models.random_forest import RandomForestFaultPredictor
from src.models.xgboost_model import XGBoostFaultPredictor

# Initialize FastAPI app
app = FastAPI(
    title="BMW Vehicle Fault Prediction API",
    description="Real-time vehicle fault prediction using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and preprocessor
models = {}
preprocessor = None
label_encoder = None

# Load models on startup
@app.on_event("startup")
async def load_models():
    """Load trained models and preprocessor on startup."""
    global models, preprocessor, label_encoder
    
    try:
        # Load preprocessor
        preprocessor_path = 'data/models/preprocessor.pkl'
        if os.path.exists(preprocessor_path):
            preprocessor_data = joblib.load(preprocessor_path)
            preprocessor = DataPreprocessor()
            preprocessor.scaler = preprocessor_data['scaler']
            preprocessor.label_encoder = preprocessor_data['label_encoder']
            preprocessor.feature_columns = preprocessor_data['feature_columns']
            label_encoder = preprocessor_data['label_encoder']
            print("✅ Preprocessor loaded successfully")
        else:
            print("⚠️  Preprocessor not found. Please train models first.")
        
        # Load Random Forest model
        rf_path = 'data/models/random_forest_model.pkl'
        if os.path.exists(rf_path):
            models['random_forest'] = joblib.load(rf_path)
            print("✅ Random Forest model loaded")
        
        # Load XGBoost model
        xgb_path = 'data/models/xgboost_model.pkl'
        if os.path.exists(xgb_path):
            models['xgboost'] = joblib.load(xgb_path)
            print("✅ XGBoost model loaded")
        
        print(f"✅ Loaded {len(models)} model(s)")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")


# Pydantic models for request/response
class SensorData(BaseModel):
    """Vehicle sensor data input model."""
    vehicle_id: Optional[str] = Field(None, description="Vehicle identifier")
    engine_temperature: float = Field(..., ge=0, le=150, description="Engine temperature in Celsius")
    engine_rpm: float = Field(..., ge=0, le=8000, description="Engine RPM")
    oil_pressure: float = Field(..., ge=0, le=10, description="Oil pressure in bar")
    battery_voltage: float = Field(..., ge=10, le=14, description="Battery voltage in volts")
    battery_health: float = Field(..., ge=0, le=100, description="Battery health percentage")
    brake_pressure: float = Field(..., ge=0, le=100, description="Brake pressure in bar")
    transmission_temperature: float = Field(..., ge=0, le=150, description="Transmission temperature in Celsius")
    vehicle_speed: float = Field(..., ge=0, le=300, description="Vehicle speed in km/h")
    acceleration: float = Field(..., ge=-5, le=5, description="Acceleration in m/s²")
    timestamp: Optional[str] = Field(None, description="Timestamp (ISO format)")
    
    class Config:
        schema_extra = {
            "example": {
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
        }


class BatchSensorData(BaseModel):
    """Batch vehicle sensor data input model."""
    data: List[SensorData] = Field(..., description="List of sensor readings")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    vehicle_id: Optional[str]
    timestamp: str
    fault_prediction: str
    fault_probability: float
    confidence: str
    model_used: str
    all_predictions: dict
    recommendations: List[str]


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    models_loaded: int
    timestamp: str
    version: str


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - serves web dashboard."""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    else:
        # Fallback to API info if dashboard not found
        html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>BMW Vehicle Fault Prediction API</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
            h1 { color: #1a1a1a; }
            .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .method { color: #0066cc; font-weight: bold; }
            code { background: #e8e8e8; padding: 2px 6px; border-radius: 3px; }
            a { color: #0066cc; text-decoration: none; }
            a:hover { text-decoration: underline; }
        </style>
    </head>
    <body>
        <h1>🚗 BMW Vehicle Fault Prediction API</h1>
        <p>Real-time vehicle fault prediction using machine learning models.</p>
        
        <h2>Available Endpoints:</h2>
        <div class="endpoint">
            <span class="method">GET</span> <code>/</code> - API information (this page)
        </div>
        <div class="endpoint">
            <span class="method">GET</span> <code>/health</code> - Health check
        </div>
        <div class="endpoint">
            <span class="method">POST</span> <code>/predict</code> - Single prediction
        </div>
        <div class="endpoint">
            <span class="method">POST</span> <code>/predict/batch</code> - Batch predictions
        </div>
        <div class="endpoint">
            <span class="method">GET</span> <code>/docs</code> - Interactive API documentation
        </div>
        
        <h2>Quick Start:</h2>
        <p>Visit <a href="/docs">/docs</a> for interactive API documentation and testing.</p>
        
        <h2>Example Request:</h2>
        <pre style="background: #f5f5f5; padding: 15px; border-radius: 5px;">
POST /predict
{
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
        </pre>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if len(models) > 0 else "models_not_loaded",
        models_loaded=len(models),
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


def prepare_single_prediction(sensor_data: SensorData) -> np.ndarray:
    """Prepare single sensor reading for prediction."""
    # Create DataFrame with single row
    df = pd.DataFrame([{
        'vehicle_id': sensor_data.vehicle_id or 'API_VEHICLE',
        'timestamp': pd.to_datetime(sensor_data.timestamp or datetime.now()),
        'engine_temperature': sensor_data.engine_temperature,
        'engine_rpm': sensor_data.engine_rpm,
        'oil_pressure': sensor_data.oil_pressure,
        'battery_voltage': sensor_data.battery_voltage,
        'battery_health': sensor_data.battery_health,
        'brake_pressure': sensor_data.brake_pressure,
        'transmission_temperature': sensor_data.transmission_temperature,
        'vehicle_speed': sensor_data.vehicle_speed,
        'acceleration': sensor_data.acceleration,
        'fault_type': 'no_fault'  # Placeholder
    }])
    
    # Create features
    preprocessor_temp = DataPreprocessor()
    df_features = preprocessor_temp.create_features(df)
    
    # Prepare features
    X, _ = preprocessor_temp.prepare_features(df_features)
    
    # Scale features
    X_scaled = preprocessor.scaler.transform(X)
    
    return X_scaled


def get_recommendations(fault_type: str, probability: float) -> List[str]:
    """Get maintenance recommendations based on fault prediction."""
    recommendations = []
    
    if probability < 0.3:
        recommendations.append("✅ Vehicle appears to be operating normally")
        recommendations.append("Continue regular maintenance schedule")
    elif probability < 0.6:
        recommendations.append("⚠️  Monitor vehicle closely")
        recommendations.append("Schedule preventive maintenance soon")
    else:
        recommendations.append("🔴 Immediate attention recommended")
        recommendations.append("Schedule diagnostic inspection")
    
    fault_specific = {
        'engine_fault': [
            "Check engine coolant levels",
            "Inspect engine oil quality",
            "Monitor engine temperature closely"
        ],
        'battery_fault': [
            "Test battery voltage and charging system",
            "Inspect battery terminals for corrosion",
            "Consider battery replacement if health < 50%"
        ],
        'brake_fault': [
            "Inspect brake pads and rotors",
            "Check brake fluid levels",
            "Test brake system pressure"
        ],
        'transmission_fault': [
            "Check transmission fluid levels",
            "Inspect for leaks",
            "Monitor transmission temperature"
        ]
    }
    
    if fault_type in fault_specific:
        recommendations.extend(fault_specific[fault_type])
    
    return recommendations


@app.post("/predict", response_model=PredictionResponse)
async def predict_fault(sensor_data: SensorData):
    """
    Predict vehicle fault from sensor data.
    
    Submit vehicle sensor readings and receive fault prediction with probability.
    """
    if len(models) == 0:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please train models first."
        )
    
    try:
        # Prepare data
        X_scaled = prepare_single_prediction(sensor_data)
        
        # Get predictions from all models
        all_predictions = {}
        best_model = None
        best_prob = 0
        
        for model_name, model in models.items():
            pred = model.predict(X_scaled)[0]
            proba = model.predict_proba(X_scaled)[0]
            max_prob = np.max(proba)
            
            fault_label = label_encoder.inverse_transform([pred])[0]
            
            all_predictions[model_name] = {
                "fault_type": fault_label,
                "probability": float(max_prob),
                "all_probabilities": {label_encoder.classes_[i]: float(proba[i]) 
                                     for i in range(len(proba))}
            }
            
            if max_prob > best_prob:
                best_prob = max_prob
                best_model = model_name
        
        # Get best prediction
        best_pred = all_predictions[best_model]
        fault_type = best_pred["fault_type"]
        probability = best_pred["probability"]
        
        # Determine confidence level
        if probability >= 0.8:
            confidence = "High"
        elif probability >= 0.6:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Get recommendations
        recommendations = get_recommendations(fault_type, probability)
        
        return PredictionResponse(
            vehicle_id=sensor_data.vehicle_id,
            timestamp=datetime.now().isoformat(),
            fault_prediction=fault_type,
            fault_probability=probability,
            confidence=confidence,
            model_used=best_model,
            all_predictions=all_predictions,
            recommendations=recommendations
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(batch_data: BatchSensorData):
    """
    Predict faults for multiple vehicle sensor readings.
    
    Submit multiple sensor readings and receive predictions for each.
    """
    if len(models) == 0:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please train models first."
        )
    
    try:
        predictions = []
        
        for sensor_data in batch_data.data:
            # Prepare data
            X_scaled = prepare_single_prediction(sensor_data)
            
            # Get predictions
            all_predictions = {}
            best_model = None
            best_prob = 0
            
            for model_name, model in models.items():
                pred = model.predict(X_scaled)[0]
                proba = model.predict_proba(X_scaled)[0]
                max_prob = np.max(proba)
                
                fault_label = label_encoder.inverse_transform([pred])[0]
                
                all_predictions[model_name] = {
                    "fault_type": fault_label,
                    "probability": float(max_prob),
                    "all_probabilities": {label_encoder.classes_[i]: float(proba[i]) 
                                         for i in range(len(proba))}
                }
                
                if max_prob > best_prob:
                    best_prob = max_prob
                    best_model = model_name
            
            best_pred = all_predictions[best_model]
            fault_type = best_pred["fault_type"]
            probability = best_pred["probability"]
            
            confidence = "High" if probability >= 0.8 else "Medium" if probability >= 0.6 else "Low"
            recommendations = get_recommendations(fault_type, probability)
            
            predictions.append(PredictionResponse(
                vehicle_id=sensor_data.vehicle_id,
                timestamp=datetime.now().isoformat(),
                fault_prediction=fault_type,
                fault_probability=probability,
                confidence=confidence,
                model_used=best_model,
                all_predictions=all_predictions,
                recommendations=recommendations
            ))
        
        return predictions
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.post("/predict/file")
async def predict_from_file(file: UploadFile = File(...)):
    """
    Predict faults from CSV file upload.
    
    CSV should contain columns: engine_temperature, engine_rpm, oil_pressure,
    battery_voltage, battery_health, brake_pressure, transmission_temperature,
    vehicle_speed, acceleration
    """
    if len(models) == 0:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please train models first."
        )
    
    try:
        # Read CSV file
        contents = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(contents))
        
        # Validate columns
        required_cols = ['engine_temperature', 'engine_rpm', 'oil_pressure',
                        'battery_voltage', 'battery_health', 'brake_pressure',
                        'transmission_temperature', 'vehicle_speed', 'acceleration']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Process each row
        predictions = []
        for idx, row in df.iterrows():
            sensor_data = SensorData(
                vehicle_id=row.get('vehicle_id', f'ROW_{idx}'),
                engine_temperature=row['engine_temperature'],
                engine_rpm=row['engine_rpm'],
                oil_pressure=row['oil_pressure'],
                battery_voltage=row['battery_voltage'],
                battery_health=row['battery_health'],
                brake_pressure=row['brake_pressure'],
                transmission_temperature=row['transmission_temperature'],
                vehicle_speed=row['vehicle_speed'],
                acceleration=row['acceleration']
            )
            
            X_scaled = prepare_single_prediction(sensor_data)
            
            all_predictions = {}
            best_model = None
            best_prob = 0
            
            for model_name, model in models.items():
                pred = model.predict(X_scaled)[0]
                proba = model.predict_proba(X_scaled)[0]
                max_prob = np.max(proba)
                
                fault_label = label_encoder.inverse_transform([pred])[0]
                
                all_predictions[model_name] = {
                    "fault_type": fault_label,
                    "probability": float(max_prob)
                }
                
                if max_prob > best_prob:
                    best_prob = max_prob
                    best_model = model_name
            
            best_pred = all_predictions[best_model]
            predictions.append({
                "row": int(idx),
                "vehicle_id": sensor_data.vehicle_id,
                "fault_prediction": best_pred["fault_type"],
                "fault_probability": best_pred["probability"],
                "model_used": best_model
            })
        
        return {"predictions": predictions, "total": len(predictions)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

