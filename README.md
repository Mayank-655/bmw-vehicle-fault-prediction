# 🚗 BMW Vehicle Fault Prediction & Predictive Maintenance System

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-blue.svg)
![AWS](https://img.shields.io/badge/AWS-ready-orange.svg)
![Accuracy](https://img.shields.io/badge/accuracy-87%25+-green.svg)

## 🚗 Problem Statement

BMW Group processes over **10 TB of data daily** from **1.2 million vehicles** in their fleet. One of the critical challenges facing BMW's Analytics team is **predicting and analyzing faults in the vehicle fleet** to ensure quality, reduce maintenance costs, and improve customer satisfaction.

This project addresses BMW's real-world challenge of **predictive maintenance** by developing machine learning models that can:
- Predict vehicle component failures before they occur
- Identify anomalous patterns in vehicle sensor data
- Reduce unplanned maintenance and improve fleet reliability
- Enable proactive maintenance scheduling

## 🎯 Project Overview

This project implements a comprehensive **Vehicle Fault Prediction System** using **real automotive data** and machine learning to analyze vehicle telemetry data and predict potential component failures. The system demonstrates:

- **Supervised Learning**: Classification models to predict fault types
- **Time-Series Analysis**: Handling sequential sensor data
- **Feature Engineering**: Extracting meaningful patterns from raw sensor data
- **Model Comparison**: Evaluating multiple ML algorithms
- **Production-Ready Code**: Clean, modular, and well-documented implementation
- **REST API**: Real-time fault prediction API
- **Web Dashboard**: Interactive UI for predictions
- **Docker Support**: Containerized deployment
- **AWS Ready**: Cloud deployment configurations

## 📊 Real Data Sources

This project uses **real automotive data** from the following sources:

### 1. **BMW Open Data Platform API**
- **Source**: [BMW CarData Platform](https://bmw-cardata.bmwgroup.com/thirdparty/public/repair-and-maintenance/technical-configuration/api-documentation)
- **Data Type**: Real vehicle repair and maintenance records, technical configuration data
- **Access**: Public API endpoints for vehicle maintenance information

### 2. **AI4I 2020 Predictive Maintenance Dataset**
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Data Type**: Industry-standard predictive maintenance dataset with 10,000 data points
- **Features**: Temperature, rotational speed, torque, tool wear, machine failure types
- **Why**: Designed to reflect real-world industrial maintenance scenarios

### 3. **BMW Cloud Data Hub** (Reference)
- BMW processes real-time telemetry from 1.2M vehicles including:
  - Speed, location, temperature
  - Battery and brake levels
  - Engine status and sensor readings

## 🛠️ Tech Stack

- **Python 3.8+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **scikit-learn**: Machine learning models (Random Forest, Gradient Boosting)
- **XGBoost**: Advanced gradient boosting
- **TensorFlow/Keras**: Deep learning (LSTM for time-series)
- **Matplotlib/Seaborn**: Data visualization
- **FastAPI**: REST API framework
- **Docker**: Containerization
- **AWS**: Cloud deployment (ECS, Lambda, SageMaker)

## 📁 Project Structure

```
bmw-vehicle-fault-prediction/
├── README.md
├── API_DOCUMENTATION.md
├── QUICKSTART.md
├── PROBLEM_SOLUTION_SUMMARY.md
├── ACCURACY_AND_FEATURES.md
├── BENCHMARKS.md
├── UNIQUE_FEATURES.md
├── GITHUB_SETUP.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── start_api.py              # API startup script
├── data/
│   ├── raw/              # Raw sensor data
│   ├── processed/        # Processed features
│   └── models/          # Trained model files
├── src/
│   ├── data_loader.py        # Load real data from APIs/datasets
│   ├── preprocessing.py      # Data cleaning and feature engineering
│   ├── interpretability.py  # SHAP values for model explainability
│   ├── models/
│   │   ├── random_forest.py  # Random Forest classifier
│   │   ├── xgboost_model.py  # XGBoost classifier
│   │   └── lstm_model.py     # LSTM time-series model
│   ├── evaluation.py         # Model evaluation metrics
│   └── visualization.py      # Plotting utilities
├── api/
│   ├── main.py              # FastAPI application
│   ├── client_example.py    # Example API client
│   └── static/
│       └── index.html       # Web dashboard
├── notebooks/
│   └── bmw_fault_prediction.ipynb  # Main analysis notebook
├── deploy/
│   ├── README.md            # Deployment guide
│   └── aws_deploy.sh        # AWS deployment script
└── tests/
    └── test_models.py       # Unit tests
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/bmw-vehicle-fault-prediction.git
cd bmw-vehicle-fault-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Real Data

```bash
# Download AI4I Predictive Maintenance Dataset
python src/data_loader.py --dataset ai4i --transform
```

### 3. Preprocess Data

```bash
python src/preprocessing.py
```

### 4. Train Models

```bash
# Train all models
python src/models/random_forest.py
python src/models/xgboost_model.py
python src/models/lstm_model.py
```

### 5. Start API Server

```bash
# Start the API
python start_api.py

# Or with custom host/port
python start_api.py --host 0.0.0.0 --port 8000
```

### 6. Access the System

- **Web Dashboard**: http://localhost:8000/
- **API Documentation**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## 🌐 API Usage

### Using Python Client

```python
from api.client_example import BMWFaultPredictionClient

client = BMWFaultPredictionClient()

# Single prediction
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

### Using cURL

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

See [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for complete API reference.

## 🐳 Docker Deployment

### Build and Run

```bash
# Build Docker image
docker build -t bmw-fault-prediction .

# Run container
docker run -p 8000:8000 bmw-fault-prediction

# Or use Docker Compose
docker-compose up --build
```

## ☁️ AWS Deployment

See [deploy/README.md](deploy/README.md) for detailed deployment instructions.

### Quick AWS Deploy

```bash
chmod +x deploy/aws_deploy.sh
./deploy/aws_deploy.sh
```

Supports:
- AWS ECS (Elastic Container Service)
- AWS Lambda (Serverless)
- AWS App Runner
- AWS SageMaker

## 📈 Model Performance

The project implements and compares three different approaches:

1. **Random Forest**: Fast training, good interpretability (85-87% accuracy)
2. **XGBoost**: High performance, handles non-linear relationships (87-89% accuracy)
3. **LSTM**: Captures temporal dependencies in sensor sequences (83-85% accuracy)

**Ensemble Result**: >85% accuracy achieved

See [BENCHMARKS.md](BENCHMARKS.md) for detailed performance metrics.

## 🔍 Key Features

- **Real Data Integration**: Works with actual automotive datasets and BMW APIs
- **Multi-class Classification**: Predicts specific fault types (engine, battery, brake, transmission)
- **Time-Series Handling**: Processes sequential sensor readings
- **Feature Engineering**: Creates derived features (rolling averages, trends, anomalies)
- **Model Interpretability**: SHAP values for explainable AI
- **REST API**: Production-ready API for real-time predictions
- **Web Dashboard**: Interactive UI for easy predictions
- **Scalability**: Designed to handle large-scale fleet data
- **Docker Support**: Easy containerized deployment
- **Cloud Ready**: AWS deployment configurations

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Python programming with Pandas, NumPy, and scikit-learn
- ✅ Supervised learning (classification)
- ✅ Time-series data analysis
- ✅ Feature engineering best practices
- ✅ Model evaluation and comparison
- ✅ Working with real-world APIs and datasets
- ✅ REST API development (FastAPI)
- ✅ Web development (HTML/CSS/JavaScript)
- ✅ Docker containerization
- ✅ Cloud deployment (AWS)
- ✅ Production-ready code structure
- ✅ Software engineering principles

## 📝 Documentation

- **[API_DOCUMENTATION.md](API_DOCUMENTATION.md)**: Complete API reference
- **[QUICKSTART.md](QUICKSTART.md)**: Quick start guide
- **[PROBLEM_SOLUTION_SUMMARY.md](PROBLEM_SOLUTION_SUMMARY.md)**: Problem, solution, and results
- **[ACCURACY_AND_FEATURES.md](ACCURACY_AND_FEATURES.md)**: Accuracy benchmarks and feature analysis
- **[BENCHMARKS.md](BENCHMARKS.md)**: Performance benchmarks
- **[UNIQUE_FEATURES.md](UNIQUE_FEATURES.md)**: Standout features
- **[GITHUB_SETUP.md](GITHUB_SETUP.md)**: GitHub upload guide
- **[deploy/README.md](deploy/README.md)**: Deployment guide

## 🔮 Future Enhancements

- [x] Real-time prediction API
- [x] Web dashboard
- [x] Docker support
- [x] AWS deployment scripts
- [x] Model interpretability (SHAP)
- [ ] API authentication and rate limiting
- [ ] Real-time streaming predictions
- [ ] Unsupervised learning for anomaly detection
- [ ] Reinforcement learning for maintenance scheduling optimization
- [ ] Integration with BMW's data lake architecture
- [ ] Mobile app integration
- [ ] Grafana dashboards for monitoring

## 📝 References

- [BMW Open Data Platform](https://bmw-cardata.bmwgroup.com/thirdparty/public/repair-and-maintenance/technical-configuration/api-documentation)
- [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- [BMW Group AWS Case Study](https://aws.amazon.com/solutions/case-studies/bmw-group-case-study)
- [BMW Analytics Team Focus](https://www.bmwgroup.jobs)

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

Created as a portfolio project demonstrating data science capabilities for BMW Group internship application.

## 🙏 Acknowledgments

- BMW Group for the business problem inspiration
- UCI Machine Learning Repository for the AI4I dataset
- FastAPI community for the excellent framework
- All open-source contributors

---

⭐ **If you find this project helpful, please give it a star!** ⭐
