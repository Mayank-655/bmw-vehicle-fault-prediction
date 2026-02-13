# Quick Start Guide

## Getting Started with Real BMW Vehicle Fault Prediction

This guide will help you quickly set up and run the project with **real automotive data**.

## Step 1: Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/bmw-vehicle-fault-prediction.git
cd bmw-vehicle-fault-prediction

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Download Real Data

The project uses the **AI4I 2020 Predictive Maintenance Dataset** from UCI Machine Learning Repository, which contains real-world predictive maintenance data.

```bash
# Download and transform the dataset
python src/data_loader.py --dataset ai4i --transform
```

This will:
- Download the AI4I dataset (10,000 real data points)
- Transform it to vehicle sensor format
- Save to `data/raw/ai4i_data_vehicle_format.csv`

## Step 3: Preprocess Data

```bash
python src/preprocessing.py
```

This will:
- Load the real data
- Create engineered features
- Split into train/validation/test sets
- Save processed data to `data/processed/`

## Step 4: Train Models

Train all three models:

```bash
# Random Forest
python src/models/random_forest.py

# XGBoost
python src/models/xgboost_model.py

# LSTM
python src/models/lstm_model.py
```

## Step 5: Run Jupyter Notebook

For interactive analysis:

```bash
jupyter notebook notebooks/bmw_fault_prediction.ipynb
```

## Alternative: Use BMW Open Data Platform API

If you have access to BMW's Open Data Platform:

```bash
python src/data_loader.py --dataset bmw_api --api-endpoint YOUR_ENDPOINT_URL
```

## Data Sources

- **AI4I 2020 Dataset**: [UCI ML Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **BMW Open Data Platform**: [BMW CarData](https://bmw-cardata.bmwgroup.com/thirdparty/public/repair-and-maintenance/technical-configuration/api-documentation)

## Troubleshooting

### Issue: Cannot download AI4I dataset
**Solution**: The dataset is downloaded from UCI. If the URL is blocked, you can manually download it from the UCI website and place it in `data/raw/ai4i_data.csv`

### Issue: Import errors
**Solution**: Make sure you've activated the virtual environment and installed all requirements:
```bash
pip install -r requirements.txt
```

### Issue: Memory errors with large datasets
**Solution**: Reduce the dataset size or use data sampling in the preprocessing step.

## Next Steps

1. Explore the Jupyter notebook for detailed analysis
2. Experiment with different model parameters
3. Try integrating with BMW Open Data Platform API
4. Deploy models to AWS for production use

## Support

For questions or issues, please open an issue on GitHub.

