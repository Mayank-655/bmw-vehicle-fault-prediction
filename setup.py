from setuptools import setup, find_packages

setup(
    name="bmw-vehicle-fault-prediction",
    version="1.0.0",
    description="Vehicle Fault Prediction System for BMW Group",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.23.0",
        "scikit-learn>=1.2.0",
        "xgboost>=1.7.0",
        "tensorflow>=2.12.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "jupyter>=1.0.0",
        "scipy>=1.10.0",
        "imbalanced-learn>=0.10.0",
        "joblib>=1.2.0",
    ],
)

