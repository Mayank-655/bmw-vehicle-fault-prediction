#!/usr/bin/env python3
"""
Startup script for BMW Vehicle Fault Prediction API

Usage:
    python start_api.py
    python start_api.py --host 0.0.0.0 --port 8000
"""

import argparse
import uvicorn
import os
import sys

def main():
    parser = argparse.ArgumentParser(description='Start BMW Vehicle Fault Prediction API')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    
    args = parser.parse_args()
    
    # Check if models exist
    model_paths = [
        'data/models/preprocessor.pkl',
        'data/models/random_forest_model.pkl',
        'data/models/xgboost_model.pkl'
    ]
    
    missing_models = [p for p in model_paths if not os.path.exists(p)]
    
    if missing_models:
        print("⚠️  Warning: Some model files are missing:")
        for path in missing_models:
            print(f"   - {path}")
        print("\nPlease train models first:")
        print("   python src/models/random_forest.py")
        print("   python src/models/xgboost_model.py")
        print("\nAPI will start but predictions may not work.")
        print()
    
    print("🚗 Starting BMW Vehicle Fault Prediction API...")
    print(f"📍 Server: http://{args.host}:{args.port}")
    print(f"📚 Docs: http://{args.host}:{args.port}/docs")
    print(f"🌐 Dashboard: http://{args.host}:{args.port}/")
    print()
    
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )

if __name__ == "__main__":
    main()

