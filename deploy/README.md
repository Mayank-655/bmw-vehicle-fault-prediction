# Deployment Guide

This guide covers various deployment options for the BMW Vehicle Fault Prediction API.

## 🐳 Docker Deployment

### Local Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run manually
docker build -t bmw-fault-prediction .
docker run -p 8000:8000 bmw-fault-prediction
```

### Docker Hub

```bash
# Tag and push to Docker Hub
docker tag bmw-fault-prediction yourusername/bmw-fault-prediction:latest
docker push yourusername/bmw-fault-prediction:latest
```

## ☁️ AWS Deployment

### Option 1: AWS ECS (Elastic Container Service)

1. **Build and push to ECR:**
```bash
chmod +x deploy/aws_deploy.sh
./deploy/aws_deploy.sh
```

2. **Create ECS Cluster:**
```bash
aws ecs create-cluster --cluster-name bmw-fault-prediction-cluster
```

3. **Create Task Definition** (see `deploy/ecs-task-definition.json`)

4. **Create Service:**
```bash
aws ecs create-service \
    --cluster bmw-fault-prediction-cluster \
    --service-name bmw-fault-prediction-service \
    --task-definition bmw-fault-prediction \
    --desired-count 2 \
    --launch-type FARGATE
```

### Option 2: AWS Lambda (Serverless)

```bash
# Install dependencies
pip install -r requirements.txt -t lambda_package/

# Create deployment package
cd lambda_package
zip -r ../lambda_deployment.zip .
cd ..

# Deploy using AWS CLI or Serverless Framework
```

### Option 3: AWS App Runner

1. Create `apprunner.yaml`:
```yaml
version: 1.0
runtime: python3
build:
  commands:
    build:
      - pip install -r requirements.txt
run:
  runtime-version: 3.9
  command: uvicorn api.main:app --host 0.0.0.0 --port 8000
```

2. Deploy:
```bash
aws apprunner create-service --cli-input-yaml file://apprunner.yaml
```

### Option 4: AWS SageMaker

For model serving:
```bash
python deploy/sagemaker_deploy.py
```

## 🌐 Other Cloud Platforms

### Google Cloud Run

```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/bmw-fault-prediction
gcloud run deploy --image gcr.io/PROJECT_ID/bmw-fault-prediction
```

### Azure Container Instances

```bash
az acr build --registry myregistry --image bmw-fault-prediction .
az container create --resource-group myResourceGroup \
    --name bmw-fault-prediction --image myregistry.azurecr.io/bmw-fault-prediction
```

### Heroku

```bash
heroku create bmw-fault-prediction
heroku container:push web
heroku container:release web
```

## 📝 Environment Variables

Set these environment variables for production:

- `MODEL_PATH`: Path to trained models
- `LOG_LEVEL`: Logging level (INFO, DEBUG, etc.)
- `API_KEY`: Optional API key for authentication

## 🔒 Security Considerations

1. **Add API Authentication:**
   - Implement API keys or OAuth2
   - Rate limiting
   - CORS configuration

2. **Model Security:**
   - Encrypt model files
   - Secure model storage (S3 with encryption)

3. **Monitoring:**
   - CloudWatch / CloudWatch Logs
   - Application performance monitoring
   - Error tracking (Sentry)

## 📊 Monitoring & Logging

- **Health Checks**: `/health` endpoint
- **Metrics**: Prometheus endpoints (can be added)
- **Logging**: Structured logging with JSON format

## 🚀 Quick Start

The fastest way to deploy:

```bash
# 1. Build Docker image
docker build -t bmw-fault-prediction .

# 2. Run locally
docker run -p 8000:8000 bmw-fault-prediction

# 3. Test API
curl http://localhost:8000/health
```

Then visit `http://localhost:8000` for the web dashboard!

