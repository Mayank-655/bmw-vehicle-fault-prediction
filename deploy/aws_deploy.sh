#!/bin/bash
# AWS Deployment Script for BMW Vehicle Fault Prediction API

set -e

echo "🚗 BMW Vehicle Fault Prediction - AWS Deployment"
echo "================================================"

# Configuration
REGION="us-east-1"
ECR_REPOSITORY="bmw-fault-prediction"
IMAGE_TAG="latest"
CLUSTER_NAME="bmw-fault-prediction-cluster"
SERVICE_NAME="bmw-fault-prediction-service"

# Check if AWS CLI is installed
if ! command -v aws &> /dev/null; then
    echo "❌ AWS CLI not found. Please install it first."
    exit 1
fi

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker not found. Please install it first."
    exit 1
fi

echo ""
echo "Step 1: Building Docker image..."
docker build -t ${ECR_REPOSITORY}:${IMAGE_TAG} .

echo ""
echo "Step 2: Creating ECR repository (if it doesn't exist)..."
aws ecr describe-repositories --repository-names ${ECR_REPOSITORY} --region ${REGION} || \
    aws ecr create-repository --repository-name ${ECR_REPOSITORY} --region ${REGION}

echo ""
echo "Step 3: Getting ECR login token..."
aws ecr get-login-password --region ${REGION} | docker login --username AWS --password-stdin \
    $(aws sts get-caller-identity --query Account --output text).dkr.ecr.${REGION}.amazonaws.com

echo ""
echo "Step 4: Tagging image..."
ECR_URI=$(aws ecr describe-repositories --repository-names ${ECR_REPOSITORY} --region ${REGION} \
    --query 'repositories[0].repositoryUri' --output text)
docker tag ${ECR_REPOSITORY}:${IMAGE_TAG} ${ECR_URI}:${IMAGE_TAG}

echo ""
echo "Step 5: Pushing image to ECR..."
docker push ${ECR_URI}:${IMAGE_TAG}

echo ""
echo "✅ Docker image pushed successfully!"
echo ""
echo "Next steps:"
echo "1. Create ECS cluster: aws ecs create-cluster --cluster-name ${CLUSTER_NAME} --region ${REGION}"
echo "2. Create task definition using the ECR image URI: ${ECR_URI}"
echo "3. Create ECS service or use AWS App Runner / Lambda for serverless deployment"
echo ""
echo "For AWS Lambda deployment, see deploy/lambda_deploy.py"
echo "For AWS SageMaker deployment, see deploy/sagemaker_deploy.py"

