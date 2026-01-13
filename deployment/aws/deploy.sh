#!/bin/bash

# AWS Deployment Script for Collections Score Model
# This script automates the deployment process to AWS

set -e

# Configuration
PROJECT_NAME="collections-score-model"
ENVIRONMENT="dev"
AWS_REGION="us-east-1"
ECR_REPOSITORY_NAME="${PROJECT_NAME}-${ENVIRONMENT}"
DOCKER_IMAGE_TAG="latest"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if AWS CLI is installed
check_aws_cli() {
    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI is not installed. Please install it first."
        exit 1
    fi
    log_info "AWS CLI is installed"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    log_info "Docker is installed"
}

# Check if Terraform is installed
check_terraform() {
    if ! command -v terraform &> /dev/null; then
        log_error "Terraform is not installed. Please install it first."
        exit 1
    fi
    log_info "Terraform is installed"
}

# Build Docker image
build_docker_image() {
    log_info "Building Docker image..."
    docker build -t ${PROJECT_NAME}:${DOCKER_IMAGE_TAG} -f deployment/docker/Dockerfile .
    log_info "Docker image built successfully"
}

# Login to ECR
login_to_ecr() {
    log_info "Logging in to ECR..."
    aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin $(aws sts get-caller-identity --query Account --output text).dkr.ecr.${AWS_REGION}.amazonaws.com
    log_info "Successfully logged in to ECR"
}

# Create ECR repository if it doesn't exist
create_ecr_repository() {
    log_info "Checking ECR repository..."
    
    if ! aws ecr describe-repositories --repository-names ${ECR_REPOSITORY_NAME} --region ${AWS_REGION} &> /dev/null; then
        log_info "Creating ECR repository: ${ECR_REPOSITORY_NAME}"
        aws ecr create-repository --repository-name ${ECR_REPOSITORY_NAME} --region ${AWS_REGION} --image-scanning-configuration scanOnPush=true
    else
        log_info "ECR repository already exists"
    fi
}

# Tag and push Docker image to ECR
push_to_ecr() {
    log_info "Tagging and pushing Docker image to ECR..."
    
    ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
    ECR_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
    
    docker tag ${PROJECT_NAME}:${DOCKER_IMAGE_TAG} ${ECR_URI}/${ECR_REPOSITORY_NAME}:${DOCKER_IMAGE_TAG}
    docker push ${ECR_URI}/${ECR_REPOSITORY_NAME}:${DOCKER_IMAGE_TAG}
    
    log_info "Docker image pushed to ECR successfully"
}

# Deploy infrastructure with Terraform
deploy_infrastructure() {
    log_info "Deploying infrastructure with Terraform..."
    
    cd deployment/terraform
    
    # Initialize Terraform
    terraform init
    
    # Plan the deployment
    terraform plan -var="project_name=${PROJECT_NAME}" -var="environment=${ENVIRONMENT}" -var="aws_region=${AWS_REGION}"
    
    # Apply the deployment
    terraform apply -var="project_name=${PROJECT_NAME}" -var="environment=${ENVIRONMENT}" -var="aws_region=${AWS_REGION}" -auto-approve
    
    cd ../..
    
    log_info "Infrastructure deployed successfully"
}

# Get outputs from Terraform
get_terraform_outputs() {
    log_info "Getting Terraform outputs..."
    
    cd deployment/terraform
    
    LOAD_BALANCER_DNS=$(terraform output -raw load_balancer_dns)
    ECR_REPOSITORY_URL=$(terraform output -raw ecr_repository_url)
    S3_BUCKET_NAME=$(terraform output -raw s3_bucket_name)
    
    cd ../..
    
    log_info "Load Balancer DNS: ${LOAD_BALANCER_DNS}"
    log_info "ECR Repository URL: ${ECR_REPOSITORY_URL}"
    log_info "S3 Bucket Name: ${S3_BUCKET_NAME}"
}

# Upload model to S3
upload_model_to_s3() {
    log_info "Uploading model to S3..."
    
    # Check if model file exists
    if [ ! -f "models/demo_model_1.0.0.joblib" ]; then
        log_warn "Model file not found. Skipping model upload."
        return
    fi
    
    aws s3 cp models/demo_model_1.0.0.joblib s3://${S3_BUCKET_NAME}/models/
    
    log_info "Model uploaded to S3 successfully"
}

# Update ECS service to use new image
update_ecs_service() {
    log_info "Updating ECS service..."
    
    cd deployment/terraform
    
    # Get the latest task definition ARN
    TASK_DEFINITION_ARN=$(aws ecs list-task-definitions --family-prefix ${PROJECT_NAME}-${ENVIRONMENT}-task --sort DESC --max-items 1 --query 'taskDefinitionArns[0]' --output text)
    
    if [ "$TASK_DEFINITION_ARN" != "None" ] && [ -n "$TASK_DEFINITION_ARN" ]; then
        # Update the service with the new task definition
        aws ecs update-service --cluster ${PROJECT_NAME}-${ENVIRONMENT}-cluster --service ${PROJECT_NAME}-${ENVIRONMENT}-service --task-definition $TASK_DEFINITION_ARN
        
        # Wait for the service to stabilize
        aws ecs wait services-stable --cluster ${PROJECT_NAME}-${ENVIRONMENT}-cluster --services ${PROJECT_NAME}-${ENVIRONMENT}-service
        
        log_info "ECS service updated successfully"
    else
        log_error "No task definition found"
    fi
    
    cd ../..
}

# Health check
health_check() {
    log_info "Performing health check..."
    
    # Wait for the load balancer to be ready
    sleep 30
    
    # Check the health endpoint
    if curl -f http://${LOAD_BALANCER_DNS}/health > /dev/null 2>&1; then
        log_info "Health check passed"
    else
        log_error "Health check failed"
        exit 1
    fi
}

# Main deployment function
main() {
    log_info "Starting AWS deployment for ${PROJECT_NAME}"
    
    # Check prerequisites
    check_aws_cli
    check_docker
    check_terraform
    
    # Build and push Docker image
    build_docker_image
    login_to_ecr
    create_ecr_repository
    push_to_ecr
    
    # Deploy infrastructure
    deploy_infrastructure
    
    # Get outputs
    get_terraform_outputs
    
    # Upload model
    upload_model_to_s3
    
    # Update ECS service
    update_ecs_service
    
    # Health check
    health_check
    
    log_info "Deployment completed successfully!"
    log_info "API is available at: http://${LOAD_BALANCER_DNS}"
    log_info "API documentation: http://${LOAD_BALANCER_DNS}/docs"
}

# Handle script arguments
case "${1:-deploy}" in
    "build")
        build_docker_image
        ;;
    "push")
        login_to_ecr
        create_ecr_repository
        push_to_ecr
        ;;
    "infra")
        deploy_infrastructure
        get_terraform_outputs
        ;;
    "deploy")
        main
        ;;
    "destroy")
        log_info "Destroying infrastructure..."
        cd deployment/terraform
        terraform destroy -var="project_name=${PROJECT_NAME}" -var="environment=${ENVIRONMENT}" -var="aws_region=${AWS_REGION}" -auto-approve
        cd ../..
        log_info "Infrastructure destroyed successfully"
        ;;
    *)
        echo "Usage: $0 {build|push|infra|deploy|destroy}"
        echo "  build   - Build Docker image only"
        echo "  push    - Push Docker image to ECR only"
        echo "  infra   - Deploy infrastructure only"
        echo "  deploy  - Full deployment (default)"
        echo "  destroy - Destroy all infrastructure"
        exit 1
        ;;
esac
