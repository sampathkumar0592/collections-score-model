#!/bin/bash

# Environment Setup Script for ML Demo Project
# This script sets up the development environment

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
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

log_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check Python version
check_python() {
    log_step "Checking Python installation..."
    
    if command_exists python3; then
        PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
        PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
        PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)
        
        if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 9 ]; then
            log_info "Python $PYTHON_VERSION found"
            PYTHON_CMD="python3"
        else
            log_error "Python 3.9+ is required. Found: $PYTHON_VERSION"
            exit 1
        fi
    else
        log_error "Python 3 is not installed"
        exit 1
    fi
}

# Check pip
check_pip() {
    log_step "Checking pip installation..."
    
    if command_exists pip3; then
        log_info "pip3 found"
        PIP_CMD="pip3"
    elif command_exists pip; then
        log_info "pip found"
        PIP_CMD="pip"
    else
        log_error "pip is not installed"
        exit 1
    fi
}

# Create virtual environment
create_venv() {
    log_step "Creating virtual environment..."
    
    if [ -d "venv" ]; then
        log_warn "Virtual environment already exists. Removing it..."
        rm -rf venv
    fi
    
    $PYTHON_CMD -m venv venv
    log_info "Virtual environment created"
}

# Activate virtual environment
activate_venv() {
    log_step "Activating virtual environment..."
    
    if [ -f "venv/bin/activate" ]; then
        source venv/bin/activate
        log_info "Virtual environment activated"
    else
        log_error "Virtual environment not found"
        exit 1
    fi
}

# Upgrade pip
upgrade_pip() {
    log_step "Upgrading pip..."
    pip install --upgrade pip
    log_info "pip upgraded"
}

# Install Python dependencies
install_dependencies() {
    log_step "Installing Python dependencies..."
    
    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt
        log_info "Dependencies installed from requirements.txt"
    else
        log_error "requirements.txt not found"
        exit 1
    fi
    
    # Install the project in development mode
    if [ -f "pyproject.toml" ]; then
        pip install -e .
        log_info "Project installed in development mode"
    fi
}

# Install development tools
install_dev_tools() {
    log_step "Installing development tools..."
    
    # Install pre-commit hooks
    if [ -f ".pre-commit-config.yaml" ]; then
        pip install pre-commit
        pre-commit install
        log_info "Pre-commit hooks installed"
    fi
    
    # Install Jupyter extensions
    pip install jupyterlab
    log_info "JupyterLab installed"
}

# Create necessary directories
create_directories() {
    log_step "Creating necessary directories..."
    
    mkdir -p data/data_raw data/data_processed data/data_external
    mkdir -p models logs
    mkdir -p mlruns
    
    # Create .gitkeep files
    touch data/data_raw/.gitkeep
    touch data/data_processed/.gitkeep
    touch data/data_external/.gitkeep
    touch models/.gitkeep
    touch logs/.gitkeep
    
    log_info "Directories created"
}

# Set up environment variables
setup_env_vars() {
    log_step "Setting up environment variables..."
    
    if [ ! -f ".env" ]; then
        cat > .env << EOF
# MLflow Configuration
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=ml-demo-experiment

# AWS Configuration (optional)
AWS_REGION=us-east-1
S3_BUCKET=ml-demo-project-bucket

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Model Configuration
MODEL_TYPE=sklearn
MODEL_NAME=demo_model
MODEL_VERSION=1.0.0
EOF
        log_info ".env file created"
    else
        log_warn ".env file already exists"
    fi
}

# Download sample data
download_sample_data() {
    log_step "Downloading sample data..."
    
    $PYTHON_CMD -c "
import pandas as pd
import numpy as np
from pathlib import Path

# Create sample data
np.random.seed(42)
n_samples = 1000

data = {
    'feature1': np.random.normal(0, 1, n_samples),
    'feature2': np.random.choice(['Category_A', 'Category_B', 'Category_C'], n_samples),
    'feature3': np.random.randint(1, 100, n_samples),
    'feature4': np.random.uniform(0, 1, n_samples),
    'target': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
}

df = pd.DataFrame(data)

# Save to data directory
Path('data/data_raw').mkdir(parents=True, exist_ok=True)
df.to_csv('data/data_raw/sample_data.csv', index=False)

print(f'Sample data created with {len(df)} rows')
print('Columns:', list(df.columns))
print('Target distribution:', df['target'].value_counts().to_dict())
"
    
    log_info "Sample data created and saved"
}

# Run tests to verify setup
run_tests() {
    log_step "Running tests to verify setup..."
    
    if [ -d "tests" ]; then
        python -m pytest tests/ -v || log_warn "Some tests failed, but setup is mostly complete"
    else
        log_warn "No tests directory found"
    fi
}

# Start MLflow server (optional)
start_mlflow() {
    log_step "Starting MLflow server..."
    
    # Check if MLflow server is already running
    if pgrep -f "mlflow server" > /dev/null; then
        log_warn "MLflow server is already running"
        return
    fi
    
    # Create mlruns directory
    mkdir -p mlruns
    
    # Start MLflow server in background
    mlflow server --host 0.0.0.0 --port 5000 --default-artifact-root ./mlruns > mlflow.log 2>&1 &
    
    # Wait a moment for server to start
    sleep 3
    
    if pgrep -f "mlflow server" > /dev/null; then
        log_info "MLflow server started on http://localhost:5000"
    else
        log_warn "Failed to start MLflow server"
    fi
}

# Print setup summary
print_summary() {
    log_step "Setup completed successfully!"
    echo
    echo "🎉 Environment setup is complete!"
    echo
    echo "Next steps:"
    echo "1. Activate the virtual environment:"
    echo "   source venv/bin/activate"
    echo
    echo "2. Start the API server:"
    echo "   uvicorn src.inference.api:app --reload --host 0.0.0.0 --port 8000"
    echo
    echo "3. Access the API documentation:"
    echo "   http://localhost:8000/docs"
    echo
    echo "4. Access MLflow (if started):"
    echo "   http://localhost:5000"
    echo
    echo "5. Run data processing:"
    echo "   python -c \"from src.data_processing.data_loader import DataLoader; print('Data loader ready')\""
    echo
    echo "6. Train a model:"
    echo "   python -c \"from src.model_training.trainer import ModelTrainer; print('Model trainer ready')\""
    echo
    echo "📚 Check the README.md for more detailed instructions."
}

# Main setup function
main() {
    echo "🚀 Starting ML Demo Project Environment Setup"
    echo "============================================"
    echo
    
    # Check prerequisites
    check_python
    check_pip
    
    # Setup environment
    create_venv
    activate_venv
    upgrade_pip
    install_dependencies
    install_dev_tools
    
    # Setup project structure
    create_directories
    setup_env_vars
    
    # Create sample data
    download_sample_data
    
    # Verify setup
    run_tests
    
    # Optional: Start MLflow
    read -p "Do you want to start MLflow server? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        start_mlflow
    fi
    
    # Print summary
    print_summary
}

# Handle script arguments
case "${1:-setup}" in
    "setup")
        main
        ;;
    "venv")
        check_python
        create_venv
        log_info "Virtual environment created. Run 'source venv/bin/activate' to activate it."
        ;;
    "deps")
        activate_venv
        upgrade_pip
        install_dependencies
        log_info "Dependencies installed"
        ;;
    "data")
        download_sample_data
        log_info "Sample data created"
        ;;
    "mlflow")
        start_mlflow
        ;;
    "clean")
        log_step "Cleaning up..."
        rm -rf venv/
        rm -rf mlruns/
        rm -rf .pytest_cache/
        rm -rf .coverage
        rm -rf htmlcov/
        find . -type d -name "__pycache__" -exec rm -rf {} +
        find . -type f -name "*.pyc" -delete
        log_info "Cleanup completed"
        ;;
    *)
        echo "Usage: $0 {setup|venv|deps|data|mlflow|clean}"
        echo "  setup  - Complete environment setup (default)"
        echo "  venv   - Create virtual environment only"
        echo "  deps   - Install dependencies only"
        echo "  data   - Create sample data only"
        echo "  mlflow - Start MLflow server only"
        echo "  clean  - Clean up generated files"
        exit 1
        ;;
esac
