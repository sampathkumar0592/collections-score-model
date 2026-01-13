# ML Demo Project - End-to-End Machine Learning Lifecycle

This project demonstrates a complete machine learning lifecycle from data processing to model deployment on AWS with API endpoints for inference.

## Project Structure

```
ml-demo-project/
├── data/                          # Data storage
│   ├── raw/                       # Raw, unprocessed data
│   ├── processed/                 # Cleaned and processed data
│   └── external/                  # External datasets
├── src/                           # Source code
│   ├── data_processing/           # Data cleaning and preprocessing
│   ├── model_training/            # Model development and training
│   ├── inference/                 # Model inference and prediction
│   └── utils/                     # Utility functions
├── notebooks/                     # Jupyter notebooks
│   ├── exploratory/               # Data exploration notebooks
│   └── experimentation/           # Model experimentation
├── tests/                         # Test suite
│   ├── unit/                      # Unit tests
│   └── integration/               # Integration tests
├── deployment/                    # Deployment configurations
│   ├── aws/                       # AWS deployment scripts
│   ├── docker/                    # Docker configurations
│   └── terraform/                 # Infrastructure as code
├── docs/                          # Documentation
│   ├── api/                       # API documentation
│   └── architecture/               # System architecture docs
├── scripts/                       # Automation scripts
│   ├── setup/                     # Environment setup
│   └── deployment/                # Deployment automation
├── config/                        # Configuration files
│   ├── model_registry/            # Model versioning config
│   └── monitoring/                # Monitoring configuration
└── logs/                          # Application logs
```

## ML Lifecycle Phases

### 1. Data Processing
- Data ingestion and validation
- Cleaning and preprocessing
- Feature engineering
- Data quality checks

### 2. Model Development
- Exploratory data analysis
- Model selection and experimentation
- Training and validation
- Hyperparameter tuning

### 3. Model Serving
- API endpoint development
- Model serialization and loading
- Request/response handling
- Performance optimization

### 4. Deployment
- Containerization with Docker
- AWS infrastructure setup
- CI/CD pipeline
- Monitoring and logging

### 5. Monitoring & Maintenance
- Model performance tracking
- Data drift detection
- Automated retraining
- Alerting system

## Quick Start

### Local Development Setup

1. **Clone and setup environment**
```bash
git clone <repository-url>
cd ml-demo-project
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Data Processing**
```bash
python src/data_processing/process_data.py
```

3. **Model Training**
```bash
python src/model_training/train_model.py
```

4. **Start Local API Server**
```bash
uvicorn src.inference.api:app --reload --host 0.0.0.0 --port 8000
```

### AWS Deployment

1. **Deploy using Terraform**
```bash
cd deployment/terraform
terraform init
terraform plan
terraform apply
```

2. **Deploy Docker Container**
```bash
docker build -t ml-demo-api .
docker push <your-registry>/ml-demo-api:latest
```

## API Endpoints

### Model Inference
- `POST /predict` - Make predictions
- `GET /health` - Health check
- `GET /model/info` - Model information

### Monitoring
- `GET /metrics` - Performance metrics
- `GET /logs` - Application logs

## Technology Stack

- **ML Framework**: Scikit-learn, TensorFlow/PyTorch
- **API Framework**: FastAPI
- **Containerization**: Docker
- **Cloud Platform**: AWS (EC2, ECS, Lambda, S3, SageMaker)
- **Infrastructure**: Terraform
- **Monitoring**: MLflow, CloudWatch
- **CI/CD**: GitHub Actions
- **Testing**: Pytest

## Development Workflow

1. **Feature Development**
   - Create feature branch
   - Develop and test locally
   - Submit pull request

2. **Model Training**
   - Use notebooks for experimentation
   - Track experiments with MLflow
   - Register best models

3. **Deployment**
   - Automated testing
   - Staging deployment
   - Production rollout

## Monitoring & Maintenance

- **Model Performance**: Track accuracy, latency, throughput
- **Data Quality**: Monitor input data distributions
- **System Health**: API availability and response times
- **Cost Management**: AWS resource utilization

## Contributing

1. Follow the coding standards (Black formatting)
2. Write tests for new features
3. Update documentation
4. Use semantic versioning

## License

MIT License - see LICENSE file for details.
