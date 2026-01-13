# Collections Data Generation

This directory contains scripts to generate realistic collections data for ML model development.

## Files

- `generate_collections_data.py` - Main data generation script
- `README.md` - This file

## Usage

### Prerequisites
Install the required packages:
```bash
pip install -r requirements_data_generation.txt
```

### Running the Script

From the project root directory:
```bash
python scripts/data_generation/generate_collections_data.py
```

### Output Files

The script generates the following files in the `data/` directory:

1. **`collections_data.parquet`** - Full dataset (100,000 rows)
   - Parquet format for efficient storage and loading
   - Contains all generated records with realistic payment patterns

2. **`collections_sample_50_borrowers.xlsx`** - Sample dataset (50 borrowers)
   - Excel format for easy validation and manual inspection
   - Contains all records for 50 randomly selected borrowers
   - Useful for understanding data patterns and relationships

3. **`data_dictionary.xlsx`** - Data documentation
   - Variable descriptions and data types
   - Reference for understanding each field

## Data Characteristics

### Target Variables
- **`paid_status`**: Payment status (Full/Partial/Missed/Write-off)
- **`paid_amount`**: Amount paid in the campaign month

### Key Features
- **Demographics**: Gender, age, location, employment, income
- **Loan Details**: Loan amount, product type, disbursement date
- **Payment History**: DPD metrics, bounce counts across different periods
- **Temporal Data**: Campaign month for time-series analysis

### Risk Distribution
- **15% default rate** (Missed/Partial payments)
- **5% NPA/write-off rate**
- Realistic payment behavior patterns based on risk profiles

### Data Quality Features
- Multiple records per borrower across different months
- Correlated variables (e.g., income ↔ employment ↔ payment behavior)
- Realistic temporal patterns (deteriorating performance for defaults)
- Geographic distribution across major Indian cities

## Validation

Use the Excel sample file to validate:
1. Data consistency across months for same borrowers
2. Logical relationships between variables
3. Realistic payment patterns
4. Proper distribution of risk categories

## Next Steps

After generating data:
1. Explore the data using pandas/visualization
2. Perform feature engineering
3. Split data for model training/testing
4. Develop collections scoring models
5. Validate model performance on holdout data
