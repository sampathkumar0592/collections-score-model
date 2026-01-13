"""
Collections Score Model Data Generator
====================================

This script generates realistic loan collections data for ML model development.
It simulates borrower behavior across multiple months with payment patterns.

Features:
- Realistic borrower demographics and loan details
- Payment behavior simulation based on risk profiles
- Multiple records per borrower across different months
- 15% default rate and 5% NPA/write-off rate
- Outputs to both Parquet (100K rows) and Excel (sample 50 borrowers)

Variables Generated:
1. LAN - Loan identifier
2. date_disbursement - Disbursement date
3. gender - Borrower gender
4. date_of_birth - Date of birth
5. loan_product - Personal loans only
6. sub_loan_product - Specific sub-category
7. city - Borrower city
8. state - Borrower state
9. employment_category - Employment type
10. income_category - Income level
11. peak_dpd - Highest DPD in history
12. current_dpd - Current overdue days
13. num_bounces_last_3m - Bounces in 3 months
14. num_bounces_last_6m - Bounces in 6 months
15. num_bounces_last_12m - Bounces in 12 months
16. campaign_month - Campaign month (YYYY-MM)
17. principal_disbursed - Original loan amount
18. principal_outstanding - Current outstanding amount
19. original_tenor - Original loan tenure
20. balance_tenor - Remaining tenure
21. paid_status - Payment status (Full/Partial/Missed/Write-off)
22. paid_amount - Amount paid in campaign month
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import Dict, List, Tuple
import logging
import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import project logger
try:
    from src.utils.logger import get_logger
    logger = get_logger('data_generation')
except ImportError:
    # Fallback logging if project logger not available
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/data_generation.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger('data_generation')
    
    # Ensure logs directory exists
    os.makedirs('logs', exist_ok=True)

class CollectionsDataGenerator:
    """Generate realistic collections data for ML model development."""
    
    def __init__(self, total_rows: int = 100000, sample_borrowers: int = 50):
        """
        Initialize the data generator.
        
        Args:
            total_rows: Total number of rows to generate
            sample_borrowers: Number of borrowers for sample Excel file
        """
        self.total_rows = total_rows
        self.sample_borrowers = sample_borrowers
        self.cities = self._load_cities()
        self.states = list(self.cities.keys())
        
        logger.info(f"Initialized CollectionsDataGenerator with {total_rows:,} total rows and {sample_borrowers} sample borrowers")
        
    def _load_cities(self) -> Dict[str, List[str]]:
        """Load Indian cities by state."""
        return {
            'Maharashtra': ['Mumbai', 'Pune', 'Nagpur', 'Nashik', 'Aurangabad'],
            'Karnataka': ['Bangalore', 'Mysore', 'Hubli', 'Mangalore', 'Belgaum'],
            'Tamil Nadu': ['Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem'],
            'Gujarat': ['Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', 'Gandhinagar'],
            'Rajasthan': ['Jaipur', 'Jodhpur', 'Udaipur', 'Kota', 'Ajmer'],
            'Uttar Pradesh': ['Lucknow', 'Kanpur', 'Ghaziabad', 'Agra', 'Varanasi'],
            'West Bengal': ['Kolkata', 'Howrah', 'Durgapur', 'Asansol', 'Siliguri'],
            'Delhi': ['New Delhi', 'North Delhi', 'South Delhi', 'East Delhi', 'West Delhi'],
            'Telangana': ['Hyderabad', 'Warangal', 'Nizamabad', 'Karimnagar', 'Khammam'],
            'Punjab': ['Chandigarh', 'Ludhiana', 'Amritsar', 'Jalandhar', 'Patiala']
        }
    
    def _generate_loan_identifiers(self, num_loans: int) -> List[str]:
        """Generate unique loan identifiers."""
        loan_ids = []
        for i in range(num_loans):
            # Format: LN + year + month + random 6-digit number
            year_month = datetime.now().strftime("%Y%m")
            random_num = f"{random.randint(100000, 999999)}"
            loan_id = f"LN{year_month}{random_num}"
            loan_ids.append(loan_id)
        return loan_ids
    
    def _generate_demographics(self, num_borrowers: int) -> pd.DataFrame:
        """Generate borrower demographic data."""
        data = []
        
        for i in range(num_borrowers):
            # Gender (70% male, 30% female)
            gender = np.random.choice(['Male', 'Female'], p=[0.7, 0.3])
            
            # Date of birth (age 22-60 years)
            age_years = np.random.randint(22, 61)
            dob = datetime.now() - timedelta(days=age_years * 365.25)
            
            # State and City
            state = np.random.choice(self.states)
            city = np.random.choice(self.cities[state])
            
            # Employment Category
            emp_categories = ['Salaried', 'Self-Employed', 'Business', 'Agriculture', 'Retired']
            employment = np.random.choice(emp_categories, p=[0.4, 0.25, 0.2, 0.1, 0.05])
            
            # Income Category (correlated with employment)
            if employment == 'Salaried':
                income_cat = np.random.choice(['Low', 'Medium', 'High'], p=[0.3, 0.5, 0.2])
            elif employment in ['Self-Employed', 'Business']:
                income_cat = np.random.choice(['Low', 'Medium', 'High'], p=[0.2, 0.4, 0.4])
            else:
                income_cat = np.random.choice(['Low', 'Medium'], p=[0.7, 0.3])
            
            data.append({
                'borrower_id': f"BOR{i+1:06d}",
                'gender': gender,
                'date_of_birth': dob,
                'city': city,
                'state': state,
                'employment_category': employment,
                'income_category': income_cat
            })
        
        return pd.DataFrame(data)
    
    def _generate_loan_details(self, num_loans: int, borrowers_df: pd.DataFrame) -> pd.DataFrame:
        """Generate loan details."""
        data = []
        
        # Loan products and sub-products
        sub_products = [
            'Personal_Unsecured', 'Personal_Secured', 'Personal_Salary_Advance',
            'Personal_Emergency', 'Personal_Consumer', 'Personal_Home_Renovation'
        ]
        
        for i in range(num_loans):
            # Assign borrower (some borrowers have multiple loans)
            borrower_idx = np.random.randint(0, len(borrowers_df))
            borrower = borrowers_df.iloc[borrower_idx]
            
            # Loan amount based on income category
            if borrower['income_category'] == 'High':
                loan_amount = np.random.uniform(500000, 2000000)
            elif borrower['income_category'] == 'Medium':
                loan_amount = np.random.uniform(200000, 800000)
            else:
                loan_amount = np.random.uniform(50000, 300000)
            
            # Disbursement date (last 24 months)
            days_ago = np.random.randint(30, 730)
            disbursement_date = datetime.now() - timedelta(days=days_ago)
            
            # Loan tenor (12-60 months)
            original_tenor = np.random.choice([12, 18, 24, 36, 48, 60])
            
            data.append({
                'LAN': self._generate_loan_identifiers(1)[0],
                'borrower_id': borrower['borrower_id'],
                'date_disbursement': disbursement_date,
                'loan_product': 'personal_loan',
                'sub_loan_product': np.random.choice(sub_products),
                'loan_amount': loan_amount,
                'principal_disbursed': loan_amount,
                'original_tenor': original_tenor,
                'balance_tenor': original_tenor  # Initially same as original
            })
        
        return pd.DataFrame(data)
    
    def _simulate_payment_behavior(self, loans_df: pd.DataFrame, borrowers_df: pd.DataFrame) -> pd.DataFrame:
        """Simulate payment behavior across multiple months."""
        all_records = []
        
        # Define risk profiles
        risk_profiles = {
            'Good': {'prob': 0.70, 'default_prob': 0.05, 'npa_prob': 0.01},
            'Medium': {'prob': 0.15, 'default_prob': 0.25, 'npa_prob': 0.08},
            'Poor': {'prob': 0.15, 'default_prob': 0.60, 'npa_prob': 0.25}
        }
        
        for _, loan in loans_df.iterrows():
            borrower = borrowers_df[borrowers_df['borrower_id'] == loan['borrower_id']].iloc[0]
            
            # Assign risk profile based on demographics
            if borrower['income_category'] == 'High' and borrower['employment_category'] == 'Salaried':
                risk_profile = np.random.choice(['Good', 'Medium'], p=[0.8, 0.2])
            elif borrower['income_category'] == 'Low':
                risk_profile = np.random.choice(['Medium', 'Poor'], p=[0.4, 0.6])
            else:
                risk_profile = np.random.choice(['Good', 'Medium', 'Poor'], 
                                            p=[risk_profiles['Good']['prob'], 
                                               risk_profiles['Medium']['prob'], 
                                               risk_profiles['Poor']['prob']])
            
            # Determine if this loan will default or go NPA
            is_default = np.random.random() < risk_profiles[risk_profile]['default_prob']
            is_npa = np.random.random() < risk_profiles[risk_profile]['npa_prob']
            
            # Generate monthly records for this loan
            months_since_disbursement = (datetime.now() - loan['date_disbursement']).days // 30
            months_to_generate = min(months_since_disbursement, 12)  # Max 12 months of history
            
            for month_offset in range(months_to_generate):
                campaign_date = loan['date_disbursement'] + timedelta(days=(month_offset + 1) * 30)
                
                # Calculate outstanding principal (decreases over time)
                months_elapsed = month_offset + 1
                payment_rate = months_elapsed / loan['original_tenor']
                principal_outstanding = loan['principal_disbursed'] * (1 - payment_rate)
                
                # Calculate remaining tenor
                balance_tenor = loan['original_tenor'] - months_elapsed
                
                # Simulate payment behavior
                if is_npa and month_offset > 3:
                    # NPA accounts have consistently poor performance
                    peak_dpd = np.random.randint(180, 365)
                    current_dpd = np.random.randint(90, 365)
                    bounces_3m = np.random.randint(8, 12)
                    bounces_6m = np.random.randint(15, 24)
                    bounces_12m = np.random.randint(20, 36)
                    paid_status = 'Write-off'
                    paid_amount = 0
                    
                elif is_default and month_offset > 2:
                    # Default accounts have deteriorating performance
                    deterioration = min(month_offset * 15, 89)  # Cap at 89 to avoid low >= high
                    peak_dpd = np.random.randint(90 + deterioration, 181)  # Use 181 as exclusive upper bound
                    current_dpd = np.random.randint(30 + deterioration, 91 + deterioration)  # Use 91 as exclusive upper bound
                    bounces_3m = np.random.randint(3, 6)
                    bounces_6m = np.random.randint(6, 12)
                    bounces_12m = np.random.randint(8, 18)
                    paid_status = np.random.choice(['Partial', 'Missed'], p=[0.3, 0.7])
                    paid_amount = np.random.uniform(0, 0.3) * (loan['principal_disbursed'] / loan['original_tenor'])
                    
                else:
                    # Good accounts with occasional issues
                    if risk_profile == 'Good':
                        peak_dpd = np.random.choice([0, 0, 0, 1, 3, 7, 15], p=[0.4, 0.3, 0.15, 0.08, 0.04, 0.02, 0.01])
                        current_dpd = np.random.choice([0, 0, 1, 3, 7], p=[0.5, 0.3, 0.1, 0.07, 0.03])
                        bounces_3m = np.random.choice([0, 0, 1], p=[0.7, 0.2, 0.1])
                        bounces_6m = np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1])
                        bounces_12m = np.random.choice([0, 1, 2, 3], p=[0.5, 0.3, 0.15, 0.05])
                    elif risk_profile == 'Medium':
                        peak_dpd = np.random.choice([0, 1, 3, 7, 15, 30], p=[0.2, 0.25, 0.2, 0.15, 0.12, 0.08])
                        current_dpd = np.random.choice([0, 1, 3, 7, 15, 30], p=[0.25, 0.2, 0.2, 0.15, 0.12, 0.08])
                        bounces_3m = np.random.choice([0, 1, 2, 3], p=[0.3, 0.3, 0.25, 0.15])
                        bounces_6m = np.random.choice([1, 2, 3, 4, 5], p=[0.25, 0.25, 0.2, 0.2, 0.1])
                        bounces_12m = np.random.choice([2, 3, 4, 5, 6, 7], p=[0.15, 0.2, 0.2, 0.2, 0.15, 0.1])
                    else:  # Poor
                        peak_dpd = np.random.choice([7, 15, 30, 60, 90], p=[0.1, 0.2, 0.3, 0.25, 0.15])
                        current_dpd = np.random.choice([7, 15, 30, 60, 90], p=[0.15, 0.2, 0.3, 0.25, 0.1])
                        bounces_3m = np.random.choice([2, 3, 4, 5, 6], p=[0.15, 0.2, 0.25, 0.25, 0.15])
                        bounces_6m = np.random.choice([4, 5, 6, 7, 8, 9], p=[0.1, 0.15, 0.2, 0.25, 0.2, 0.1])
                        bounces_12m = np.random.choice([6, 7, 8, 9, 10, 11, 12], p=[0.08, 0.12, 0.15, 0.2, 0.2, 0.15, 0.1])
                    
                    paid_status = np.random.choice(['Full', 'Partial', 'Missed'], 
                                               p=[0.7, 0.2, 0.1] if risk_profile == 'Good' else 
                                                  [0.5, 0.3, 0.2] if risk_profile == 'Medium' else 
                                                  [0.3, 0.4, 0.3])
                    
                    if paid_status == 'Full':
                        paid_amount = loan['principal_disbursed'] / loan['original_tenor']
                    elif paid_status == 'Partial':
                        paid_amount = np.random.uniform(0.3, 0.8) * (loan['principal_disbursed'] / loan['original_tenor'])
                    else:
                        paid_amount = 0
                
                record = {
                    'LAN': loan['LAN'],
                    'date_disbursement': loan['date_disbursement'],
                    'gender': borrower['gender'],
                    'date_of_birth': borrower['date_of_birth'],
                    'loan_product': loan['loan_product'],
                    'sub_loan_product': loan['sub_loan_product'],
                    'city': borrower['city'],
                    'state': borrower['state'],
                    'employment_category': borrower['employment_category'],
                    'income_category': borrower['income_category'],
                    'peak_dpd': peak_dpd,
                    'current_dpd': current_dpd,
                    'num_bounces_last_3m': bounces_3m,
                    'num_bounces_last_6m': bounces_6m,
                    'num_bounces_last_12m': bounces_12m,
                    'campaign_month': campaign_date.strftime('%Y-%m'),
                    'principal_disbursed': loan['principal_disbursed'],
                    'principal_outstanding': principal_outstanding,
                    'original_tenor': loan['original_tenor'],
                    'balance_tenor': balance_tenor,
                    'paid_status': paid_status,
                    'paid_amount': paid_amount
                }
                
                all_records.append(record)
        
        return pd.DataFrame(all_records)
    
    def generate_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate the complete dataset.
        
        Returns:
            Tuple of (full_dataset, sample_dataset)
        """
        logger.info("Starting collections data generation...")
        
        # Calculate number of unique borrowers needed
        avg_records_per_borrower = 6  # Average 6 months of data per borrower
        num_borrowers = max(self.total_rows // avg_records_per_borrower, 2000)
        
        logger.info(f"Generating data for {num_borrowers:,} borrowers...")
        
        # Generate demographics
        logger.info("Generating borrower demographics...")
        borrowers_df = self._generate_demographics(num_borrowers)
        
        # Generate loan details
        logger.info("Generating loan details...")
        num_loans = int(num_borrowers * 1.1)  # Some borrowers have multiple loans
        loans_df = self._generate_loan_details(num_loans, borrowers_df)
        
        # Simulate payment behavior
        logger.info("Simulating payment behavior...")
        full_df = self._simulate_payment_behavior(loans_df, borrowers_df)
        
        # Ensure we have the right number of rows
        if len(full_df) > self.total_rows:
            full_df = full_df.sample(n=self.total_rows, random_state=42)
            logger.info(f"Sampled down to {self.total_rows:,} rows")
        elif len(full_df) < self.total_rows:
            # Generate more data if needed
            additional_needed = self.total_rows - len(full_df)
            logger.info(f"Generating {additional_needed:,} additional records...")
            additional_df = self._simulate_payment_behavior(loans_df, borrowers_df)
            full_df = pd.concat([full_df, additional_df], ignore_index=True)
            full_df = full_df.sample(n=self.total_rows, random_state=42)
        
        # Create sample dataset
        logger.info("Creating sample dataset for validation...")
        sample_borrower_ids = full_df['LAN'].unique()[:self.sample_borrowers]
        sample_df = full_df[full_df['LAN'].isin(sample_borrower_ids)].copy()
        
        # Sort by borrower and date for better readability
        full_df = full_df.sort_values(['LAN', 'campaign_month']).reset_index(drop=True)
        sample_df = sample_df.sort_values(['LAN', 'campaign_month']).reset_index(drop=True)
        
        # Calculate and display statistics
        self._display_statistics(full_df)
        
        logger.info(f"Data generation completed!")
        logger.info(f"Full dataset: {len(full_df):,} rows")
        logger.info(f"Sample dataset: {len(sample_df):,} rows")
        
        return full_df, sample_df
    
    def _display_statistics(self, df: pd.DataFrame):
        """Display dataset statistics."""
        logger.info("\nDataset Statistics:")
        logger.info(f"Total records: {len(df):,}")
        logger.info(f"Unique loans: {df['LAN'].nunique():,}")
        logger.info(f"Default rate: {(df['paid_status'].isin(['Missed', 'Partial']).sum() / len(df) * 100):.1f}%")
        logger.info(f"NPA/Write-off rate: {(df['paid_status'] == 'Write-off').sum() / len(df) * 100:.1f}%")
        
        logger.info("\nPayment Status Distribution:")
        status_dist = df['paid_status'].value_counts()
        for status, count in status_dist.items():
            logger.info(f"  {status}: {count:,} ({count/len(df)*100:.1f}%)")
        
        logger.info("\nTop 5 States:")
        state_dist = df['state'].value_counts().head()
        for state, count in state_dist.items():
            logger.info(f"  {state}: {count:,}")
    
    def save_data(self, full_df: pd.DataFrame, sample_df: pd.DataFrame):
        """Save datasets to files."""
        logger.info("\nSaving data files...")
        
        # Create data directory
        import os
        os.makedirs('data', exist_ok=True)
        
        # Save full dataset to Parquet
        parquet_path = 'data/collections_data.parquet'
        full_df.to_parquet(parquet_path, index=False)
        logger.info(f"Full dataset saved to: {parquet_path}")
        
        # Save sample dataset to Excel
        excel_path = 'data/collections_sample_50_borrowers.xlsx'
        sample_df.to_excel(excel_path, index=False, engine='openpyxl')
        logger.info(f"Sample dataset saved to: {excel_path}")
        
        # Save data dictionary
        self._save_data_dictionary()
        
        logger.info(f"\nData files ready in 'data' directory!")
    
    def _save_data_dictionary(self):
        """Save data dictionary for reference."""
        logger.info(f"Data dictionary saved to: {dict_path}")


def main():
    """Main function to run the data generation."""
    logger.info("Collections Score Model Data Generation Started")
    logger.info("=" * 50)
    
    try:
        # Initialize generator
        generator = CollectionsDataGenerator(total_rows=100000, sample_borrowers=50)
        
        # Generate data
        full_df, sample_df = generator.generate_data()
        
        # Save data
        generator.save_data(full_df, sample_df)
        
        logger.info("Data generation completed successfully!")
        logger.info("Ready for ML model development!")
        
    except Exception as e:
        logger.error(f"Data generation failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
