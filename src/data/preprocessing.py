"""
Data Preprocessing Pipeline
Handles data cleaning, transformation, and quality assurance
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessing for classifieds listings
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.scalers = {}
        self.encoders = {}
        self.imputer = None
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from CSV or other formats"""
        logger.info(f"Loading data from {file_path}")
        
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.parquet'):
            df = pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
            
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw data:
        - Remove duplicates
        - Handle missing values
        - Remove outliers
        - Fix data types
        """
        logger.info("Starting data cleaning...")
        
        # Remove exact duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Remove rows with too many missing values (>50%)
        threshold = len(df.columns) * 0.5
        df = df.dropna(thresh=threshold)
        
        # Convert price to numeric, remove invalid prices
        if 'price' in df.columns:
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            df = df[df['price'] > 0]
            
            # Remove price outliers using IQR method
            Q1 = df['price'].quantile(0.25)
            Q3 = df['price'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            initial_rows = len(df)
            df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]
            logger.info(f"Removed {initial_rows - len(df)} price outliers")
        
        # Clean text columns
        text_columns = ['title', 'description']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('')
                df[col] = df[col].str.strip()
                df[col] = df[col].str.lower()
        
        logger.info(f"Data cleaning complete. {len(df)} records remaining")
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values using appropriate strategies"""
        logger.info("Handling missing values...")
        
        # Separate numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # For numeric: use KNN imputation
        if len(numeric_cols) > 0:
            if self.imputer is None:
                self.imputer = KNNImputer(n_neighbors=5)
                df[numeric_cols] = self.imputer.fit_transform(df[numeric_cols])
            else:
                df[numeric_cols] = self.imputer.transform(df[numeric_cols])
        
        # For categorical: use mode
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_value = df[col].mode()[0] if not df[col].mode().empty else 'unknown'
                df[col].fillna(mode_value, inplace=True)
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame, 
                          categorical_cols: List[str]) -> pd.DataFrame:
        """Encode categorical variables"""
        logger.info("Encoding categorical variables...")
        
        for col in categorical_cols:
            if col not in df.columns:
                continue
                
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col].astype(str))
            else:
                df[f'{col}_encoded'] = self.encoders[col].transform(df[col].astype(str))
        
        return df
    
    def scale_features(self, df: pd.DataFrame, 
                      numeric_cols: List[str]) -> pd.DataFrame:
        """Scale numeric features"""
        logger.info("Scaling numeric features...")
        
        for col in numeric_cols:
            if col not in df.columns:
                continue
                
            if col not in self.scalers:
                self.scalers[col] = StandardScaler()
                df[f'{col}_scaled'] = self.scalers[col].fit_transform(df[[col]])
            else:
                df[f'{col}_scaled'] = self.scalers[col].transform(df[[col]])
        
        return df
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create useful derived features"""
        logger.info("Creating derived features...")
        
        # Age of listing (if date available)
        if 'listing_date' in df.columns:
            df['listing_date'] = pd.to_datetime(df['listing_date'])
            df['days_since_listing'] = (pd.Timestamp.now() - df['listing_date']).dt.days
        
        # Price per unit (if applicable)
        if 'price' in df.columns and 'quantity' in df.columns:
            df['price_per_unit'] = df['price'] / df['quantity'].replace(0, 1)
        
        # Text length features
        if 'title' in df.columns:
            df['title_length'] = df['title'].str.len()
            df['title_word_count'] = df['title'].str.split().str.len()
        
        if 'description' in df.columns:
            df['description_length'] = df['description'].str.len()
            df['description_word_count'] = df['description'].str.split().str.len()
        
        return df
    
    def get_feature_statistics(self, df: pd.DataFrame) -> Dict:
        """Generate feature statistics for monitoring"""
        stats = {
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'numeric_summary': df.describe().to_dict(),
        }
        return stats
    
    def preprocess(self, df: pd.DataFrame, 
                   fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """
        Main preprocessing pipeline
        
        Args:
            df: Input dataframe
            fit: Whether to fit preprocessors (True for training, False for inference)
        
        Returns:
            Preprocessed dataframe and statistics
        """
        logger.info("Starting full preprocessing pipeline...")
        
        # Step 1: Clean data
        df = self.clean_data(df)
        
        # Step 2: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 3: Create derived features
        df = self.create_derived_features(df)
        
        # Step 4: Encode categorical variables
        categorical_cols = ['category', 'condition', 'location', 'brand']
        df = self.encode_categorical(df, categorical_cols)
        
        # Step 5: Scale numeric features
        numeric_cols = ['price', 'age', 'rating']
        df = self.scale_features(df, numeric_cols)
        
        # Step 6: Get statistics
        stats = self.get_feature_statistics(df)
        
        logger.info("Preprocessing complete!")
        return df, stats


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    
    # Load sample data
    # df = preprocessor.load_data('data/raw/sample_listings.csv')
    
    # Preprocess
    # df_processed, stats = preprocessor.preprocess(df, fit=True)
    
    # Save processed data
    # df_processed.to_csv('data/processed/processed_listings.csv', index=False)
    
    print("Data preprocessing module ready!")
