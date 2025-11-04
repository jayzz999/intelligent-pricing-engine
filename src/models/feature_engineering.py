"""
Feature Engineering Module
Creates advanced features for pricing prediction
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from textblob import TextBlob
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Advanced feature engineering for pricing models
    """
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.feature_cache = {}
        
    def extract_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features from text columns"""
        logger.info("Extracting text features...")
        
        # Basic text statistics
        if 'title' in df.columns:
            df['title_char_count'] = df['title'].str.len()
            df['title_word_count'] = df['title'].str.split().str.len()
            df['title_unique_words'] = df['title'].apply(
                lambda x: len(set(str(x).split()))
            )
            df['title_uppercase_ratio'] = df['title'].apply(
                lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1)
            )
        
        if 'description' in df.columns:
            df['desc_char_count'] = df['description'].str.len()
            df['desc_word_count'] = df['description'].str.split().str.len()
            df['desc_sentence_count'] = df['description'].str.split('.').str.len()
            
            # Sentiment analysis
            df['desc_sentiment'] = df['description'].apply(
                lambda x: TextBlob(str(x)).sentiment.polarity if x else 0
            )
            df['desc_subjectivity'] = df['description'].apply(
                lambda x: TextBlob(str(x)).sentiment.subjectivity if x else 0
            )
        
        # TF-IDF features for title (top 50 features)
        if 'title' in df.columns:
            if self.tfidf_vectorizer is None:
                self.tfidf_vectorizer = TfidfVectorizer(
                    max_features=50,
                    stop_words='english',
                    ngram_range=(1, 2)
                )
                tfidf_matrix = self.tfidf_vectorizer.fit_transform(df['title'])
            else:
                tfidf_matrix = self.tfidf_vectorizer.transform(df['title'])
            
            # Add TF-IDF features to dataframe
            tfidf_features = pd.DataFrame(
                tfidf_matrix.toarray(),
                columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])]
            )
            df = pd.concat([df, tfidf_features], axis=1)
        
        return df
    
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features"""
        logger.info("Extracting temporal features...")
        
        if 'listing_date' in df.columns:
            df['listing_date'] = pd.to_datetime(df['listing_date'])
            
            df['day_of_week'] = df['listing_date'].dt.dayofweek
            df['day_of_month'] = df['listing_date'].dt.day
            df['month'] = df['listing_date'].dt.month
            df['quarter'] = df['listing_date'].dt.quarter
            df['year'] = df['listing_date'].dt.year
            
            # Cyclical encoding for day and month
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            
            # Is weekend?
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            
            # Season
            df['season'] = df['month'].apply(lambda x: (x % 12 + 3) // 3)
        
        return df
    
    def extract_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract market-based competitive features"""
        logger.info("Extracting market features...")
        
        # Category-based features
        if 'category' in df.columns and 'price' in df.columns:
            category_stats = df.groupby('category')['price'].agg([
                'mean', 'median', 'std', 'min', 'max', 'count'
            ]).add_prefix('category_price_')
            
            df = df.merge(category_stats, left_on='category', 
                         right_index=True, how='left')
            
            # Price position in category
            df['price_vs_category_mean'] = df['price'] / df['category_price_mean']
            df['price_vs_category_median'] = df['price'] / df['category_price_median']
        
        # Location-based features
        if 'location' in df.columns and 'price' in df.columns:
            location_stats = df.groupby('location')['price'].agg([
                'mean', 'median', 'count'
            ]).add_prefix('location_price_')
            
            df = df.merge(location_stats, left_on='location', 
                         right_index=True, how='left')
        
        # Brand popularity
        if 'brand' in df.columns:
            brand_counts = df['brand'].value_counts()
            df['brand_popularity'] = df['brand'].map(brand_counts)
        
        # Condition impact
        if 'condition' in df.columns and 'price' in df.columns:
            condition_stats = df.groupby('condition')['price'].mean()
            df['condition_avg_price'] = df['condition'].map(condition_stats)
        
        return df
    
    def extract_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between variables"""
        logger.info("Creating interaction features...")
        
        # Price interactions
        if 'price' in df.columns:
            if 'age' in df.columns:
                df['price_per_year'] = df['price'] / (df['age'] + 1)
            
            if 'rating' in df.columns:
                df['price_rating_ratio'] = df['price'] * df['rating']
        
        # Category-location interactions
        if 'category' in df.columns and 'location' in df.columns:
            df['category_location'] = (
                df['category'].astype(str) + '_' + df['location'].astype(str)
            )
        
        return df
    
    def extract_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract statistical aggregation features"""
        logger.info("Extracting statistical features...")
        
        # Rolling statistics for time series if applicable
        if 'listing_date' in df.columns and 'price' in df.columns:
            df = df.sort_values('listing_date')
            
            # 7-day rolling average
            df['price_rolling_7d'] = df['price'].rolling(
                window=7, min_periods=1
            ).mean()
            
            # 30-day rolling average
            df['price_rolling_30d'] = df['price'].rolling(
                window=30, min_periods=1
            ).mean()
        
        return df
    
    def select_top_features(self, df: pd.DataFrame, 
                           target_col: str = 'price',
                           top_n: int = 50) -> List[str]:
        """Select top N most important features using correlation"""
        logger.info(f"Selecting top {top_n} features...")
        
        # Calculate correlation with target
        correlations = df.corr()[target_col].abs().sort_values(ascending=False)
        
        # Remove target itself and select top N
        top_features = correlations[1:top_n+1].index.tolist()
        
        logger.info(f"Selected features: {len(top_features)}")
        return top_features
    
    def engineer_features(self, df: pd.DataFrame, 
                         fit: bool = True) -> pd.DataFrame:
        """
        Main feature engineering pipeline
        
        Args:
            df: Input dataframe
            fit: Whether to fit feature extractors
            
        Returns:
            Dataframe with engineered features
        """
        logger.info("Starting feature engineering pipeline...")
        
        # Text features
        df = self.extract_text_features(df)
        
        # Temporal features
        df = self.extract_temporal_features(df)
        
        # Market features
        df = self.extract_market_features(df)
        
        # Interaction features
        df = self.extract_interaction_features(df)
        
        # Statistical features
        df = self.extract_statistical_features(df)
        
        logger.info(f"Feature engineering complete. Total features: {len(df.columns)}")
        return df
    
    def get_feature_importance_summary(self, df: pd.DataFrame, 
                                      target: str = 'price') -> pd.DataFrame:
        """Generate feature importance summary"""
        correlations = df.corr()[target].abs().sort_values(ascending=False)
        
        summary = pd.DataFrame({
            'feature': correlations.index,
            'correlation': correlations.values
        })
        
        return summary.head(30)


if __name__ == "__main__":
    # Example usage
    engineer = FeatureEngineer()
    
    print("Feature engineering module ready!")
