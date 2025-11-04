"""
Advanced Feature Engineering Module
Implements sophisticated feature extraction techniques
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import re
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureEngineer:
    """
    Advanced feature engineering for vehicle pricing
    """
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.svd = None
        self.fitted = False
        
    def extract_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced features from text columns"""
        print("📝 Extracting text features...")
        
        # Combine title and description for rich text features
        df['full_text'] = (
            df['title'].fillna('') + ' ' + 
            df['description'].fillna('') + ' ' +
            df['brand'].fillna('').astype(str)
        )
        
        # Basic text statistics
        df['text_length'] = df['full_text'].str.len()
        df['word_count'] = df['full_text'].str.split().str.len()
        df['avg_word_length'] = df['text_length'] / (df['word_count'] + 1)
        df['uppercase_ratio'] = df['full_text'].apply(
            lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
        )
        
        # Keyword extraction - specific terms that indicate value
        premium_keywords = [
            'new', 'perfect', 'excellent', 'mint', 'original', 
            'maintained', 'service', 'warranty', 'automatic', 'leather',
            'navigation', 'panorama', 'sport', 'premium'
        ]
        
        negative_keywords = [
            'damage', 'accident', 'repair', 'rust', 'scratch',
            'problem', 'issue', 'broken', 'fix'
        ]
        
        # Count premium and negative keywords
        df['premium_keyword_count'] = df['full_text'].apply(
            lambda x: sum(1 for word in premium_keywords if word in x.lower())
        )
        df['negative_keyword_count'] = df['full_text'].apply(
            lambda x: sum(1 for word in negative_keywords if word in x.lower())
        )
        
        # Keyword ratio (premium vs negative)
        df['keyword_sentiment'] = (
            df['premium_keyword_count'] - df['negative_keyword_count']
        )
        
        # TF-IDF Features (dimensionality reduction)
        if not self.fitted:
            print("   Training TF-IDF vectorizer...")
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words=None,
                ngram_range=(1, 2),
                min_df=5
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(df['full_text'])
            
            # Use SVD to reduce to 20 dimensions
            self.svd = TruncatedSVD(n_components=20, random_state=42)
            tfidf_reduced = self.svd.fit_transform(tfidf_matrix)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(df['full_text'])
            tfidf_reduced = self.svd.transform(tfidf_matrix)
        
        # Add TF-IDF features to dataframe
        for i in range(20):
            df[f'tfidf_component_{i}'] = tfidf_reduced[:, i]
        
        print(f"   ✓ Created {20 + 7} text features")
        return df
    
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features"""
        print("📅 Extracting temporal features...")
        
        if 'listing_date' not in df.columns or df['listing_date'].isna().all():
            print("   ⚠️ No listing_date, using current date")
            df['listing_date'] = pd.Timestamp.now()
        
        df['listing_date'] = pd.to_datetime(df['listing_date'], errors='coerce')
        
        # Time components
        df['list_year'] = df['listing_date'].dt.year
        df['list_month'] = df['listing_date'].dt.month
        df['list_day_of_week'] = df['listing_date'].dt.dayofweek
        df['list_day_of_month'] = df['listing_date'].dt.day
        df['list_quarter'] = df['listing_date'].dt.quarter
        
        # Cyclical encoding for seasonality
        df['month_sin'] = np.sin(2 * np.pi * df['list_month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['list_month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['list_day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['list_day_of_week'] / 7)
        
        # Is weekend listing
        df['is_weekend'] = (df['list_day_of_week'] >= 5).astype(int)
        
        # Season (important for car sales)
        df['season'] = df['list_month'].apply(
            lambda x: (x % 12 + 3) // 3
        )
        
        print(f"   ✓ Created 12 temporal features")
        return df
    
    def extract_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract competitive market features"""
        print("📊 Extracting market intelligence features...")
        
        # Price statistics by brand
        brand_stats = df.groupby('brand')['price'].agg([
            'mean', 'median', 'std', 'min', 'max', 'count'
        ]).add_prefix('brand_price_')
        df = df.merge(brand_stats, left_on='brand', right_index=True, how='left')
        
        # Position relative to brand average
        df['price_vs_brand_mean'] = df['price'] / (df['brand_price_mean'] + 1)
        df['price_vs_brand_median'] = df['price'] / (df['brand_price_median'] + 1)
        
        # Vehicle type statistics
        vtype_stats = df.groupby('vehicleType')['price'].agg([
            'mean', 'median', 'count'
        ]).add_prefix('vtype_price_')
        df = df.merge(vtype_stats, left_on='vehicleType', right_index=True, how='left')
        
        # Brand popularity/market share
        brand_counts = df['brand'].value_counts()
        df['brand_popularity'] = df['brand'].map(brand_counts)
        df['brand_market_share'] = df['brand_popularity'] / len(df)
        
        # Competitive features by segment
        df['segment'] = df['vehicleType'].astype(str) + '_' + df['brand'].astype(str)
        segment_counts = df['segment'].value_counts()
        df['segment_competition'] = df['segment'].map(segment_counts)
        
        print(f"   ✓ Created 15 market intelligence features")
        return df
    
    def extract_vehicle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract domain-specific vehicle features"""
        print("🚗 Extracting vehicle-specific features...")
        
        # Age-related features
        df['age_squared'] = df['age'] ** 2
        df['is_new'] = (df['age'] <= 1).astype(int)
        df['is_old'] = (df['age'] >= 15).astype(int)
        
        # Power-related features
        df['power_per_age'] = df['powerPS'] / (df['age'] + 1)
        df['is_high_power'] = (df['powerPS'] >= 200).astype(int)
        df['is_low_power'] = (df['powerPS'] <= 100).astype(int)
        
        # Mileage features
        df['odometer_per_age'] = df['odometer'] / (df['age'] + 1)
        df['is_low_mileage'] = (df['odometer'] < 50000).astype(int)
        df['is_high_mileage'] = (df['odometer'] > 150000).astype(int)
        
        # Expected vs actual mileage (avg 15k km/year)
        df['expected_mileage'] = df['age'] * 15000
        df['mileage_deviation'] = df['odometer'] - df['expected_mileage']
        df['mileage_deviation_pct'] = df['mileage_deviation'] / (df['expected_mileage'] + 1)
        
        # Power-to-weight proxies (using vehicle type as proxy)
        vtype_weight_map = {
            'kleinwagen': 1000, 'limousine': 1400, 'kombi': 1500,
            'cabrio': 1300, 'coupe': 1400, 'suv': 1800,
            'bus': 2000, 'andere': 1400
        }
        df['estimated_weight'] = df['vehicleType'].map(vtype_weight_map).fillna(1400)
        df['power_to_weight'] = df['powerPS'] / df['estimated_weight']
        
        # Gearbox premium (automatic usually costs more)
        df['is_automatic'] = (df['gearbox'] == 'automatik').astype(int)
        
        # Fuel efficiency proxies
        fuel_efficiency = {
            'benzin': 1.0, 'diesel': 0.8, 'lpg': 0.9,
            'cng': 0.85, 'elektro': 0.3, 'hybrid': 0.6
        }
        df['fuel_efficiency_score'] = df['fuelType'].map(fuel_efficiency).fillna(1.0)
        
        print(f"   ✓ Created 18 vehicle-specific features")
        return df
    
    def extract_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between key variables"""
        print("🔗 Creating interaction features...")
        
        # Age × Power interactions
        df['age_power_interaction'] = df['age'] * df['powerPS']
        
        # Age × Mileage interactions
        df['age_mileage_interaction'] = df['age'] * df['odometer']
        
        # Brand × Vehicle Type (already have segment)
        # Brand × Power tier
        df['power_tier'] = pd.cut(df['powerPS'], bins=[0, 100, 150, 200, 1000], labels=[1, 2, 3, 4])
        df['brand_power_segment'] = df['brand'].astype(str) + '_' + df['power_tier'].astype(str)
        brand_power_stats = df.groupby('brand_power_segment')['price'].mean()
        df['brand_power_avg_price'] = df['brand_power_segment'].map(brand_power_stats)
        
        # Automatic × Power (automatic premium varies by power)
        df['auto_power_interaction'] = df['is_automatic'] * df['powerPS']
        
        print(f"   ✓ Created 5 interaction features")
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering"""
        print("\n" + "="*70)
        print("🔧 ADVANCED FEATURE ENGINEERING PIPELINE")
        print("="*70)
        
        df = df.copy()
        
        # Extract all feature types
        df = self.extract_text_features(df)
        df = self.extract_temporal_features(df)
        df = self.extract_market_features(df)
        df = self.extract_vehicle_features(df)
        df = self.extract_interaction_features(df)
        
        self.fitted = True
        
        # Count total engineered features
        original_cols = ['price', 'brand', 'vehicleType', 'yearOfRegistration', 
                        'gearbox', 'powerPS', 'fuelType', 'odometer']
        new_features = [col for col in df.columns if col not in original_cols]
        
        print("\n" + "="*70)
        print(f"✅ FEATURE ENGINEERING COMPLETE")
        print(f"   Total features created: {len(new_features)}")
        print(f"   Original columns: {len(original_cols)}")
        print(f"   Total columns: {len(df.columns)}")
        print("="*70)
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted transformers"""
        if not self.fitted:
            raise ValueError("Must call fit_transform first!")
        
        df = df.copy()
        df = self.extract_text_features(df)
        df = self.extract_temporal_features(df)
        df = self.extract_market_features(df)
        df = self.extract_vehicle_features(df)
        df = self.extract_interaction_features(df)
        
        return df