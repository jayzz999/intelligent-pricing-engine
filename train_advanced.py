"""
Advanced Training Pipeline - FIXED (No Data Leakage)
"""
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 ADVANCED ML TRAINING - DATA LEAKAGE FIXED")
print("="*70)
print()

# Load cleaned data
print("📂 Loading cleaned dataset...")
df = pd.read_csv('data/processed/listings_clean.csv')
print(f"✓ Loaded {len(df):,} records")
print()

# First split BEFORE any feature engineering
from sklearn.model_selection import train_test_split

# Initial split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"Split: {len(train_df):,} train, {len(test_df):,} test")
print()

# Now do feature engineering separately
sys.path.append('src')
from models.advanced_features import AdvancedFeatureEngineer

print("Starting advanced feature engineering...")
print("="*70)

# Fit on training data only
engineer = AdvancedFeatureEngineer()
train_features = engineer.fit_transform(train_df)

# Transform test data (using training statistics)
test_features = engineer.transform(test_df)

print("\nFeature engineering complete!")
print(f"Training shape: {train_features.shape}")
print(f"Test shape: {test_features.shape}")
print()

# Prepare features
feature_cols = [col for col in train_features.columns if col not in [
    'price', 'title', 'description', 'full_text', 'listing_date',
    'segment', 'brand_power_segment', 'power_tier', 'name',
    'dateCrawled', 'seller', 'offerType', 'abtest', 'model',
    'monthOfRegistration', 'notRepairedDamage', 'dateCreated',
    'nrOfPictures', 'postalCode', 'lastSeen', 'category',
    'condition', 'location', 'rating', 'quantity', 'yearOfRegistration'
]]

# Prepare X and y
X_train = train_features[feature_cols].copy()
y_train = train_features['price'].copy()
X_test = test_features[feature_cols].copy()
y_test = test_features['price'].copy()

# Handle missing values
for col in X_train.columns:
    if X_train[col].dtype in ['float64', 'int64']:
        median_val = X_train[col].median()
        X_train[col].fillna(median_val, inplace=True)
        X_test[col].fillna(median_val, inplace=True)
    else:
        X_train[col].fillna('unknown', inplace=True)
        X_test[col].fillna('unknown', inplace=True)

# Encode categorical
categorical_cols = X_train.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X_train[col] = pd.Categorical(X_train[col]).codes
    X_test[col] = pd.Categorical(X_test[col]).codes

print(f"✓ Features prepared: {len(feature_cols)}")
print(f"✓ Training samples: {len(X_train):,}")
print(f"✓ Test samples: {len(X_test):,}")
print()

# Train models
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib

print("="*70)
print("🤖 TRAINING MODELS (NO DATA LEAKAGE)")
print("="*70)
print()

# Random Forest
print("🌲 Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)
rf_mape = np.mean(np.abs((y_test - rf_pred) / y_test)) * 100

print(f"✓ Random Forest:")
print(f"  • MAE: ${rf_mae:.2f}")
print(f"  • R²: {rf_r2:.4f}")
print(f"  • MAPE: {rf_mape:.2f}%")
print()

# XGBoost
print("🚀 Training XGBoost...")
xgb_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=10,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

xgb_mae = mean_absolute_error(y_test, xgb_pred)
xgb_r2 = r2_score(y_test, xgb_pred)
xgb_mape = np.mean(np.abs((y_test - xgb_pred) / y_test)) * 100

print(f"✓ XGBoost:")
print(f"  • MAE: ${xgb_mae:.2f}")
print(f"  • R²: {xgb_r2:.4f}")
print(f"  • MAPE: {xgb_mape:.2f}%")
print()

# Ensemble
ensemble_pred = (rf_pred + xgb_pred) / 2
ensemble_mae = mean_absolute_error(y_test, ensemble_pred)
ensemble_r2 = r2_score(y_test, ensemble_pred)
ensemble_mape = np.mean(np.abs((y_test - ensemble_pred) / y_test)) * 100

print("="*70)
print("🎯 FINAL RESULTS (LEAK-FREE)")
print("="*70)
print(f"MAE: ${ensemble_mae:.2f}")
print(f"R²: {ensemble_r2:.4f}")
print(f"MAPE: {ensemble_mape:.2f}%")
print()

# Compare with baseline
baseline_r2 = 0.8301
improvement = (ensemble_r2 - baseline_r2) / baseline_r2 * 100
print("📊 IMPROVEMENT OVER BASELINE:")
print(f"  Baseline R²: {baseline_r2:.4f} (7 features)")
print(f"  Advanced R²: {ensemble_r2:.4f} ({len(feature_cols)} features)")
print(f"  Improvement: {improvement:+.2f}%")
print()

# Save models
print("💾 Saving models...")
os.makedirs('models/advanced', exist_ok=True)
joblib.dump(rf_model, 'models/advanced/rf_model_advanced.pkl')
joblib.dump(xgb_model, 'models/advanced/xgb_model_advanced.pkl')
joblib.dump(feature_cols, 'models/advanced/feature_names_advanced.pkl')
joblib.dump(engineer, 'models/advanced/feature_engineer.pkl')
print("✓ Models saved!")
print()

# Feature importance
print("="*70)
print("📊 TOP 20 MOST IMPORTANT FEATURES")
print("="*70)
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

for i, row in feature_importance.head(20).iterrows():
    print(f"{row['feature']:.<50} {row['importance']:.4f}")
print()

print("="*70)
print("✅ TRAINING COMPLETE - NO DATA LEAKAGE!")
print("="*70)
print("Next: Add Neural Network Model")