"""
Complete pipeline: Prepare real data and train models
"""
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

print("="*70)
print("🚀 INTELLIGENCE PRICING ENGINE - COMPLETE TRAINING PIPELINE")
print("="*70)
print()

# Step 0: Setup
print("Step 0: Setting up directories...")
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('models/saved', exist_ok=True)
os.makedirs('logs', exist_ok=True)
print("✓ Directories ready")
print()

# Step 1: Load and Clean Data
print("Step 1: Loading and cleaning dataset...")
print("-" * 70)

# Note: Update this path to where you extracted the autos.csv file
# For now, we'll create instructions
data_file = 'data/raw/autos.csv'

if not os.path.exists(data_file):
    print("⚠️  Dataset not found!")
    print()
    print("Please copy your autos.csv file to: data/raw/autos.csv")
    print()
    print("On Mac, run this command in Terminal:")
    print("  cp ~/Downloads/autos.csv data/raw/")
    print()
    sys.exit(1)

# Load data
df = pd.read_csv(data_file, encoding='latin-1')
print(f"✓ Loaded {len(df):,} records")

# Clean data
print("\nCleaning data...")
initial_rows = len(df)

# 1. Clean price column (remove $ and commas, convert to numeric)
df['price'] = df['price'].astype(str).str.replace('$', '').str.replace(',', '')
df['price'] = pd.to_numeric(df['price'], errors='coerce')

# 2. Remove invalid prices (too low or too high)
df = df[(df['price'] >= 100) & (df['price'] <= 100000)]
print(f"  • Removed {initial_rows - len(df):,} records with invalid prices")

# 3. Clean year
df = df[(df['yearOfRegistration'] >= 1950) & (df['yearOfRegistration'] <= 2024)]
print(f"  • Kept only valid years (1950-2024)")

# 4. Remove missing values in key columns
key_columns = ['price', 'brand', 'vehicleType', 'yearOfRegistration']
df = df.dropna(subset=key_columns)
print(f"  • Removed records with missing key data")

# 5. Calculate age
current_year = datetime.now().year
df['age'] = current_year - df['yearOfRegistration']

# 6. Clean odometer (remove 'km' and convert)
df['odometer'] = df['odometer'].astype(str).str.replace('km', '').str.replace(',', '')
df['odometer'] = pd.to_numeric(df['odometer'], errors='coerce')
df['odometer'].fillna(df['odometer'].median(), inplace=True)

# 7. Create simplified columns for our model
df['title'] = df['name'].fillna('Car for sale')
df['description'] = 'Used ' + df['brand'].astype(str) + ' ' + df['model'].fillna('').astype(str)
df['category'] = 'vehicles'
df['condition'] = 'used'
df['location'] = 'Germany'
df['rating'] = 4.0  # Default rating
df['quantity'] = 1
df['listing_date'] = pd.to_datetime(df['dateCreated'], errors='coerce')

# 8. Select final columns
final_columns = [
    'title', 'description', 'category', 'condition', 'brand', 
    'location', 'age', 'rating', 'quantity', 'price', 
    'listing_date', 'vehicleType', 'gearbox', 'powerPS', 
    'fuelType', 'odometer'
]

df_clean = df[final_columns].copy()

print(f"\n✓ Final dataset: {len(df_clean):,} clean records")
print(f"  • Price range: ${df_clean['price'].min():.0f} - ${df_clean['price'].max():.0f}")
print(f"  • Average price: ${df_clean['price'].mean():.0f}")
print(f"  • Unique brands: {df_clean['brand'].nunique()}")
print()

# Save cleaned data
output_file = 'data/processed/listings_clean.csv'
df_clean.to_csv(output_file, index=False)
print(f"✓ Saved cleaned data to: {output_file}")
print()

# Step 2: Train Models
print("="*70)
print("Step 2: Training Machine Learning Models")
print("="*70)
print("\n⚠️  Note: Training will take 10-15 minutes...")
print("The models will learn from 50,000 real car listings!")
print()

response = input("Ready to start training? (y/n): ")
if response.lower() != 'y':
    print("Training cancelled. Run this script again when ready!")
    sys.exit(0)

print("\n" + "="*70)
print("🔄 TRAINING IN PROGRESS...")
print("="*70)
print()

# Import ML modules
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import xgboost as xgb
    import joblib
    
    print("✓ ML libraries loaded")
    
    # Prepare features
    print("\n📊 Preparing features...")
    
    # Select numeric features for simple model
    feature_cols = ['age', 'powerPS', 'odometer']
    
    # Encode categorical variables
    df_clean['brand_encoded'] = pd.Categorical(df_clean['brand']).codes
    df_clean['vehicleType_encoded'] = pd.Categorical(df_clean['vehicleType']).codes
    df_clean['gearbox_encoded'] = pd.Categorical(df_clean['gearbox'].fillna('unknown')).codes
    df_clean['fuelType_encoded'] = pd.Categorical(df_clean['fuelType'].fillna('unknown')).codes
    
    feature_cols.extend(['brand_encoded', 'vehicleType_encoded', 'gearbox_encoded', 'fuelType_encoded'])
    
    # Handle missing values
    for col in feature_cols:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    X = df_clean[feature_cols]
    y = df_clean['price']
    
    print(f"✓ Using {len(feature_cols)} features")
    print(f"✓ Training samples: {len(X):,}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n📚 Dataset split:")
    print(f"  • Training: {len(X_train):,} samples")
    print(f"  • Testing: {len(X_test):,} samples")
    
    # Train Random Forest
    print("\n🌲 Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mape = np.mean(np.abs((y_test - rf_pred) / y_test)) * 100
    
    print(f"✓ Random Forest trained!")
    print(f"  • MAE: ${rf_mae:.2f}")
    print(f"  • R²: {rf_r2:.4f}")
    print(f"  • MAPE: {rf_mape:.2f}%")
    
    # Train XGBoost
    print("\n🚀 Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    
    xgb_mae = mean_absolute_error(y_test, xgb_pred)
    xgb_r2 = r2_score(y_test, xgb_pred)
    xgb_mape = np.mean(np.abs((y_test - xgb_pred) / y_test)) * 100
    
    print(f"✓ XGBoost trained!")
    print(f"  • MAE: ${xgb_mae:.2f}")
    print(f"  • R²: {xgb_r2:.4f}")
    print(f"  • MAPE: {xgb_mape:.2f}%")
    
    # Ensemble (average predictions)
    ensemble_pred = (rf_pred + xgb_pred) / 2
    ensemble_mae = mean_absolute_error(y_test, ensemble_pred)
    ensemble_r2 = r2_score(y_test, ensemble_pred)
    ensemble_mape = np.mean(np.abs((y_test - ensemble_pred) / y_test)) * 100
    
    print("\n" + "="*70)
    print("🎯 FINAL ENSEMBLE RESULTS:")
    print("="*70)
    print(f"MAE (Mean Absolute Error): ${ensemble_mae:.2f}")
    print(f"R² Score: {ensemble_r2:.4f}")
    print(f"MAPE: {ensemble_mape:.2f}%")
    print()
    
    # Save models
    print("💾 Saving models...")
    joblib.dump(rf_model, 'models/saved/rf_model.pkl')
    joblib.dump(xgb_model, 'models/saved/xgb_model.pkl')
    joblib.dump(feature_cols, 'models/saved/feature_names.pkl')
    
    # Save category encodings
    encodings = {
        'brand': dict(enumerate(pd.Categorical(df_clean['brand']).categories)),
        'vehicleType': dict(enumerate(pd.Categorical(df_clean['vehicleType']).categories)),
        'gearbox': dict(enumerate(pd.Categorical(df_clean['gearbox'].fillna('unknown')).categories)),
        'fuelType': dict(enumerate(pd.Categorical(df_clean['fuelType'].fillna('unknown')).categories))
    }
    joblib.dump(encodings, 'models/saved/encodings.pkl')
    
    print("✓ Models saved to models/saved/")
    print()
    
    print("="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print()
    print("🎉 Your ML models are ready!")
    print()
    print("Next steps:")
    print("  1. Stop your current simple_api.py (Ctrl+C)")
    print("  2. Run: python ml_api.py")
    print("  3. Visit: http://localhost:8000/docs")
    print("  4. Test real ML predictions!")
    print()
    
except Exception as e:
    print(f"\n❌ Error during training: {str(e)}")
    print("\nMake sure all dependencies are installed:")
    print("  pip install scikit-learn xgboost joblib")
    import traceback
    traceback.print_exc()