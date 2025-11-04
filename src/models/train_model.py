"""
Model Training Module
Implements ensemble of XGBoost, Random Forest, and Neural Networks
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import json
import logging
from typing import Dict, Tuple, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PricingModel:
    """
    Ensemble pricing prediction model
    """
    
    def __init__(self, model_config: Dict = None):
        self.config = model_config or self._default_config()
        self.models = {}
        self.meta_model = None
        self.feature_names = None
        self.metrics_history = []
        
    @staticmethod
    def _default_config() -> Dict:
        """Default model configuration"""
        return {
            'xgboost': {
                'n_estimators': 500,
                'learning_rate': 0.05,
                'max_depth': 8,
                'min_child_weight': 3,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
            },
            'random_forest': {
                'n_estimators': 300,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
            },
            'neural_net': {
                'hidden_layers': [256, 128, 64],
                'dropout_rate': 0.3,
                'learning_rate': 0.001,
                'batch_size': 32,
                'epochs': 50,
            }
        }
    
    def build_xgboost_model(self) -> xgb.XGBRegressor:
        """Build XGBoost model"""
        logger.info("Building XGBoost model...")
        
        model = xgb.XGBRegressor(
            **self.config['xgboost'],
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        
        return model
    
    def build_random_forest_model(self) -> RandomForestRegressor:
        """Build Random Forest model"""
        logger.info("Building Random Forest model...")
        
        model = RandomForestRegressor(
            **self.config['random_forest'],
            random_state=42,
            n_jobs=-1
        )
        
        return model
    
    def build_neural_network(self, input_dim: int) -> keras.Model:
        """Build Neural Network model"""
        logger.info("Building Neural Network model...")
        
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(input_dim,)))
        
        # Hidden layers
        for units in self.config['neural_net']['hidden_layers']:
            model.add(layers.Dense(units, activation='relu'))
            model.add(layers.Dropout(self.config['neural_net']['dropout_rate']))
            model.add(layers.BatchNormalization())
        
        # Output layer
        model.add(layers.Dense(1))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.config['neural_net']['learning_rate']
            ),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_base_models(self, X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Train all base models"""
        logger.info("Training base models...")
        
        # XGBoost
        logger.info("Training XGBoost...")
        self.models['xgboost'] = self.build_xgboost_model()
        self.models['xgboost'].fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False
        )
        
        # Random Forest
        logger.info("Training Random Forest...")
        self.models['random_forest'] = self.build_random_forest_model()
        self.models['random_forest'].fit(X_train, y_train)
        
        # Neural Network
        logger.info("Training Neural Network...")
        self.models['neural_net'] = self.build_neural_network(X_train.shape[1])
        
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        self.models['neural_net'].fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['neural_net']['epochs'],
            batch_size=self.config['neural_net']['batch_size'],
            callbacks=[early_stop],
            verbose=0
        )
        
        # Evaluate base models
        scores = {}
        for name, model in self.models.items():
            if name == 'neural_net':
                y_pred = model.predict(X_val, verbose=0).flatten()
            else:
                y_pred = model.predict(X_val)
            
            scores[name] = {
                'mae': mean_absolute_error(y_val, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                'r2': r2_score(y_val, y_pred),
                'mape': np.mean(np.abs((y_val - y_pred) / y_val)) * 100
            }
            
            logger.info(f"{name} - MAE: {scores[name]['mae']:.2f}, "
                       f"R2: {scores[name]['r2']:.4f}, "
                       f"MAPE: {scores[name]['mape']:.2f}%")
        
        return scores
    
    def build_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Build stacking ensemble model"""
        logger.info("Building ensemble model...")
        
        # Use trained models as base estimators
        estimators = [
            ('xgb', self.models['xgboost']),
            ('rf', self.models['random_forest'])
        ]
        
        # Meta-learner
        self.meta_model = StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=0.1),
            cv=5
        )
        
        self.meta_model.fit(X_train, y_train)
        logger.info("Ensemble model built successfully!")
    
    def train(self, X: pd.DataFrame, y: pd.Series,
             test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """
        Complete training pipeline
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of test set
            val_size: Proportion of validation set from training data
            
        Returns:
            Dictionary with training metrics
        """
        logger.info("Starting model training pipeline...")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42
        )
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        
        # Train base models
        base_scores = self.train_base_models(
            X_train.values, y_train.values,
            X_val.values, y_val.values
        )
        
        # Build ensemble
        self.build_ensemble(X_train.values, y_train.values)
        
        # Final evaluation on test set
        y_pred = self.meta_model.predict(X_test.values)
        
        test_metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        logger.info("\n" + "="*50)
        logger.info("FINAL ENSEMBLE TEST METRICS:")
        logger.info(f"MAE: ${test_metrics['mae']:.2f}")
        logger.info(f"RMSE: ${test_metrics['rmse']:.2f}")
        logger.info(f"R²: {test_metrics['r2']:.4f}")
        logger.info(f"MAPE: {test_metrics['mape']:.2f}%")
        logger.info("="*50)
        
        # Store metrics
        self.metrics_history.append({
            'timestamp': pd.Timestamp.now().isoformat(),
            'base_models': base_scores,
            'ensemble': test_metrics
        })
        
        return {
            'base_models': base_scores,
            'ensemble': test_metrics
        }
    
    def predict(self, X: np.ndarray, 
                return_confidence: bool = True) -> Dict:
        """
        Make predictions with confidence intervals
        
        Args:
            X: Feature matrix
            return_confidence: Whether to return confidence intervals
            
        Returns:
            Dictionary with predictions and optional confidence intervals
        """
        # Ensemble prediction
        ensemble_pred = self.meta_model.predict(X)
        
        result = {
            'predictions': ensemble_pred
        }
        
        if return_confidence:
            # Get predictions from all base models
            xgb_pred = self.models['xgboost'].predict(X)
            rf_pred = self.models['random_forest'].predict(X)
            nn_pred = self.models['neural_net'].predict(X, verbose=0).flatten()
            
            # Calculate standard deviation as measure of uncertainty
            all_preds = np.array([xgb_pred, rf_pred, nn_pred])
            std = np.std(all_preds, axis=0)
            
            result['confidence_lower'] = ensemble_pred - 1.96 * std
            result['confidence_upper'] = ensemble_pred + 1.96 * std
            result['uncertainty'] = std
        
        return result
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get feature importance from XGBoost model"""
        if 'xgboost' not in self.models:
            logger.warning("XGBoost model not trained yet")
            return pd.DataFrame()
        
        importance = self.models['xgboost'].feature_importances_
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance.head(top_n)
    
    def save_models(self, save_dir: str) -> None:
        """Save all models to disk"""
        logger.info(f"Saving models to {save_dir}")
        
        # Save sklearn models
        joblib.dump(self.models['xgboost'], f'{save_dir}/xgboost_model.pkl')
        joblib.dump(self.models['random_forest'], f'{save_dir}/rf_model.pkl')
        joblib.dump(self.meta_model, f'{save_dir}/ensemble_model.pkl')
        
        # Save Keras model
        self.models['neural_net'].save(f'{save_dir}/neural_net_model.h5')
        
        # Save feature names and config
        with open(f'{save_dir}/feature_names.json', 'w') as f:
            json.dump(self.feature_names, f)
        
        with open(f'{save_dir}/model_config.json', 'w') as f:
            json.dump(self.config, f)
        
        # Save metrics history
        with open(f'{save_dir}/metrics_history.json', 'w') as f:
            json.dump(self.metrics_history, f)
        
        logger.info("All models saved successfully!")
    
    def load_models(self, load_dir: str) -> None:
        """Load all models from disk"""
        logger.info(f"Loading models from {load_dir}")
        
        # Load sklearn models
        self.models['xgboost'] = joblib.load(f'{load_dir}/xgboost_model.pkl')
        self.models['random_forest'] = joblib.load(f'{load_dir}/rf_model.pkl')
        self.meta_model = joblib.load(f'{load_dir}/ensemble_model.pkl')
        
        # Load Keras model
        self.models['neural_net'] = keras.models.load_model(
            f'{load_dir}/neural_net_model.h5'
        )
        
        # Load feature names and config
        with open(f'{load_dir}/feature_names.json', 'r') as f:
            self.feature_names = json.load(f)
        
        with open(f'{load_dir}/model_config.json', 'r') as f:
            self.config = json.load(f)
        
        logger.info("All models loaded successfully!")


if __name__ == "__main__":
    # Example usage
    print("Pricing model module ready!")
