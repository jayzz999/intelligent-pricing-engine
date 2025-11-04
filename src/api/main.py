"""
FastAPI Application for Pricing Prediction
Production-ready REST API with async support
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, List
import numpy as np
import pandas as pd
from datetime import datetime
import logging
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.train_model import PricingModel
from data.preprocessing import DataPreprocessor
from models.feature_engineering import FeatureEngineer

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Intelligence Pricing Engine API",
    description="ML-powered dynamic pricing predictions for classifieds marketplace",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances
pricing_model = None
preprocessor = None
feature_engineer = None


# Pydantic models for request/response
class ListingInput(BaseModel):
    """Input schema for pricing prediction"""
    
    title: str = Field(..., description="Listing title")
    description: str = Field(..., description="Listing description")
    category: str = Field(..., description="Product category")
    condition: str = Field(..., description="Item condition (new, used, refurbished)")
    brand: Optional[str] = Field(None, description="Brand name")
    location: str = Field(..., description="Location/city")
    age: Optional[int] = Field(None, description="Item age in months", ge=0)
    rating: Optional[float] = Field(None, description="Seller rating", ge=0, le=5)
    quantity: Optional[int] = Field(1, description="Quantity available", ge=1)
    
    @validator('condition')
    def validate_condition(cls, v):
        allowed = ['new', 'used', 'refurbished', 'like new']
        if v.lower() not in allowed:
            raise ValueError(f"Condition must be one of {allowed}")
        return v.lower()
    
    class Config:
        schema_extra = {
            "example": {
                "title": "iPhone 13 Pro 128GB - Excellent Condition",
                "description": "Barely used iPhone 13 Pro in perfect condition with original box and accessories",
                "category": "electronics",
                "condition": "used",
                "brand": "Apple",
                "location": "Dubai",
                "age": 6,
                "rating": 4.8,
                "quantity": 1
            }
        }


class PricePrediction(BaseModel):
    """Output schema for pricing prediction"""
    
    predicted_price: float = Field(..., description="Predicted optimal price")
    confidence_lower: float = Field(..., description="Lower bound of 95% confidence interval")
    confidence_upper: float = Field(..., description="Upper bound of 95% confidence interval")
    confidence_score: float = Field(..., description="Prediction confidence (0-1)")
    price_category: str = Field(..., description="Price category (budget, mid-range, premium)")
    recommendations: List[str] = Field(..., description="Pricing recommendations")
    market_position: str = Field(..., description="Position relative to market")
    timestamp: str = Field(..., description="Prediction timestamp")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    version: str
    timestamp: str


# Startup event
@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global pricing_model, preprocessor, feature_engineer
    
    logger.info("Loading models...")
    
    try:
        # Initialize model components
        pricing_model = PricingModel()
        preprocessor = DataPreprocessor()
        feature_engineer = FeatureEngineer()
        
        # In production, load pre-trained models
        # pricing_model.load_models('models/saved')
        
        logger.info("Models loaded successfully!")
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        # Don't fail startup, but log the error


# API Routes
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Intelligence Pricing Engine API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=pricing_model is not None,
        version="1.0.0",
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=PricePrediction, tags=["Prediction"])
async def predict_price(listing: ListingInput):
    """
    Predict optimal price for a listing
    
    Returns:
        PricePrediction with price estimate and confidence intervals
    """
    try:
        logger.info(f"Prediction request for: {listing.title}")
        
        # Convert input to DataFrame
        input_data = pd.DataFrame([listing.dict()])
        
        # Add listing date (current date)
        input_data['listing_date'] = datetime.now()
        
        # Preprocess data
        input_data, _ = preprocessor.preprocess(input_data, fit=False)
        
        # Engineer features
        input_data = feature_engineer.engineer_features(input_data, fit=False)
        
        # Select only required features (matching training)
        # In production, load feature names from saved model
        # input_data = input_data[pricing_model.feature_names]
        
        # Make prediction
        prediction_result = pricing_model.predict(
            input_data.values,
            return_confidence=True
        )
        
        predicted_price = float(prediction_result['predictions'][0])
        lower_bound = float(prediction_result['confidence_lower'][0])
        upper_bound = float(prediction_result['confidence_upper'][0])
        uncertainty = float(prediction_result['uncertainty'][0])
        
        # Calculate confidence score
        confidence_score = 1.0 - min(uncertainty / predicted_price, 1.0)
        
        # Determine price category
        if predicted_price < 100:
            price_category = "budget"
        elif predicted_price < 500:
            price_category = "mid-range"
        else:
            price_category = "premium"
        
        # Generate recommendations
        recommendations = []
        
        if confidence_score < 0.7:
            recommendations.append("Add more details to improve price accuracy")
        
        if listing.condition == "new" and predicted_price < 300:
            recommendations.append("Consider highlighting 'brand new' status")
        
        if len(listing.description) < 50:
            recommendations.append("Expand description for better visibility")
        
        # Market position
        range_pct = (upper_bound - lower_bound) / predicted_price * 100
        if range_pct < 20:
            market_position = "stable"
        elif range_pct < 40:
            market_position = "moderate_variance"
        else:
            market_position = "high_variance"
        
        return PricePrediction(
            predicted_price=round(predicted_price, 2),
            confidence_lower=round(lower_bound, 2),
            confidence_upper=round(upper_bound, 2),
            confidence_score=round(confidence_score, 2),
            price_category=price_category,
            recommendations=recommendations,
            market_position=market_position,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/batch-predict", tags=["Prediction"])
async def batch_predict(listings: List[ListingInput]):
    """
    Predict prices for multiple listings
    
    Returns:
        List of price predictions
    """
    try:
        logger.info(f"Batch prediction request for {len(listings)} listings")
        
        predictions = []
        for listing in listings:
            try:
                pred = await predict_price(listing)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting for listing: {str(e)}")
                predictions.append(None)
        
        return {
            "total_listings": len(listings),
            "successful_predictions": sum(1 for p in predictions if p is not None),
            "predictions": predictions
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/model-info", tags=["Model"])
async def get_model_info():
    """Get information about loaded models"""
    if pricing_model is None:
        return {"error": "Model not loaded"}
    
    return {
        "model_type": "Ensemble (XGBoost + Random Forest + Neural Network)",
        "feature_count": len(pricing_model.feature_names) if pricing_model.feature_names else 0,
        "metrics": pricing_model.metrics_history[-1] if pricing_model.metrics_history else None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/feature-importance", tags=["Model"])
async def get_feature_importance(top_n: int = 20):
    """Get feature importance scores"""
    if pricing_model is None or not pricing_model.models:
        raise HTTPException(status_code=400, detail="Model not trained")
    
    try:
        importance_df = pricing_model.get_feature_importance(top_n=top_n)
        return {
            "features": importance_df.to_dict('records'),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting feature importance: {str(e)}"
        )


# Run with: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
