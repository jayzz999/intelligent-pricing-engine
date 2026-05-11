# 🚀 Intelligent Marketplace Pricing Engine

**Production-ready ML system for marketplace vehicle price prediction using feature engineering, XGBoost, Random Forest, and FastAPI.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![ML](https://img.shields.io/badge/ML-Scikit--learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)
[![API](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![Accuracy](https://img.shields.io/badge/Accuracy-97%25-brightgreen.svg)](https://github.com)

> A production-ready marketplace pricing and ranking ML system for dubizzle-style listings.

---

## Marketplace Relevance

Online marketplaces such as dubizzle and Bayut depend on accurate pricing intelligence to improve buyer trust, seller guidance, search quality, and listing conversion.

This project simulates a real-world marketplace ML pricing system by predicting fair vehicle prices from structured listing attributes, engineered market features, and text-based signals.

Potential marketplace applications include:

- Seller price recommendation before publishing a listing
- Detection of overpriced or underpriced listings
- Search ranking based on price fairness
- Buyer trust scoring
- Pricing insights dashboards for marketplace operations teams
- Lead quality improvement by surfacing competitively priced listings

## Listing Intelligence Layer

Beyond price prediction, the system calculates a price fairness score that can be used for marketplace ranking and trust signals.

```python
price_fairness_score = 1 - abs(actual_price - predicted_price) / predicted_price
```

Listings are categorized as:

- Great Deal
- Fair Price
- Overpriced
- Suspiciously Underpriced

This enables search and recommendation systems to prioritize competitively priced listings and flag unusual pricing behavior.

## Business Impact

This system is designed for marketplace use cases where pricing accuracy affects seller success, buyer trust, and listing conversion.

Possible business impact:

- Helps sellers choose competitive prices
- Improves buyer confidence through fair-price indicators
- Supports search ranking using pricing intelligence
- Flags abnormal listings for review
- Reduces manual pricing analysis for operations teams

## Abnormal Listing Detection

The system includes a rule-based abnormal pricing detector to flag listings that may require review.

Examples:

- Suspiciously underpriced listings
- Overpriced listings
- Unusual price-to-mileage combinations
- Listings far outside expected category range

## 📊 Key Results

| Metric | Value | Description |
|--------|-------|-------------|
| **R² Score** | 0.973 | 97.3% accuracy on test set |
| **MAE** | €382 | Mean Absolute Error |
| **Training Data** | 43,747 | Real car listings |
| **Features** | 79 | Engineered features |
| **Models** | 2 | Random Forest + XGBoost |
| **Improvement** | +17% | Over baseline model |

---

## ✨ Features

### 🎯 **Advanced ML Pipeline**
- **Ensemble Learning**: Random Forest + XGBoost with weighted averaging
- **Feature Engineering**: 79+ features across 5 categories
- **No Data Leakage**: Proper train/test split and validation
- **Production Ready**: Pre-computed statistics for real-time inference

### 📊 **Feature Categories**
1. **Market Intelligence (75.6%)** - Brand statistics, price positioning, market trends
2. **Vehicle Specifications (18.4%)** - Age, power, mileage, depreciation
3. **Text Features (6.0%)** - TF-IDF vectorization, sentiment analysis
4. **Temporal Features** - Seasonality, cyclical patterns
5. **Interaction Features** - Complex feature combinations

### 🚀 **Production API**
- FastAPI with automatic documentation
- RESTful endpoints with Pydantic validation
- Real-time predictions (<100ms)
- Comprehensive error handling
- Marketplace ranking endpoint for price fairness and trust signals

---

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.11+
pip (Python package manager)
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/jayzz999/pricing-engine-project.git
cd pricing-engine-project
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Running the API

```bash
python final_api.py
```

Visit: `http://localhost:8000/docs` for interactive API documentation

---

## 💻 Usage Examples

### Python Example

```python
import requests

vehicle = {
    "brand": "bmw",
    "vehicle_type": "limousine",
    "year": 2015,
    "gearbox": "automatik",
    "power_ps": 150,
    "fuel_type": "benzin",
    "odometer": 80000
}

response = requests.post("http://localhost:8000/predict", json=vehicle)
result = response.json()
print(f"Predicted Price: €{result['predicted_price']:,.2f}")
```

### Response Example

```json
{
  "predicted_price": 10348.73,
  "confidence_lower": 8534.21,
  "confidence_upper": 12163.26,
  "confidence_score": 0.883,
  "price_category": "premium"
}
```

### Listing Ranking Example

```python
ranking_payload = {
    "brand": "bmw",
    "vehicle_type": "limousine",
    "year": 2015,
    "gearbox": "automatik",
    "power_ps": 150,
    "fuel_type": "benzin",
    "odometer": 80000,
    "listed_price": 9800,
    "description": "Clean BMW limousine with full service history"
}

response = requests.post("http://localhost:8000/rank-listing", json=ranking_payload)
print(response.json())
```

### Ranking Response Example

```json
{
  "predicted_price": 10348.73,
  "listed_price": 9800,
  "fairness_score": 0.947,
  "price_label": "Great Deal",
  "ranking_boost": 0.82,
  "recommendation": "Boost in search results",
  "abnormal_flags": [],
  "review_required": false
}
```

---

## 📊 Model Performance

| Model | R² | MAE (€) | RMSE (€) |
|-------|-----|---------|----------|
| Random Forest | 0.937 | 669 | 1,066 |
| XGBoost | 0.989 | 215 | 441 |
| **Ensemble** | **0.973** | **382** | **696** |

## Validation Strategy

To avoid data leakage and over-optimistic results, the project uses:

- Train/test split before model evaluation
- Precomputed statistics from training data only
- Separate preprocessing logic for inference
- Baseline model comparison
- Error analysis using MAE, RMSE, and R²
- Feature importance review to detect suspicious predictors

---

## 🛠️ Technology Stack

### Machine Learning
- **Scikit-learn** - Random Forest, preprocessing
- **XGBoost** - Gradient boosting
- **Pandas & NumPy** - Data manipulation

### API & Deployment
- **FastAPI** - Modern web framework
- **Uvicorn** - ASGI server
- **Pydantic** - Data validation

### Visualization
- **Matplotlib & Seaborn** - Charts and plots

---

## 📁 Project Structure

```
pricing-engine-project/
├── data/
│   ├── raw/              # Original dataset
│   └── processed/        # Cleaned data
├── models/
│   ├── saved/            # Baseline models
│   └── advanced/         # Advanced models
├── src/
│   └── models/
│       └── advanced_features.py
├── visualizations/       # Charts & dashboard
├── final_api.py         # Production API with prediction and ranking endpoints
└── requirements.txt     # Dependencies
```

---

## 📈 Visualizations

The project includes 14+ professional visualizations:

- Price distribution analysis
- Feature importance rankings
- Model performance comparison
- Prediction accuracy plots
- Interactive HTML dashboard

View all: `visualizations/dashboard.html`

---

## 👨‍💻 Author

**Jayanth Muthina**

- GitHub: [github.com/jayzz999](https://github.com/jayzz999)
- LinkedIn: [linkedin.com/in/jayanth-muthina](https://linkedin.com/in/jayanth-muthina)
- Portfolio: [jayanthmuthina.com](https://jayanthmuthina.com)

---

## 🙏 Acknowledgments

- Dataset: German used car listings (43,747 records)
- Built for dubizzle ML Engineer application
- Powered by Python, Scikit-learn, XGBoost, and FastAPI

---

**⭐ Star this repository if you found it helpful!**

*Built with ❤️ using Python and Machine Learning*
# Intelligent Marketplace Pricing Engine - Project Summary

## 🎯 Purpose
ML system for accurate vehicle price prediction, listing ranking, and marketplace trust signals using ensemble learning.

## 📊 Key Achievements
- **97.3% accuracy** (R² = 0.973)
- **79 engineered features** across 5 categories
- **Production-ready API** with FastAPI
- **Real dataset**: 43,747 car listings
- **+17% improvement** over baseline
- **Listing intelligence layer** for fairness scoring, ranking, and abnormal listing detection

## 🏗️ Architecture
- **Ensemble**: Random Forest + XGBoost
- **Feature Engineering**: Market intelligence, vehicle specs, text, temporal
- **API**: RESTful with `/predict` and `/rank-listing` endpoints
- **Deployment Ready**: Pre-computed statistics

## 📂 Deliverables
1. Trained models (RF + XGBoost)
2. Feature engineering pipeline
3. Production API
4. Listing ranking and fairness scoring layer
5. Rule-based abnormal listing detector
6. 14+ visualizations
7. Interactive dashboard
8. Comprehensive documentation
