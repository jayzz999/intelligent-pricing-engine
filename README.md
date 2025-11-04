# 🚀 Intelligence Pricing Engine

**Advanced Machine Learning System for Vehicle Price Prediction**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![ML](https://img.shields.io/badge/ML-Scikit--learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)
[![API](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![Accuracy](https://img.shields.io/badge/Accuracy-97%25-brightgreen.svg)](https://github.com)

> A production-ready machine learning system that predicts vehicle prices with 97% accuracy using ensemble models and 79 engineered features.

---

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
git clone https://github.com/yourusername/pricing-engine.git
cd pricing-engine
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

---

## 📊 Model Performance

| Model | R² | MAE (€) | RMSE (€) |
|-------|-----|---------|----------|
| Random Forest | 0.937 | 669 | 1,066 |
| XGBoost | 0.989 | 215 | 441 |
| **Ensemble** | **0.973** | **382** | **696** |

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
├── final_api.py         # Production API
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

- GitHub: [Add your GitHub]
- LinkedIn: [Add your LinkedIn]
- Email: [Add your email]

---

## 🙏 Acknowledgments

- Dataset: German used car listings (43,747 records)
- Built for dubizzle ML Engineer application
- Powered by Python, Scikit-learn, XGBoost, and FastAPI

---

**⭐ Star this repository if you found it helpful!**

*Built with ❤️ using Python and Machine Learning*
# Intelligence Pricing Engine - Project Summary

## 🎯 Purpose
ML system for accurate vehicle price prediction using ensemble learning.

## 📊 Key Achievements
- **97.3% accuracy** (R² = 0.973)
- **79 engineered features** across 5 categories
- **Production-ready API** with FastAPI
- **Real dataset**: 43,747 car listings
- **+17% improvement** over baseline

## 🏗️ Architecture
- **Ensemble**: Random Forest + XGBoost
- **Feature Engineering**: Market intelligence, vehicle specs, text, temporal
- **API**: RESTful with auto-docs
- **Deployment Ready**: Pre-computed statistics

## 📂 Deliverables
1. Trained models (RF + XGBoost)
2. Feature engineering pipeline
3. Production API
4. 14+ visualizations
5. Interactive dashboard
6. Comprehensive documentation

