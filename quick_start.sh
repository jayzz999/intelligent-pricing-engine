#!/bin/bash

# Quick Start Script for Intelligence Pricing Engine
# This script sets up the development environment and runs the application

set -e

echo "================================================"
echo "Intelligence Pricing Engine - Quick Start"
echo "================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then 
    echo -e "${RED}Error: Python 3.10+ is required. You have $python_version${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python version OK: $python_version${NC}"
echo ""

# Create virtual environment
echo "Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${YELLOW}Virtual environment already exists${NC}"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo ""

# Create necessary directories
echo "Creating project directories..."
mkdir -p data/raw data/processed models/saved logs
echo -e "${GREEN}✓ Directories created${NC}"
echo ""

# Set up environment variables
echo "Setting up environment variables..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${YELLOW}⚠ Please edit .env file with your configuration${NC}"
else
    echo -e "${YELLOW}.env file already exists${NC}"
fi
echo ""

# Download NLTK data (for text processing)
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
echo -e "${GREEN}✓ NLTK data downloaded${NC}"
echo ""

echo "================================================"
echo -e "${GREEN}Setup Complete!${NC}"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your configuration"
echo "2. Download or prepare your dataset in data/raw/"
echo "3. Run the training pipeline:"
echo "   python src/models/train_model.py"
echo ""
echo "4. Start the API server:"
echo "   uvicorn src.api.main:app --reload"
echo ""
echo "5. Visit http://localhost:8000/docs for API documentation"
echo ""
echo "For more information, see README.md"
echo ""
