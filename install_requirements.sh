#!/bin/bash
# Installation script for PyCaret project
# This installs packages step-by-step to avoid dependency conflicts

echo "Step 1: Upgrading pip..."
pip install --upgrade pip

echo "Step 2: Installing PyCaret (this will install its dependencies)..."
pip install pycaret==3.3.1

echo "Step 3: Installing additional packages..."
pip install yfinance seaborn jupyter ipython

echo "Installation complete!"
echo "Verify installation with: pip list | grep pycaret"

