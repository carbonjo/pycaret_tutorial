# PyCaret Machine Learning Project

A comprehensive PyCaret project demonstrating machine learning workflows with two different datasets:
1. **Iris Dataset** - Classification problem (predicting iris species)
2. **Stock Market Data** - Regression problem (predicting stock prices)

This project is designed for teaching and learning PyCaret through interactive Jupyter notebooks.

## Project Structure

```
pycaret/
├── data/                          # Data directory (created after running notebooks)
│   ├── iris_data.csv             # Iris dataset
│   ├── stock_market_data.csv     # Combined stock market data
│   └── [TICKER]_stock_data.csv   # Individual stock files
├── models/                        # Saved models (created after running notebooks)
│   ├── iris_classifier.pkl      # Trained classification model
│   └── stock_regressor.pkl       # Trained regression model
├── 01_Download_Data.ipynb        # Notebook: Download and prepare datasets
├── 02_Iris_Classification.ipynb  # Notebook: Classification workflow with Iris dataset
├── 03_Stock_Regression.ipynb     # Notebook: Regression workflow with stock data
├── download_data.py              # Script version (optional)
├── iris_classification.py        # Script version (optional)
├── stock_regression.py           # Script version (optional)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd pycaret
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Recommended: Using Jupyter Notebooks

This project is designed to be used with Jupyter notebooks for an interactive learning experience.

#### Step 1: Start Jupyter Notebook

```bash
jupyter notebook
```

Or if you prefer JupyterLab:

```bash
jupyter lab
```

#### Step 2: Run Notebooks in Order

1. **`01_Download_Data.ipynb`** - Download and prepare datasets
   - Downloads Iris dataset from sklearn
   - Downloads stock market data from Yahoo Finance
   - Performs feature engineering
   - Creates visualizations

2. **`02_Iris_Classification.ipynb`** - Classification workflow
   - Loads Iris dataset
   - Sets up PyCaret classification environment
   - Compares multiple classification algorithms
   - Tunes and evaluates the best model
   - Makes predictions

3. **`03_Stock_Regression.ipynb`** - Regression workflow
   - Loads stock market data
   - Prepares data for regression
   - Sets up PyCaret regression environment
   - Compares multiple regression algorithms
   - Tunes and evaluates the best model
   - Visualizes predictions

### Alternative: Using Python Scripts

If you prefer running scripts instead of notebooks:

```bash
# Download data
python download_data.py

# Run classification
python iris_classification.py

# Run regression
python stock_regression.py
```

## Datasets

### Iris Dataset
- **Source**: sklearn.datasets (originally from UCI ML Repository)
- **Type**: Classification
- **Features**: Sepal length, Sepal width, Petal length, Petal width
- **Target**: Species (setosa, versicolor, virginica)
- **Samples**: 150

### Stock Market Data
- **Source**: Yahoo Finance (via yfinance library)
- **Type**: Regression
- **Stocks**: AAPL, GOOGL, MSFT, AMZN, TSLA
- **Date Range**: 2020-01-01 to 2024-12-31
- **Features**: Open, High, Low, Volume, Daily Return, Price Change, High/Low Ratio, Volume Moving Average
- **Target**: Next day's closing price

## Features

- **Interactive Learning**: Step-by-step notebooks with explanations
- **Automated Model Comparison**: PyCaret automatically compares multiple algorithms
- **Hyperparameter Tuning**: Built-in tuning capabilities
- **Model Evaluation**: Comprehensive evaluation metrics and visualizations
- **Model Persistence**: Save trained models for later use
- **Easy Predictions**: Simple API for making predictions
- **Visualizations**: Built-in plots and charts for data exploration and model evaluation

## Notebook Structure

Each notebook includes:
- **Learning Objectives**: What you'll learn in each notebook
- **Step-by-step explanations**: Detailed markdown cells explaining each step
- **Code cells**: Executable code with comments
- **Visualizations**: Charts and plots for better understanding
- **Summary sections**: Key takeaways and next steps

## Requirements

- Python 3.8+
- PyCaret 3.3.1
- pandas, numpy, scikit-learn
- yfinance (for stock data)
- matplotlib, seaborn (for visualizations)

## Notes

- The stock market data is downloaded from Yahoo Finance and requires internet connection
- Models are saved in the `models/` directory for reuse
- All notebooks use a random seed (42) for reproducibility
- The stock regression model predicts the next day's closing price based on current day's features
- Notebooks are designed for teaching and include detailed explanations
- You can run cells individually or run all cells sequentially

## Teaching Tips

- Start with `01_Download_Data.ipynb` to understand data preparation
- Use `02_Iris_Classification.ipynb` to introduce classification concepts
- Use `03_Stock_Regression.ipynb` for regression and time-series concepts
- Encourage students to modify parameters and experiment
- Use the evaluation plots to discuss model performance
- Discuss the trade-offs between different algorithms

## License

This project is open source and available for educational purposes.

## Contributing

Feel free to submit issues or pull requests to improve this project.

