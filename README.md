# DemandWise AI

A Python-based application for sales analysis, demand forecasting
and inventory management.

## Features

- Sales data analysis and visualization
- Synthetic sales data generation
- Demand forecasting using linear regression
- Weekly seasonality detection
- Product-specific forecasts
- Inventory recommendations
- Interactive Streamlit dashboard
- SQLite database integration
- Automated testing with Pytest

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- SQLite
- Pytest

## Model Performance

The models were evaluated using a chronological split
of 76 training days and 14 testing days.

| Model | MAE |
|---|---:|
| Historical average | 11.86 |
| Linear regression | 9.73 |
| Linear regression with weekend feature | 3.42 |

## Getting Started

Clone the repository:

```bash
git clone https://github.com/xDaigo/DemandWiseAI.git
cd DemandWiseAI
```

Create a virtual environment on Windows (CMD):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Generate the dataset and initialize the database:

```bash
python generate_data.py
python database.py
```

Launch the dashboard:

```bash
python -m streamlit run dashboard.py
```

## Testing

Run the automated tests:

```bash
python -m pytest -v
```

## Limitations

This project uses synthetic sales data for educational purposes.
Forecasts and inventory recommendations are illustrative and
would require further validation before real-world use.

## Author

Diego Taglialegami