# Delhi Temperature Forecast

A time series forecasting web app that predicts monthly temperatures 
in Delhi using a SARIMA model.

**Live Demo:** https://utkarsha20-delhi-forecast.streamlit.app/

## About the Project
This project uses historical daily temperature data from Delhi 
(2020-2024) to forecast future temperatures using the SARIMA 
time series model. Data is resampled to monthly averages for 
better seasonality capture.

## Features
- Forecasts Delhi temperature for 1 to 24 months ahead
- Interactive dropdown to choose forecast period
- Plotly interactive chart showing historical + predicted temperatures
- Saves predictions to MySQL database (with duplicate prevention)
- Train/Test split with accuracy metrics (MAE, RMSE)
- Environment-based configuration (no hardcoded credentials)

## Model Performance
| Metric | Value |
|--------|-------|
| Model | SARIMA(1,0,0)(1,1,0,12) |
| MAE | ~1.6°C |
| RMSE | ~1.8°C |

## Tech Stack
- Python
- SARIMA (statsmodels)
- Streamlit
- MySQL
- Plotly
- Pandas, NumPy, scikit-learn

## Dataset
- Source: Delhi daily temperature data collected for 2020-2024
- City: Delhi, India
- Period: January 2020 to December 2024
- 1827 daily records, resampled to 60 monthly averages

## How to Run
1. Clone the repository
```bash
git clone https://github.com/utkarsha-20/delhi-temperature-forecast.git
```
2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Create a `.env` file in the project root
```
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_NAME=delhi_forecast
```
4. Set up MySQL database
```sql
CREATE DATABASE delhi_forecast;
USE delhi_forecast;
CREATE TABLE predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    forecast_date DATE,
    predicted_temp FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```
5. Run the app
```bash
streamlit run app.py
```
