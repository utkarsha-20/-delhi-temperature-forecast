import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import mysql.connector
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Delhi Temperature Forecast",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Void Space palette — dark, quiet, no gradients
st.markdown("""
<style>
    section[data-testid="stSidebar"] { display: none; }
    header[data-testid="stHeader"] { display: none; }

    .block-container {
        padding: 16px 24px 0 24px !important;
        max-width: 100% !important;
    }

    /* kill all streamlit vertical gaps */
    div[data-testid="stVerticalBlock"] > div { margin-top: 0 !important; padding-top: 0 !important; }
    div[data-testid="stVerticalBlock"] { gap: 6px !important; }
    div[data-testid="stHorizontalBlock"] { gap: 8px; }
    h3 { margin: 0 0 2px 0 !important; font-size: 20px !important; }
    div[data-testid="stCaptionContainer"] { margin-bottom: 4px !important; }

    div[data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 8px 12px;
    }
    div[data-testid="metric-container"] label {
        color: #8b949e !important;
        font-size: 12px !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #c9d1d9 !important;
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    .stButton > button {
        background: #161b22 !important;
        color: #c9d1d9 !important;
        border: 1px solid #30363d !important;
        border-radius: 6px !important;
        padding: 6px 14px !important;
        font-weight: 500 !important;
        font-size: 13px !important;
    }
    .stButton > button:hover {
        background: #1c2129 !important;
        border-color: #58a6ff !important;
    }

    .stSelectbox label, .stSlider label {
        color: #8b949e !important;
        font-size: 12px !important;
    }

    .info-row {
        display: flex;
        gap: 20px;
        padding: 6px 0;
        border-bottom: 1px solid #21262d;
        margin-bottom: 6px;
    }
    .info-item {
        font-size: 12px;
        color: #8b949e;
    }
    .info-item span {
        color: #c9d1d9;
        font-weight: 500;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #21262d;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ---- MySQL ----
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
}

def save_to_db(forecast_df):
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        dates = [str(row['Date'].date()) for _, row in forecast_df.iterrows()]
        cursor.execute(
            "DELETE FROM predictions WHERE forecast_date BETWEEN %s AND %s",
            (dates[0], dates[-1])
        )
        for _, row in forecast_df.iterrows():
            cursor.execute(
                "INSERT INTO predictions (forecast_date, predicted_temp) VALUES (%s, %s)",
                (str(row['Date'].date()), float(row['Temperature (°C)']))
            )
        conn.commit()
        cursor.close()
        conn.close()
        return True
    except mysql.connector.Error:
        return False

# ---- Load & Train ----
@st.cache_resource
def load_and_train():
    df = pd.read_csv(BASE_DIR / 'DelhiTemp_2020_2024.csv')
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    temp = df['meantemp']
    temp_monthly = temp.resample('ME').mean()

    train = temp_monthly[:-12]
    test = temp_monthly[-12:]

    model = SARIMAX(train, order=(1,0,0), seasonal_order=(1,1,0,12))
    result = model.fit(disp=False)

    test_forecast = result.forecast(steps=len(test))
    mae = mean_absolute_error(test, test_forecast)
    rmse = np.sqrt(mean_squared_error(test, test_forecast))

    full_model = SARIMAX(temp_monthly, order=(1,0,0), seasonal_order=(1,1,0,12))
    full_result = full_model.fit(disp=False)

    return temp_monthly, full_result, mae, rmse

temp_monthly, result, mae, rmse = load_and_train()

# ---- Header ----
st.subheader('Delhi Temperature Forecast')
st.caption('SARIMA(1,0,0)(1,1,0,12) on monthly data from 2020 to 2024')

# ---- Controls ----
is_cloud = os.getenv("STREAMLIT_CLOUD") or not os.getenv("DB_PASSWORD")

if is_cloud:
    col_select, col_space = st.columns([1, 5])
else:
    col_select, col_btn, col_space = st.columns([1, 1, 4])

with col_select:
    months = st.selectbox('Forecast period', options=[1, 3, 6, 9, 12, 18, 24], index=2, label_visibility="collapsed")

if not is_cloud:
    with col_btn:
        save_clicked = st.button('Save to database')
else:
    save_clicked = False

forecast = result.forecast(steps=months)

if save_clicked:
    fc_df = pd.DataFrame({'Date': forecast.index, 'Temperature (°C)': forecast.values.round(2)})
    if save_to_db(fc_df):
        st.toast('Forecast saved.')
    else:
        st.error('Could not connect to MySQL. Check that the database is running.')

# ---- Model info row ----
st.markdown(f"""
<div class="info-row">
    <div class="info-item">Model <span>SARIMA</span></div>
    <div class="info-item">Params <span>(1,0,0)(1,1,0,12)</span></div>
    <div class="info-item">MAE <span>{mae:.2f}&deg;C</span></div>
    <div class="info-item">RMSE <span>{rmse:.2f}&deg;C</span></div>
    <div class="info-item">Data <span>{len(temp_monthly)} months</span></div>
</div>
""", unsafe_allow_html=True)

# ---- Metrics ----
m1, m2, m3, m4 = st.columns(4)
m1.metric("Forecast", f"{months} mo")
m2.metric("Min", f"{forecast.min():.1f}°C")
m3.metric("Max", f"{forecast.max():.1f}°C")
m4.metric("Avg", f"{forecast.mean():.1f}°C")

# ---- Chart + Table side by side ----
chart_col, table_col = st.columns([3, 1.2])

with chart_col:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=temp_monthly[-24:].index,
        y=temp_monthly[-24:].values,
        mode='lines',
        name='Historical',
        line=dict(color='#58a6ff', width=1.5),
    ))

    fig.add_trace(go.Scatter(
        x=forecast.index,
        y=forecast.values,
        mode='lines',
        name='Forecast',
        line=dict(color='#f78166', width=1.5, dash='dash'),
    ))

    fig.update_layout(
        plot_bgcolor='#0d1117',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8b949e', size=11),
        height=280,
        margin=dict(l=0, r=0, t=6, b=0),
        legend=dict(
            bgcolor='rgba(0,0,0,0)',
            font=dict(color='#8b949e', size=11),
            orientation='h',
            yanchor='top', y=1.08,
            xanchor='left', x=0
        ),
        xaxis=dict(gridcolor='#21262d', showgrid=True, zeroline=False),
        yaxis=dict(
            gridcolor='#21262d', showgrid=True, zeroline=False,
            title=dict(text='Temp (°C)', font=dict(size=11, color='#484f58')),
        ),
        hovermode='x unified',
        hoverlabel=dict(bgcolor='#161b22', bordercolor='#30363d', font_color='#c9d1d9'),
    )

    st.plotly_chart(fig, use_container_width=True)

with table_col:
    forecast_df = pd.DataFrame({
        'Month': forecast.index.strftime('%b %Y'),
        'Temp (°C)': forecast.values.round(1)
    })
    st.dataframe(forecast_df, use_container_width=True, height=280, hide_index=True)
