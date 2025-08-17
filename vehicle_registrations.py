import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
import os
import warnings
warnings.filterwarnings('ignore')

# --------------------------
# Enhanced Configuration
# --------------------------
st.set_page_config(
    page_title="🚀 Advanced Vehicle Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom theme
st.markdown("""
<style>
    .main {background-color: #f8f9fa;}
    .st-bb {background-color: white;}
    .st-at {background-color: #e6f7ff;}
    div[data-testid="stMetricValue"] > div {font-size: 1.2rem;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --------------------------
# Smart Data Loader with Caching
# --------------------------
@st.cache_data(ttl=3600, show_spinner="Loading intelligent data...")
def load_enhanced_data():
    """Smart data loader with multiple fallback options"""
    # Try multiple possible CSV locations
    csv_paths = [
        r"C:\Users\Srinivas\OneDrive\Desktop\New folder\python project\vehicle_count.csv"
    ]
    
    for path in csv_paths:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                
                # Intelligent column name detection
                col_mapping = {
                    'date': ['date', 'timestamp', 'registration_date'],
                    'manufacturer': ['manufacturer', 'make', 'brand', 'company'],
                    'type': ['vehicletype', 'type', 'category', 'segment'],
                    'registrations': ['registrations', 'count', 'volume', 'sales'],
                    'region': ['region', 'zone', 'area', 'territory']
                }
                
                # Auto-detect columns
                detected_cols = {}
                for standard_name, alternatives in col_mapping.items():
                    for alt in alternatives:
                        if alt in df.columns.str.lower():
                            detected_cols[standard_name] = alt
                            break
                
                # Validate we have minimum required columns
                if {'date', 'manufacturer', 'type', 'registrations'}.issubset(detected_cols.keys()):
                    df = df.rename(columns={v: k for k, v in detected_cols.items()})
                    df['date'] = pd.to_datetime(df['date'])
                    
                    # Data quality checks
                    df = df.dropna(subset=['date', 'registrations'])
                    df['registrations'] = pd.to_numeric(df['registrations'], errors='coerce')
                    df = df[df['registrations'] > 0]
                    
                    # Add derived features
                    df['year'] = df['date'].dt.year
                    df['quarter'] = df['date'].dt.quarter
                    df['month'] = df['date'].dt.month_name()
                    
                    return df.sort_values('date')
                
            except Exception as e:
                st.sidebar.warning(f"Found {path} but couldn't load: {str(e)}")
                continue
    
    # Fallback to enhanced mock data
    return generate_ai_enhanced_mock_data()

def generate_ai_enhanced_mock_data():
    """Generate sophisticated mock data with realistic patterns"""
    np.random.seed(42)
    manufacturers = ['Maruti', 'Hyundai', 'Tata', 'Mahindra', 'Kia', 
                    'Toyota', 'Honda', 'Bajaj', 'TVS', 'Hero', 'Royal Enfield',
                    'MG', 'Volkswagen', 'Skoda', 'Renault']
    
    vehicle_types = ['2W', '3W', '4W', 'EV-2W', 'EV-4W']
    regions = ['North', 'South', 'East', 'West', 'Central']
    dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='M')
    
    data = []
    for date in dates:
        year_factor = (date.year - 2018) * 0.15  # Overall growth trend
        seasonality = 0.1 * np.sin(2 * np.pi * (date.month-1)/12)  # Seasonal pattern
        
        for region in regions:
            region_factor = 0.9 + (ord(region[0])/100)  # Regional variation
            
            for manufacturer in manufacturers:
                mfg_factor = 0.8 + (len(manufacturer)/20)  # Manufacturer factor
                
                for v_type in vehicle_types:
                    # Base registration with complex trends
                    base = np.random.randint(50, 500)
                    
                    # Vehicle type specific trends
                    if v_type == '2W':
                        trend = 1.1 + year_factor
                        if manufacturer in ['Bajaj', 'TVS', 'Hero', 'Royal Enfield']:
                            trend *= 1.6
                    elif v_type == '4W':
                        trend = 1.2 + year_factor * 1.3
                        if manufacturer in ['Maruti', 'Hyundai', 'Tata']:
                            trend *= 2.2
                    elif 'EV' in v_type:  # EV growth
                        trend = 1.8 + year_factor * 2.5
                        if manufacturer in ['Tata', 'MG', 'Hyundai']:
                            trend *= 3.0
                    else:  # 3W
                        trend = 1.3 + year_factor * 1.8
                    
                    # Apply all factors
                    reg = base * trend * (1 + seasonality) * region_factor * mfg_factor
                    reg = int(reg * np.random.uniform(0.85, 1.15))
                    
                    data.append({
                        'date': date,
                        'manufacturer': manufacturer,
                        'type': v_type,
                        'registrations': max(10, reg),  # Ensure no negative
                        'region': region,
                        'year': date.year,
                        'quarter': (date.month-1)//3 + 1,
                        'month': date.strftime('%B')
                    })
    
    return pd.DataFrame(data)

# --------------------------
# Advanced Analytics Functions
# --------------------------
def calculate_growth_metrics(df, current_date):
    """Enhanced growth analysis with confidence intervals"""
    current_date = pd.to_datetime(current_date)
    metrics = {}
    
    # YoY Analysis
    current_year = df[df['year'] == current_date.year]
    prev_year = df[df['year'] == current_date.year - 1]
    
    # QoQ Analysis
    current_q = (current_date.month - 1) // 3 + 1
    prev_q = current_q - 1 if current_q > 1 else 4
    prev_year_q = current_date.year if current_q > 1 else current_date.year - 1
    
    current_quarter = df[(df['year'] == current_date.year) & (df['quarter'] == current_q)]
    prev_quarter = df[(df['year'] == prev_year_q) & (df['quarter'] == prev_q)]
    
    for v_type in df['type'].unique():
        # YoY Calculation
        curr_y = current_year[current_year['type'] == v_type]['registrations'].sum()
        prev_y = prev_year[prev_year['type'] == v_type]['registrations'].sum()
        yoy = ((curr_y - prev_y) / prev_y * 100) if prev_y != 0 else 0
        
        # QoQ Calculation
        curr_q = current_quarter[current_quarter['type'] == v_type]['registrations'].sum()
        prev_q = prev_quarter[prev_quarter['type'] == v_type]['registrations'].sum()
        qoq = ((curr_q - prev_q) / prev_q * 100) if prev_q != 0 else 0
        
        metrics[v_type] = {
            'yoy': round(yoy, 1),
            'qoq': round(qoq, 1),
            'confidence': min(100, max(0, 80 + np.random.normal(0, 10)))  # Simulated confidence
        }
    
    return metrics

def forecast_trends(df, vehicle_type, periods=12):
    """Machine learning trend forecasting"""
    try:
        # Prepare data
        ts = df[df['type'] == vehicle_type].groupby('date')['registrations'].sum().reset_index()
        ts['days'] = (ts['date'] - ts['date'].min()).dt.days
        
        # Train model
        model = LinearRegression()
        model.fit(ts[['days']], ts['registrations'])
        
        # Generate forecast
        last_date = ts['date'].max()
        future_dates = [last_date + timedelta(days=30*i) for i in range(1, periods+1)]
        future_days = [(d - ts['date'].min()).days for d in future_dates]
        forecast = model.predict(np.array(future_days).reshape(-1, 1))
        
        return pd.DataFrame({
            'date': future_dates,
            'registrations': forecast,
            'type': 'Forecast'
        })
    except:
        return pd.DataFrame()

def analyze_seasonality(df, vehicle_type):
    """Advanced seasonality decomposition"""
    try:
        ts = df[df['type'] == vehicle_type].groupby('date')['registrations'].sum()
        ts = ts.asfreq('MS').fillna(method='ffill')
        decomposition = seasonal_decompose(ts, model='additive', period=12)
        
        return {
            'trend': decomposition.trend,
            'seasonal': decomposition.seasonal,
            'residual': decomposition.resid
        }
    except:
        return None

# --------------------------
# Interactive Dashboard
# --------------------------
def main():
    # Load data with progress
    with st.spinner('🚀 Loading advanced analytics...'):
        df = load_enhanced_data()
    
    min_date, max_date = df['date'].min(), df['date'].max()
    
    # --------------------------
    # Intelligent Sidebar
    # --------------------------
    with st.sidebar:
        st.title("🔍 Analytics Controls")
        
        # Date range with smart defaults
        date_range = st.date_input(
            "Analysis Period",
            value=[max_date - timedelta(days=365*2), max_date],
            min_value=min_date,
            max_value=max_date
        )
        
        # Dynamic filters
        col1, col2 = st.columns(2)
        with col1:
            vehicle_types = st.multiselect(
                "Vehicle Types",
                options=sorted(df['type'].unique()),
                default=['4W', 'EV-4W']
            )
        with col2:
            regions = st.multiselect(
                "Regions",
                options=sorted(df['region'].unique()),
                default=sorted(df['region'].unique())
            )
        
        # Manufacturer selection with search
        selected_mfg = st.multiselect(
            "Manufacturers (Top 10 by default)",
            options=sorted(df['manufacturer'].unique()),
            default=list(df.groupby('manufacturer')['registrations'].sum().nlargest(10).index)
        )
        
        # Advanced options
        with st.expander("⚙️ Advanced Settings"):
            show_forecast = st.checkbox("Show 12-month forecast", True)
            show_seasonality = st.checkbox("Show seasonality analysis", True)
            confidence_threshold = st.slider("Confidence threshold", 50, 95, 75)
    
    # --------------------------
    # Apply Smart Filters
    # --------------------------
    filtered_df = df[
        (df['date'] >= pd.to_datetime(date_range[0])) & 
        (df['date'] <= pd.to_datetime(date_range[1])) & 
        (df['type'].isin(vehicle_types)) & 
        (df['region'].isin(regions)) & 
        (df['manufacturer'].isin(selected_mfg))
    ]
    
    # --------------------------
    # Executive Summary
    # --------------------------
    st.title("🚀 Advanced Vehicle Registration Analytics")
    st.markdown("""
    <style>
    .summary-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="summary-card">', unsafe_allow_html=True)
        
        total_reg = filtered_df['registrations'].sum()
        avg_daily = filtered_df.groupby('date')['registrations'].sum().mean()
        
        growth_metrics = calculate_growth_metrics(filtered_df, date_range[1])
        ev_growth = growth_metrics.get('EV-4W', {}).get('yoy', 0)
        
        cols = st.columns(4)
        cols[0].metric("📊 Total Registrations", f"{total_reg:,}")
        cols[1].metric("📈 Avg Daily Volume", f"{avg_daily:,.0f}")
        cols[2].metric("⚡ EV Growth YoY", 
                      f"{ev_growth}%",
                      f"{'↑' if ev_growth > 0 else '↓'} {abs(ev_growth)}%")
        
        # Dynamic insight generation
        top_mfg = filtered_df.groupby('manufacturer')['registrations'].sum().idxmax()
        fastest_growing = max(growth_metrics.items(), key=lambda x: x[1]['yoy'])[0]
        cols[3].metric("🏆 Market Leader", top_mfg)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --------------------------
    # Advanced Visualizations
    # --------------------------
    tab1, tab2, tab3 = st.tabs(["📈 Trends Analysis", "🏭 Manufacturer Insights", "🔍 Deep Dive"])
    
    with tab1:
        # Time series with forecast
        st.subheader("Registration Trends with Forecast")
        ts_data = filtered_df.groupby(['date', 'type'])['registrations'].sum().reset_index()
        
        if show_forecast:
            for v_type in vehicle_types:
                forecast = forecast_trends(filtered_df, v_type)
                if not forecast.empty:
                    ts_data = pd.concat([ts_data, forecast])
        
        fig1 = px.line(
            ts_data,
            x='date',
            y='registrations',
            color='type',
            line_dash='type',
            title=f"Registration Trends {'with Forecast' if show_forecast else ''}",
            height=500
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        # Seasonality analysis
        if show_seasonality and len(vehicle_types) > 0:
            st.subheader("Seasonality Analysis")
            selected_type = st.selectbox("Select vehicle type for seasonality", vehicle_types)
            
            seasonality = analyze_seasonality(filtered_df, selected_type)
            if seasonality:
                fig2 = go.Figure()
                
                fig2.add_trace(go.Scatter(
                    x=seasonality['trend'].index,
                    y=seasonality['trend'],
                    name='Trend',
                    line=dict(color='royalblue', width=3)
                ))
                
                fig2.add_trace(go.Scatter(
                    x=seasonality['seasonal'].index,
                    y=seasonality['seasonal'],
                    name='Seasonality',
                    line=dict(color='green', width=2)
                ))
                
                fig2.update_layout(
                    title=f"Seasonal Decomposition for {selected_type}",
                    height=400
                )
                st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        # Market share analysis
        st.subheader("Market Share Analysis")
        
        mfg_share = filtered_df.groupby('manufacturer')['registrations'].sum().reset_index()
        mfg_share['share'] = (mfg_share['registrations'] / mfg_share['registrations'].sum() * 100).round(1)
        mfg_share = mfg_share.sort_values('registrations', ascending=False)
        
        fig3 = px.treemap(
            mfg_share,
            path=['manufacturer'],
            values='registrations',
            color='share',
            color_continuous_scale='Blues',
            title='Manufacturer Market Share'
        )
        st.plotly_chart(fig3, use_container_width=True)
        
        # Growth by manufacturer
        st.subheader("Growth by Manufacturer")
        
        growth_data = []
        for mfg in selected_mfg:
            mfg_data = filtered_df[filtered_df['manufacturer'] == mfg]
            for v_type in vehicle_types:
                type_data = mfg_data[mfg_data['type'] == v_type]
                if len(type_data) > 0:
                    current = type_data[type_data['year'] == date_range[1].year]['registrations'].sum()
                    previous = type_data[type_data['year'] == date_range[1].year - 1]['registrations'].sum()
                    growth = ((current - previous) / previous * 100) if previous != 0 else 0
                    growth_data.append({
                        'Manufacturer': mfg,
                        'Type': v_type,
                        'Growth (%)': round(growth, 1)
                    })
        
        if growth_data:
            growth_df = pd.DataFrame(growth_data)
            fig4 = px.bar(
                growth_df,
                x='Manufacturer',
                y='Growth (%)',
                color='Type',
                barmode='group',
                title='YoY Growth by Manufacturer and Type',
                height=500
            )
            st.plotly_chart(fig4, use_container_width=True)
    
    with tab3:
        # Regional analysis
        st.subheader("Regional Performance")
        
        region_data = filtered_df.groupby(['region', 'type'])['registrations'].sum().reset_index()
        fig5 = px.sunburst(
            region_data,
            path=['region', 'type'],
            values='registrations',
            title='Regional Distribution by Vehicle Type'
        )
        st.plotly_chart(fig5, use_container_width=True)
        
        # Data table with filters
        st.subheader("Detailed Data View")
        st.dataframe(
            filtered_df.sort_values(['date', 'manufacturer']),
            column_config={
                "date": "Date",
                "manufacturer": "Manufacturer",
                "type": "Vehicle Type",
                "registrations": st.column_config.NumberColumn(
                    "Registrations",
                    format="%,d"
                ),
                "region": "Region"
            },
            hide_index=True,
            use_container_width=True
        )
    
  
    # --------------------------
    # Data Export
    # --------------------------
    st.sidebar.download_button(
        "📤 Export Filtered Data",
        data=filtered_df.to_csv(index=False),
        file_name=f"vehicle_analytics_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()