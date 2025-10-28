#!/usr/bin/env python3
"""
ELIAS AI FBO - Weather-Cooling Correlation Analysis
=================================================

Advanced weather impact analysis for cooling load prediction:
1. External weather conditions (temperature, humidity, solar)
2. Weather vs cooling demand correlation analysis  
3. Lag effect modeling (weather delay impact)
4. Seasonal and diurnal pattern analysis
5. Weather-based predictive features

Cross-building weather analysis from B106/B201 weather stations to B205 cooling.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from scipy import signal
import json

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings")
PLOTS_DIR = Path("reports/weather_analysis")
OUTPUTS_DIR = Path("outputs/weather_analysis")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

class WeatherCoolingAnalysis:
    """Comprehensive weather impact analysis on building cooling systems"""
    
    def __init__(self):
        self.metadata = None
        self.target_data = None
        self.weather_sensors = {}
        self.weather_data = {}
        self.weather_features = {}
        
        print("🌡️ WEATHER-COOLING CORRELATION ANALYSIS")
        print("=" * 55)
        print("Analyzing external weather impact on building cooling demand")
        print("")
    
    def load_weather_sensors(self):
        """Load metadata and identify weather sensors"""
        print("🌦️ 1. IDENTIFYING WEATHER SENSORS")
        print("-" * 40)
        
        try:
            # Load metadata
            self.metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
            print(f"✅ Metadata loaded: {len(self.metadata)} sensors")
            
            # Load target data (B205 cooling)
            target_files = []
            for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                target_file = month_dir / "RBHU" / "B205" / "B205WC000.AM02.parquet"
                if target_file.exists():
                    target_files.append(target_file)
            
            if target_files:
                target_dfs = []
                for file in sorted(target_files):
                    df = pd.read_parquet(file)
                    df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    target_dfs.append(df)
                
                self.target_data = pd.concat(target_dfs, ignore_index=True)
                self.target_data = self.target_data.sort_values('timestamp').reset_index(drop=True)
                
                print(f"✅ Target cooling data: {len(self.target_data)} records")
            
            # Identify weather stations (WS) and weather data (WD)
            weather_stations = self.metadata[
                self.metadata['device_class'].isin(['WS', 'WD'])
            ]
            
            print(f"🌡️ Weather Sensors Found: {len(weather_stations)}")
            
            # Categorize by building and device class
            for building in weather_stations['building'].unique():
                if pd.notna(building):
                    building_weather = weather_stations[weather_stations['building'] == building]
                    
                    self.weather_sensors[building] = {}
                    for device_class in building_weather['device_class'].unique():
                        if pd.notna(device_class):
                            sensors = building_weather[building_weather['device_class'] == device_class]
                            self.weather_sensors[building][device_class] = sensors
                            
                            print(f"   {building} {device_class}: {len(sensors)} sensors")
                            
                            # Show key weather parameters
                            for _, sensor in sensors.head(3).iterrows():
                                print(f"      - {sensor['object_id']}: {sensor['description']}")
            
            return len(weather_stations) > 0
            
        except Exception as e:
            print(f"❌ Error loading weather sensors: {e}")
            return False
    
    def load_weather_data(self):
        """Load weather data from identified sensors"""
        print(f"\n📊 2. LOADING WEATHER DATA")
        print("-" * 35)
        
        weather_categories = {
            'temperature': ['temperature', 'temp'],
            'humidity': ['humidity', 'humid', 'rh'],
            'solar': ['solar', 'radiation', 'light'],
            'wind': ['wind', 'speed', 'direction'],
            'pressure': ['pressure', 'press', 'barometric'],
            'dewpoint': ['dewpoint', 'dew point', 'dp']
        }
        
        for building, device_classes in self.weather_sensors.items():
            print(f"🏢 Loading {building} weather data:")
            
            self.weather_data[building] = {}
            
            for device_class, sensors in device_classes.items():
                loaded_sensors = {}
                
                for _, sensor in sensors.head(10).iterrows():  # Sample 10 weather sensors per building
                    sensor_id = sensor['object_id']
                    description = sensor['description'].lower()
                    
                    # Categorize sensor type
                    sensor_category = 'other'
                    for category, keywords in weather_categories.items():
                        if any(keyword in description for keyword in keywords):
                            sensor_category = category
                            break
                    
                    try:
                        # Load sensor data (first month for analysis)
                        sensor_files = []
                        for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                            sensor_file = month_dir / "RBHU" / building / f"{sensor_id}.parquet"
                            if sensor_file.exists():
                                sensor_files.append(sensor_file)
                        
                        if sensor_files:
                            df = pd.read_parquet(sensor_files[0])  # First month
                            df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                            df['timestamp'] = pd.to_datetime(df['timestamp'])
                            
                            # Basic data validation
                            if len(df) > 100 and df['value'].notna().sum() > 50:
                                loaded_sensors[sensor_id] = {
                                    'data': df,
                                    'description': sensor['description'],
                                    'category': sensor_category,
                                    'unit': sensor.get('dimension_text', 'unknown'),
                                    'stats': {
                                        'mean': float(df['value'].mean()),
                                        'std': float(df['value'].std()),
                                        'min': float(df['value'].min()),
                                        'max': float(df['value'].max())
                                    }
                                }
                                
                                print(f"   ✅ {sensor_id} ({sensor_category}): {sensor['description'][:40]}...")
                                print(f"      Range: {df['value'].min():.1f} - {df['value'].max():.1f} {sensor.get('dimension_text', '')}")
                    
                    except Exception as e:
                        print(f"   ❌ {sensor_id}: Error loading - {e}")
                
                self.weather_data[building][device_class] = loaded_sensors
                print(f"   📊 Loaded {len(loaded_sensors)} {device_class} sensors")
        
        total_loaded = sum(len(sensors) for building in self.weather_data.values() 
                          for sensors in building.values())
        print(f"\n✅ Total weather sensors loaded: {total_loaded}")
        
        return total_loaded > 0
    
    def analyze_weather_cooling_correlations(self):
        """Analyze correlations between weather and cooling demand"""
        print(f"\n🔗 3. WEATHER-COOLING CORRELATIONS")
        print("-" * 40)
        
        if self.target_data is None:
            print("❌ No target cooling data available")
            return {}
        
        correlations = {}
        target_ts = self.target_data.set_index('timestamp')
        
        print(f"🎯 Analyzing correlations with B205 cooling load:")
        
        for building, device_classes in self.weather_data.items():
            print(f"\n🏢 {building} Weather Correlations:")
            
            building_correlations = {}
            
            for device_class, sensors in device_classes.items():
                for sensor_id, sensor_info in sensors.items():
                    try:
                        weather_ts = sensor_info['data'].set_index('timestamp')
                        
                        # Merge weather and target data
                        merged = target_ts.merge(weather_ts[['value']], 
                                               left_index=True, right_index=True,
                                               suffixes=('_cooling', '_weather'))
                        
                        if len(merged) > 100:  # Sufficient data for correlation
                            corr, p_value = pearsonr(merged['value_cooling'], merged['value_weather'])
                            
                            building_correlations[sensor_id] = {
                                'correlation': corr,
                                'p_value': p_value,
                                'sample_size': len(merged),
                                'category': sensor_info['category'],
                                'description': sensor_info['description'],
                                'building': building
                            }
                            
                            # Show significant correlations
                            if abs(corr) > 0.1:  # Threshold for meaningful correlation
                                print(f"   🌡️ {sensor_id[-10:]}: r={corr:.3f} ({sensor_info['category']}) - {sensor_info['description'][:30]}...")
                    
                    except Exception as e:
                        continue
            
            correlations[building] = building_correlations
        
        # Find strongest correlations
        all_correlations = []
        for building_corrs in correlations.values():
            for sensor_id, corr_info in building_corrs.items():
                all_correlations.append((sensor_id, corr_info['correlation'], corr_info['category']))
        
        all_correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print(f"\n🏆 STRONGEST WEATHER-COOLING CORRELATIONS:")
        for sensor_id, corr, category in all_correlations[:10]:
            print(f"   {sensor_id[-12:]}: r={corr:.3f} ({category})")
        
        self.weather_features['correlations'] = correlations
        return correlations
    
    def analyze_lag_effects(self):
        """Analyze weather lag effects on cooling demand"""
        print(f"\n⏰ 4. WEATHER LAG EFFECT ANALYSIS")
        print("-" * 40)
        
        lag_analysis = {}
        
        if 'correlations' not in self.weather_features:
            print("❌ No correlation data available")
            return {}
        
        # Find sensors with strong correlations for lag analysis
        strong_correlations = []
        for building_corrs in self.weather_features['correlations'].values():
            for sensor_id, corr_info in building_corrs.items():
                if abs(corr_info['correlation']) > 0.2:  # Strong correlation threshold
                    strong_correlations.append((sensor_id, corr_info))
        
        print(f"🔍 Analyzing lag effects for {len(strong_correlations)} sensors with strong correlations:")
        
        target_ts = self.target_data.set_index('timestamp')
        
        for sensor_id, corr_info in strong_correlations[:5]:  # Top 5 sensors
            print(f"\n📊 {sensor_id} ({corr_info['category']}):")
            
            # Find and load weather sensor data
            try:
                building = corr_info['building']
                weather_sensor_data = None
                
                for device_class, sensors in self.weather_data[building].items():
                    if sensor_id in sensors:
                        weather_sensor_data = sensors[sensor_id]['data']
                        break
                
                if weather_sensor_data is not None:
                    weather_ts = weather_sensor_data.set_index('timestamp')
                    
                    # Test different lag periods
                    lag_periods = [0, 30, 60, 120, 180, 360]  # 0 to 6 hours in minutes
                    lag_results = []
                    
                    for lag_minutes in lag_periods:
                        try:
                            # Apply lag to weather data
                            if lag_minutes == 0:
                                lagged_weather = weather_ts['value']
                            else:
                                lagged_weather = weather_ts['value'].shift(freq=f'{lag_minutes}T')
                            
                            # Merge with target
                            merged = target_ts.merge(lagged_weather.to_frame('weather_lag'),
                                                   left_index=True, right_index=True)
                            
                            if len(merged) > 50:
                                lag_corr, lag_p = pearsonr(merged['value'], merged['weather_lag'])
                                lag_results.append((lag_minutes, lag_corr, lag_p, len(merged)))
                        
                        except Exception as e:
                            continue
                    
                    if lag_results:
                        # Find best lag
                        best_lag = max(lag_results, key=lambda x: abs(x[1]))
                        
                        lag_analysis[sensor_id] = {
                            'category': corr_info['category'],
                            'description': corr_info['description'],
                            'building': building,
                            'direct_correlation': corr_info['correlation'],
                            'best_lag_minutes': best_lag[0],
                            'best_lag_correlation': best_lag[1],
                            'lag_improvement': abs(best_lag[1]) - abs(corr_info['correlation']),
                            'all_lags': lag_results
                        }
                        
                        print(f"   Direct: r={corr_info['correlation']:.3f}")
                        print(f"   Best lag: {best_lag[0]}min, r={best_lag[1]:.3f}")
                        print(f"   Improvement: {lag_analysis[sensor_id]['lag_improvement']:.3f}")
            
            except Exception as e:
                print(f"   ❌ Error analyzing {sensor_id}: {e}")
        
        self.weather_features['lag_analysis'] = lag_analysis
        
        # Summary
        if lag_analysis:
            avg_best_lag = np.mean([info['best_lag_minutes'] for info in lag_analysis.values()])
            significant_improvements = sum(1 for info in lag_analysis.values() if info['lag_improvement'] > 0.05)
            
            print(f"\n📊 LAG ANALYSIS SUMMARY:")
            print(f"   Average optimal lag: {avg_best_lag:.0f} minutes")
            print(f"   Sensors with significant lag improvement: {significant_improvements}/{len(lag_analysis)}")
        
        return lag_analysis
    
    def analyze_diurnal_patterns(self):
        """Analyze daily weather-cooling patterns"""
        print(f"\n🌅 5. DIURNAL PATTERN ANALYSIS")
        print("-" * 35)
        
        if self.target_data is None:
            return {}
        
        # Add time features to target data
        target_with_time = self.target_data.copy()
        target_with_time['hour'] = target_with_time['timestamp'].dt.hour
        target_with_time['day_of_week'] = target_with_time['timestamp'].dt.dayofweek
        
        # Hourly cooling pattern
        hourly_cooling = target_with_time.groupby('hour')['value'].agg(['mean', 'std']).reset_index()
        
        print(f"🕐 Hourly Cooling Patterns:")
        peak_hour = hourly_cooling.loc[hourly_cooling['mean'].idxmax(), 'hour']
        min_hour = hourly_cooling.loc[hourly_cooling['mean'].idxmin(), 'hour']
        
        print(f"   Peak cooling demand: {peak_hour}:00 ({hourly_cooling['mean'].max():.2f}°C)")
        print(f"   Minimum cooling: {min_hour}:00 ({hourly_cooling['mean'].min():.2f}°C)")
        print(f"   Daily temperature swing: {hourly_cooling['mean'].max() - hourly_cooling['mean'].min():.2f}°C")
        
        # Analyze weather patterns for sensors with strong correlations
        weather_diurnal = {}
        
        if 'correlations' in self.weather_features:
            strong_weather_sensors = []
            for building_corrs in self.weather_features['correlations'].values():
                for sensor_id, corr_info in building_corrs.items():
                    if abs(corr_info['correlation']) > 0.15:
                        strong_weather_sensors.append((sensor_id, corr_info))
            
            print(f"\n🌡️ Weather Sensor Diurnal Patterns:")
            
            for sensor_id, corr_info in strong_weather_sensors[:3]:  # Top 3 sensors
                try:
                    building = corr_info['building']
                    
                    # Find weather sensor data
                    weather_sensor_data = None
                    for device_class, sensors in self.weather_data[building].items():
                        if sensor_id in sensors:
                            weather_sensor_data = sensors[sensor_id]['data']
                            break
                    
                    if weather_sensor_data is not None:
                        weather_with_time = weather_sensor_data.copy()
                        weather_with_time['hour'] = weather_with_time['timestamp'].dt.hour
                        
                        hourly_weather = weather_with_time.groupby('hour')['value'].agg(['mean', 'std']).reset_index()
                        
                        weather_peak_hour = hourly_weather.loc[hourly_weather['mean'].idxmax(), 'hour']
                        weather_min_hour = hourly_weather.loc[hourly_weather['mean'].idxmin(), 'hour']
                        
                        weather_diurnal[sensor_id] = {
                            'category': corr_info['category'],
                            'correlation': corr_info['correlation'],
                            'peak_hour': int(weather_peak_hour),
                            'min_hour': int(weather_min_hour),
                            'daily_range': float(hourly_weather['mean'].max() - hourly_weather['mean'].min()),
                            'hourly_data': hourly_weather
                        }
                        
                        print(f"   {sensor_id[-10:]} ({corr_info['category']}): Peak={weather_peak_hour}:00, Min={weather_min_hour}:00")
                        print(f"      Daily range: {weather_diurnal[sensor_id]['daily_range']:.2f} {corr_info.get('unit', '')}")
                
                except Exception as e:
                    continue
        
        diurnal_patterns = {
            'cooling_hourly': hourly_cooling,
            'cooling_peak_hour': int(peak_hour),
            'cooling_min_hour': int(min_hour),
            'weather_patterns': weather_diurnal
        }
        
        self.weather_features['diurnal_patterns'] = diurnal_patterns
        return diurnal_patterns
    
    def engineer_weather_features(self):
        """Engineer advanced weather-based features"""
        print(f"\n🔧 6. WEATHER FEATURE ENGINEERING")
        print("-" * 40)
        
        engineered_features = {}
        
        # Temperature differential features (outdoor vs cooling load)
        if 'correlations' in self.weather_features:
            temp_sensors = []
            
            for building_corrs in self.weather_features['correlations'].values():
                for sensor_id, corr_info in building_corrs.items():
                    if corr_info['category'] == 'temperature' and abs(corr_info['correlation']) > 0.1:
                        temp_sensors.append((sensor_id, corr_info))
            
            print(f"🌡️ Temperature Differential Features:")
            
            if temp_sensors and self.target_data is not None:
                target_ts = self.target_data.set_index('timestamp')
                
                for sensor_id, corr_info in temp_sensors[:3]:  # Top 3 temperature sensors
                    try:
                        building = corr_info['building']
                        
                        # Find temperature sensor data
                        temp_sensor_data = None
                        for device_class, sensors in self.weather_data[building].items():
                            if sensor_id in sensors:
                                temp_sensor_data = sensors[sensor_id]['data']
                                break
                        
                        if temp_sensor_data is not None:
                            temp_ts = temp_sensor_data.set_index('timestamp')
                            
                            # Merge and calculate differentials
                            merged = target_ts.merge(temp_ts[['value']], 
                                                   left_index=True, right_index=True,
                                                   suffixes=('_cooling', '_outdoor'))
                            
                            if len(merged) > 100:
                                # Temperature differential (outdoor - indoor cooling target)
                                merged['temp_differential'] = merged['value_outdoor'] - merged['value_cooling']
                                
                                # Cooling load proxy (higher differential = higher cooling need)
                                merged['cooling_load_proxy'] = np.maximum(merged['temp_differential'] - 5, 0)  # Threshold at 5°C
                                
                                engineered_features[f"temp_diff_{sensor_id}"] = {
                                    'mean_differential': float(merged['temp_differential'].mean()),
                                    'std_differential': float(merged['temp_differential'].std()),
                                    'max_cooling_load': float(merged['cooling_load_proxy'].max()),
                                    'avg_cooling_load': float(merged['cooling_load_proxy'].mean()),
                                    'correlation_with_cooling': float(corr_info['correlation'])
                                }
                                
                                print(f"   {sensor_id[-10:]}: ΔT={merged['temp_differential'].mean():.1f}±{merged['temp_differential'].std():.1f}°C")
                                print(f"      Cooling load proxy: {merged['cooling_load_proxy'].mean():.2f} avg, {merged['cooling_load_proxy'].max():.1f} max")
                    
                    except Exception as e:
                        print(f"   ❌ {sensor_id}: Error - {e}")
        
        # Lag-based features
        if 'lag_analysis' in self.weather_features:
            print(f"\n⏰ Lag-Based Weather Features:")
            
            lag_features = {}
            for sensor_id, lag_info in self.weather_features['lag_analysis'].items():
                if lag_info['lag_improvement'] > 0.02:  # Significant improvement
                    lag_features[sensor_id] = {
                        'optimal_lag_minutes': lag_info['best_lag_minutes'],
                        'lag_correlation': lag_info['best_lag_correlation'],
                        'lag_improvement': lag_info['lag_improvement'],
                        'category': lag_info['category']
                    }
                    
                    print(f"   {sensor_id[-10:]} ({lag_info['category']}): {lag_info['best_lag_minutes']}min lag, Δr={lag_info['lag_improvement']:.3f}")
            
            engineered_features['lag_features'] = lag_features
        
        # Diurnal pattern features
        if 'diurnal_patterns' in self.weather_features:
            diurnal_info = self.weather_features['diurnal_patterns']
            
            print(f"\n🌅 Diurnal Pattern Features:")
            print(f"   Cooling peak-trough lag analysis:")
            
            # Calculate time lag between weather peaks and cooling peaks
            cooling_peak = diurnal_info['cooling_peak_hour']
            
            for sensor_id, weather_pattern in diurnal_info['weather_patterns'].items():
                weather_peak = weather_pattern['peak_hour']
                peak_lag = (cooling_peak - weather_peak) % 24  # Hours difference
                
                if peak_lag > 12:
                    peak_lag = peak_lag - 24  # Convert to negative lag
                
                print(f"   {sensor_id[-10:]}: Weather peak={weather_peak}h, Cooling peak={cooling_peak}h, Lag={peak_lag}h")
        
        self.weather_features['engineered_features'] = engineered_features
        return engineered_features
    
    def create_weather_visualizations(self):
        """Create weather analysis visualizations"""
        print(f"\n📊 7. CREATING WEATHER VISUALIZATIONS")
        print("-" * 45)
        
        # 1. Weather-cooling correlation heatmap
        if 'correlations' in self.weather_features:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Weather-Cooling Correlation Analysis', fontsize=16)
            
            # Correlation by category
            all_correlations = []
            categories = []
            buildings = []
            
            for building, building_corrs in self.weather_features['correlations'].items():
                for sensor_id, corr_info in building_corrs.items():
                    all_correlations.append(corr_info['correlation'])
                    categories.append(corr_info['category'])
                    buildings.append(building)
            
            if all_correlations:
                # Correlation by weather category
                category_df = pd.DataFrame({
                    'category': categories,
                    'correlation': all_correlations,
                    'abs_correlation': [abs(c) for c in all_correlations]
                })
                
                category_summary = category_df.groupby('category')['abs_correlation'].mean().sort_values(ascending=False)
                
                axes[0, 0].bar(category_summary.index, category_summary.values, color='skyblue', alpha=0.7)
                axes[0, 0].set_title('Average Correlation by Weather Category')
                axes[0, 0].set_xlabel('Weather Category')
                axes[0, 0].set_ylabel('Average |Correlation|')
                axes[0, 0].tick_params(axis='x', rotation=45)
                
                # Correlation distribution
                axes[0, 1].hist(all_correlations, bins=20, alpha=0.7, color='orange')
                axes[0, 1].set_title('Weather-Cooling Correlation Distribution')
                axes[0, 1].set_xlabel('Correlation Coefficient')
                axes[0, 1].set_ylabel('Frequency')
                axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7)
            
            # Target cooling pattern
            if self.target_data is not None:
                target_sample = self.target_data.head(2000)
                axes[1, 0].plot(target_sample['timestamp'], target_sample['value'], alpha=0.7, color='red')
                axes[1, 0].set_title('B205 Cooling Load (Return Temperature)')
                axes[1, 0].set_xlabel('Time')
                axes[1, 0].set_ylabel('Temperature (°C)')
                axes[1, 0].tick_params(axis='x', rotation=45)
                
                # Hourly cooling pattern
                if 'diurnal_patterns' in self.weather_features:
                    hourly_data = self.weather_features['diurnal_patterns']['cooling_hourly']
                    axes[1, 1].plot(hourly_data['hour'], hourly_data['mean'], marker='o', color='blue')
                    axes[1, 1].fill_between(hourly_data['hour'], 
                                          hourly_data['mean'] - hourly_data['std'],
                                          hourly_data['mean'] + hourly_data['std'], 
                                          alpha=0.3, color='blue')
                    axes[1, 1].set_title('Diurnal Cooling Pattern')
                    axes[1, 1].set_xlabel('Hour of Day')
                    axes[1, 1].set_ylabel('Cooling Load (°C)')
                    axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / 'weather_cooling_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 2. Lag analysis visualization
        if 'lag_analysis' in self.weather_features:
            lag_data = self.weather_features['lag_analysis']
            
            if lag_data:
                fig, axes = plt.subplots(1, 2, figsize=(16, 6))
                fig.suptitle('Weather Lag Effect Analysis', fontsize=16)
                
                # Optimal lag times
                sensor_names = [sensor_id[-8:] for sensor_id in lag_data.keys()]
                lag_times = [info['best_lag_minutes'] for info in lag_data.values()]
                improvements = [info['lag_improvement'] for info in lag_data.values()]
                
                axes[0].bar(sensor_names, lag_times, color='green', alpha=0.7)
                axes[0].set_title('Optimal Weather Lag Times')
                axes[0].set_xlabel('Weather Sensor')
                axes[0].set_ylabel('Optimal Lag (minutes)')
                axes[0].tick_params(axis='x', rotation=45)
                
                # Lag correlation improvements
                axes[1].bar(sensor_names, improvements, color='purple', alpha=0.7)
                axes[1].set_title('Correlation Improvement with Lag')
                axes[1].set_xlabel('Weather Sensor')
                axes[1].set_ylabel('Correlation Improvement')
                axes[1].tick_params(axis='x', rotation=45)
                axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
                
                plt.tight_layout()
                plt.savefig(PLOTS_DIR / 'weather_lag_analysis.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        print(f"✅ Weather visualizations saved to {PLOTS_DIR}")
    
    def generate_weather_insights(self):
        """Generate weather-based insights"""
        print(f"\n🧠 8. WEATHER-COOLING INSIGHTS")
        print("=" * 45)
        
        insights = {
            'correlation_summary': {},
            'lag_effects': {},
            'seasonal_patterns': {},
            'predictive_recommendations': []
        }
        
        # Correlation insights
        if 'correlations' in self.weather_features:
            all_correlations = []
            for building_corrs in self.weather_features['correlations'].values():
                for corr_info in building_corrs.values():
                    all_correlations.append(corr_info)
            
            if all_correlations:
                # Find strongest correlations
                strongest_positive = max(all_correlations, key=lambda x: x['correlation'])
                strongest_negative = min(all_correlations, key=lambda x: x['correlation'])
                
                # Category analysis
                category_correlations = {}
                for corr_info in all_correlations:
                    category = corr_info['category']
                    if category not in category_correlations:
                        category_correlations[category] = []
                    category_correlations[category].append(abs(corr_info['correlation']))
                
                category_averages = {cat: np.mean(corrs) for cat, corrs in category_correlations.items()}
                best_category = max(category_averages, key=category_averages.get)
                
                insights['correlation_summary'] = {
                    'total_weather_sensors': len(all_correlations),
                    'strongest_positive': {
                        'correlation': strongest_positive['correlation'],
                        'category': strongest_positive['category'],
                        'description': strongest_positive['description']
                    },
                    'strongest_negative': {
                        'correlation': strongest_negative['correlation'],
                        'category': strongest_negative['category'],
                        'description': strongest_negative['description']
                    },
                    'best_weather_category': best_category,
                    'best_category_avg_correlation': category_averages[best_category]
                }
                
                print(f"📊 CORRELATION SUMMARY:")
                print(f"   Weather sensors analyzed: {len(all_correlations)}")
                print(f"   Strongest positive: {strongest_positive['category']} (r={strongest_positive['correlation']:.3f})")
                print(f"   Strongest negative: {strongest_negative['category']} (r={strongest_negative['correlation']:.3f})")
                print(f"   Best weather category: {best_category} (avg |r|={category_averages[best_category]:.3f})")
        
        # Lag effect insights
        if 'lag_analysis' in self.weather_features:
            lag_data = self.weather_features['lag_analysis']
            
            if lag_data:
                avg_optimal_lag = np.mean([info['best_lag_minutes'] for info in lag_data.values()])
                max_improvement = max([info['lag_improvement'] for info in lag_data.values()])
                significant_lags = sum(1 for info in lag_data.values() if info['lag_improvement'] > 0.05)
                
                insights['lag_effects'] = {
                    'sensors_with_significant_lag': significant_lags,
                    'average_optimal_lag_minutes': float(avg_optimal_lag),
                    'max_correlation_improvement': float(max_improvement),
                    'lag_effectiveness': 'High' if significant_lags > len(lag_data) * 0.5 else 'Moderate'
                }
                
                print(f"\n⏰ LAG EFFECT INSIGHTS:")
                print(f"   Sensors with significant lag improvement: {significant_lags}/{len(lag_data)}")
                print(f"   Average optimal lag: {avg_optimal_lag:.0f} minutes")
                print(f"   Maximum improvement: {max_improvement:.3f}")
        
        # Diurnal pattern insights
        if 'diurnal_patterns' in self.weather_features:
            diurnal_info = self.weather_features['diurnal_patterns']
            
            cooling_peak = diurnal_info['cooling_peak_hour']
            cooling_min = diurnal_info['cooling_min_hour']
            
            print(f"\n🌅 DIURNAL PATTERNS:")
            print(f"   Cooling peak hour: {cooling_peak}:00")
            print(f"   Cooling minimum hour: {cooling_min}:00")
            
            # Analyze weather vs cooling timing
            if 'weather_patterns' in diurnal_info:
                weather_lags = []
                for sensor_id, weather_pattern in diurnal_info['weather_patterns'].items():
                    weather_peak = weather_pattern['peak_hour']
                    peak_lag = (cooling_peak - weather_peak) % 24
                    if peak_lag > 12:
                        peak_lag = peak_lag - 24
                    weather_lags.append(peak_lag)
                
                if weather_lags:
                    avg_peak_lag = np.mean(weather_lags)
                    print(f"   Average weather-to-cooling lag: {avg_peak_lag:.1f} hours")
        
        # Predictive recommendations
        recommendations = [
            "Use outdoor temperature differentials as primary weather predictors",
            "Implement 1-3 hour weather lag features for improved prediction accuracy",
            "Leverage diurnal weather patterns for time-of-day cooling forecasts",
            "Create temperature threshold features for cooling activation prediction",
            "Engineer weather trend features (rising/falling temperature patterns)",
            "Use weather station redundancy for robust environmental monitoring",
            "Implement weather-based adaptive control thresholds",
            "Create seasonal weather adjustment factors for year-round accuracy"
        ]
        
        print(f"\n🚀 WEATHER-BASED PREDICTIVE RECOMMENDATIONS:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
        
        insights['predictive_recommendations'] = recommendations
        
        return insights
    
    def save_weather_analysis(self, insights):
        """Save comprehensive weather analysis"""
        print(f"\n💾 9. SAVING WEATHER ANALYSIS")
        print("-" * 35)
        
        # Comprehensive weather report
        weather_report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'analysis_type': 'weather_cooling_correlation_analysis',
            'scope': 'Cross-building weather impact on B205 cooling demand',
            'insights': insights,
            'weather_features_summary': {
                'buildings_analyzed': list(self.weather_sensors.keys()),
                'weather_sensors_loaded': sum(len(sensors) for building in self.weather_data.values() 
                                            for sensors in building.values()),
                'correlation_analyses': len(self.weather_features.get('correlations', {})),
                'lag_analyses': len(self.weather_features.get('lag_analysis', {}))
            },
            'methodology': {
                'correlation_analysis': 'Pearson correlation between weather and cooling load',
                'lag_analysis': 'Time-shifted correlation analysis (0-6 hour lags)',
                'diurnal_analysis': 'Hourly pattern analysis for weather and cooling cycles',
                'feature_engineering': 'Temperature differentials, lag features, and pattern-based predictors'
            }
        }
        
        # Save main report
        with open(OUTPUTS_DIR / 'weather_cooling_analysis.json', 'w') as f:
            json.dump(weather_report, f, indent=2, default=str)
        
        # Save weather features for modeling
        weather_features_export = {}
        
        if 'correlations' in self.weather_features:
            weather_features_export['weather_correlations'] = self.weather_features['correlations']
        
        if 'lag_analysis' in self.weather_features:
            weather_features_export['optimal_lag_features'] = self.weather_features['lag_analysis']
        
        if 'engineered_features' in self.weather_features:
            weather_features_export['engineered_weather_features'] = self.weather_features['engineered_features']
        
        with open(OUTPUTS_DIR / 'weather_features_for_modeling.json', 'w') as f:
            json.dump(weather_features_export, f, indent=2, default=str)
        
        print(f"✅ Weather analysis saved to {OUTPUTS_DIR}")
        print(f"📊 Weather visualizations saved to {PLOTS_DIR}")
        
        return weather_report

def main():
    """Run comprehensive weather-cooling analysis"""
    
    analyzer = WeatherCoolingAnalysis()
    
    # Load weather sensors
    if not analyzer.load_weather_sensors():
        return
    
    # Load weather data
    if not analyzer.load_weather_data():
        return
    
    # Analyze weather-cooling correlations
    analyzer.analyze_weather_cooling_correlations()
    
    # Analyze lag effects
    analyzer.analyze_lag_effects()
    
    # Analyze diurnal patterns
    analyzer.analyze_diurnal_patterns()
    
    # Engineer weather features
    analyzer.engineer_weather_features()
    
    # Create visualizations
    analyzer.create_weather_visualizations()
    
    # Generate insights
    insights = analyzer.generate_weather_insights()
    
    # Save analysis
    report = analyzer.save_weather_analysis(insights)
    
    print(f"\n🎉 WEATHER-COOLING ANALYSIS COMPLETE!")
    print(f"Weather-based predictive features ready for advanced modeling!")

if __name__ == "__main__":
    main()