#!/usr/bin/env python3
"""
ELIAS AI FBO - Physics-Based Feature Engineering & Data Analysis
===============================================================

Comprehensive data analysis using building physics and metadata insights:
1. Temperature differential features (supply vs return)
2. Flow efficiency metrics (valve position vs flow rates)
3. System efficiency calculations
4. Water cooling system relationships
5. Building thermal dynamics

Based on enhanced metadata understanding of 5,835 sensors across building systems.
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
import json

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings")
PLOTS_DIR = Path("reports/physics_analysis")
OUTPUTS_DIR = Path("outputs/physics_analysis")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

class PhysicsBasedDataAnalysis:
    """Comprehensive physics-based analysis using building systems knowledge"""
    
    def __init__(self):
        self.metadata = None
        self.target_data = None
        self.wc_sensors = {}
        self.temperature_sensors = {}
        self.control_sensors = {}
        self.physics_features = {}
        
        print("🏗️ PHYSICS-BASED BUILDING SYSTEMS DATA ANALYSIS")
        print("=" * 65)
        print("Engineering features based on building physics and HVAC systems")
        print("")
    
    def load_metadata_and_target(self):
        """Load metadata and target sensor data"""
        print("📋 1. LOADING METADATA AND TARGET DATA")
        print("-" * 50)
        
        try:
            # Load metadata
            self.metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
            print(f"✅ Metadata loaded: {len(self.metadata)} sensors")
            
            # Load target sensor data
            target_sensor = "B205WC000.AM02"
            
            # Find target data across all months
            target_files = []
            for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                target_file = month_dir / "RBHU" / "B205" / f"{target_sensor}.parquet"
                if target_file.exists():
                    target_files.append(target_file)
            
            print(f"📊 Found target data files: {len(target_files)}")
            
            if target_files:
                # Load and combine target data
                target_dfs = []
                for file in sorted(target_files):
                    df = pd.read_parquet(file)
                    # Fix column names - data has 'time' and 'data' columns
                    df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    target_dfs.append(df)
                
                self.target_data = pd.concat(target_dfs, ignore_index=True)
                self.target_data = self.target_data.sort_values('timestamp').reset_index(drop=True)
                
                print(f"✅ Target data loaded: {len(self.target_data)} records")
                print(f"   Date range: {self.target_data['timestamp'].min()} to {self.target_data['timestamp'].max()}")
                print(f"   Target variable: RETURN TEMPERATURE CHILLED WATER")
                print(f"   Value range: {self.target_data['value'].min():.2f}°C to {self.target_data['value'].max():.2f}°C")
                
                return True
            else:
                print("❌ No target data found")
                return False
                
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def identify_related_sensors(self):
        """Identify sensors related to water cooling system"""
        print(f"\n🔗 2. IDENTIFYING RELATED SENSORS")
        print("-" * 50)
        
        # Water Cooling system sensors in B205
        wc_b205 = self.metadata[
            (self.metadata['building'] == 'B205') &
            (self.metadata['device_class'] == 'WC')
        ]
        
        print(f"🌊 Water Cooling Sensors in B205: {len(wc_b205)}")
        
        # Categorize by channel type
        for channel_type in wc_b205['bde_channel_typ'].unique():
            if pd.notna(channel_type):
                sensors = wc_b205[wc_b205['bde_channel_typ'] == channel_type]
                self.wc_sensors[channel_type] = sensors
                print(f"   {channel_type}: {len(sensors)} sensors")
        
        # Temperature sensors across B205
        temp_b205 = self.metadata[
            (self.metadata['building'] == 'B205') &
            (self.metadata['description'].str.contains('temperature|temp', case=False, na=False))
        ]
        
        print(f"\n🌡️ Temperature Sensors in B205: {len(temp_b205)}")
        
        # Categorize temperature sensors by system
        for device_class in temp_b205['device_class'].unique():
            if pd.notna(device_class):
                sensors = temp_b205[temp_b205['device_class'] == device_class]
                self.temperature_sensors[device_class] = sensors
                print(f"   {device_class}: {len(sensors)} temperature sensors")
        
        return self.wc_sensors, self.temperature_sensors
    
    def load_related_sensor_data(self, sample_sensors=20):
        """Load data for related sensors (sample for analysis)"""
        print(f"\n📊 3. LOADING RELATED SENSOR DATA")
        print("-" * 50)
        
        sensor_data = {}
        
        # Sample WC system sensors for analysis
        wc_ai_sensors = self.wc_sensors.get('AI', pd.DataFrame())
        if len(wc_ai_sensors) > 0:
            sample_wc = wc_ai_sensors.head(sample_sensors)
            
            print(f"🔍 Loading {len(sample_wc)} WC measurement sensors...")
            
            for _, sensor in sample_wc.iterrows():
                sensor_id = sensor['object_id']
                sensor_files = []
                
                # Find sensor files across months
                for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                    sensor_file = month_dir / "RBHU" / "B205" / f"{sensor_id}.parquet"
                    if sensor_file.exists():
                        sensor_files.append(sensor_file)
                
                if sensor_files:
                    try:
                        # Load first month for analysis
                        df = pd.read_parquet(sensor_files[0])
                        # Fix column names - data has 'time' and 'data' columns
                        df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        sensor_data[sensor_id] = {
                            'data': df,
                            'description': sensor['description'],
                            'device_class': sensor['device_class'],
                            'channel_type': sensor['bde_channel_typ']
                        }
                        print(f"   ✅ {sensor_id}: {sensor['description'][:50]}...")
                    except Exception as e:
                        print(f"   ❌ {sensor_id}: Error loading - {e}")
        
        print(f"\n✅ Loaded data for {len(sensor_data)} related sensors")
        return sensor_data
    
    def engineer_temperature_differentials(self, sensor_data):
        """Engineer temperature differential features"""
        print(f"\n🌡️ 4. TEMPERATURE DIFFERENTIAL ANALYSIS")
        print("-" * 50)
        
        differentials = {}
        
        # Find supply and return temperature pairs
        supply_sensors = []
        return_sensors = []
        
        for sensor_id, info in sensor_data.items():
            description = info['description'].lower()
            if 'supply' in description and 'temperature' in description:
                supply_sensors.append((sensor_id, info))
            elif 'return' in description and 'temperature' in description:
                return_sensors.append((sensor_id, info))
        
        print(f"📊 Found Temperature Sensors:")
        print(f"   Supply: {len(supply_sensors)}")
        print(f"   Return: {len(return_sensors)} (including target)")
        
        # Calculate differentials for available pairs
        if supply_sensors and return_sensors:
            print(f"\n🔄 Calculating Temperature Differentials:")
            
            for supply_id, supply_info in supply_sensors:
                for return_id, return_info in return_sensors:
                    # Match by similar naming pattern
                    supply_base = supply_id.split('.')[0]
                    return_base = return_id.split('.')[0]
                    
                    if supply_base.replace('AM01', '').replace('AM02', '') == return_base.replace('AM01', '').replace('AM02', ''):
                        try:
                            supply_df = supply_info['data'].set_index('timestamp')
                            return_df = return_info['data'].set_index('timestamp')
                            
                            # Merge on timestamp
                            merged = supply_df.merge(return_df, left_index=True, right_index=True, 
                                                   suffixes=('_supply', '_return'))
                            
                            if len(merged) > 100:  # Sufficient data
                                merged['temp_differential'] = merged['value_supply'] - merged['value_return']
                                
                                differentials[f"{supply_base}_differential"] = {
                                    'data': merged,
                                    'supply_sensor': supply_id,
                                    'return_sensor': return_id,
                                    'mean_diff': merged['temp_differential'].mean(),
                                    'std_diff': merged['temp_differential'].std()
                                }
                                
                                print(f"   ✅ {supply_base}: Δ={merged['temp_differential'].mean():.2f}±{merged['temp_differential'].std():.2f}°C")
                        
                        except Exception as e:
                            print(f"   ❌ {supply_base}: Error calculating - {e}")
        
        self.physics_features['temperature_differentials'] = differentials
        return differentials
    
    def analyze_system_efficiency(self, sensor_data):
        """Analyze system efficiency metrics"""
        print(f"\n⚙️ 5. SYSTEM EFFICIENCY ANALYSIS")  
        print("-" * 50)
        
        efficiency_metrics = {}
        
        # Load control outputs (AO) for efficiency analysis
        wc_ao_sensors = self.wc_sensors.get('AO', pd.DataFrame())
        
        if len(wc_ao_sensors) > 0:
            print(f"🔧 Loading {len(wc_ao_sensors)} control sensors...")
            
            control_data = {}
            for _, sensor in wc_ao_sensors.head(5).iterrows():  # Sample 5 controls
                sensor_id = sensor['object_id']
                
                try:
                    # Load control data (first month)
                    control_files = []
                    for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                        control_file = month_dir / "RBHU" / "B205" / f"{sensor_id}.parquet"
                        if control_file.exists():
                            control_files.append(control_file)
                    
                    if control_files:
                        df = pd.read_parquet(control_files[0])
                        # Fix column names - data has 'time' and 'data' columns
                        df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        control_data[sensor_id] = {
                            'data': df,
                            'description': sensor['description']
                        }
                        print(f"   ✅ {sensor_id}: {sensor['description']}")
                
                except Exception as e:
                    print(f"   ❌ {sensor_id}: Error - {e}")
            
            # Calculate efficiency metrics
            if control_data:
                print(f"\n📊 Efficiency Metrics:")
                
                for control_id, control_info in control_data.items():
                    control_df = control_info['data'].set_index('timestamp')
                    
                    # Calculate control variability (stability indicator)
                    control_std = control_df['value'].std()
                    control_mean = control_df['value'].mean()
                    
                    if control_mean != 0:
                        coefficient_of_variation = control_std / control_mean
                        
                        efficiency_metrics[control_id] = {
                            'description': control_info['description'],
                            'mean_output': control_mean,
                            'std_output': control_std,
                            'coefficient_of_variation': coefficient_of_variation,
                            'stability_score': 1 / (1 + coefficient_of_variation)  # Higher = more stable
                        }
                        
                        print(f"   {control_id[:15]}...: CV={coefficient_of_variation:.3f}, Stability={efficiency_metrics[control_id]['stability_score']:.3f}")
        
        self.physics_features['efficiency_metrics'] = efficiency_metrics
        return efficiency_metrics
    
    def analyze_temporal_patterns(self):
        """Analyze temporal patterns in target variable"""
        print(f"\n⏰ 6. TEMPORAL PATTERN ANALYSIS")
        print("-" * 50)
        
        if self.target_data is None:
            return {}
        
        target_df = self.target_data.copy()
        target_df['hour'] = target_df['timestamp'].dt.hour
        target_df['day_of_week'] = target_df['timestamp'].dt.dayofweek
        target_df['month'] = target_df['timestamp'].dt.month
        
        temporal_analysis = {}
        
        # Hourly patterns
        hourly_stats = target_df.groupby('hour')['value'].agg(['mean', 'std', 'count']).reset_index()
        peak_hour = hourly_stats.loc[hourly_stats['mean'].idxmax(), 'hour']
        min_hour = hourly_stats.loc[hourly_stats['mean'].idxmin(), 'hour']
        
        print(f"🕐 Hourly Patterns:")
        print(f"   Peak cooling (highest temp): {peak_hour}:00")
        print(f"   Minimum cooling (lowest temp): {min_hour}:00") 
        print(f"   Daily variation: {hourly_stats['mean'].max() - hourly_stats['mean'].min():.2f}°C")
        
        temporal_analysis['hourly'] = hourly_stats
        
        # Daily patterns
        daily_stats = target_df.groupby('day_of_week')['value'].agg(['mean', 'std', 'count']).reset_index()
        weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_stats['day_name'] = [weekdays[int(d)] for d in daily_stats['day_of_week']]
        
        print(f"\n📅 Daily Patterns:")
        for _, row in daily_stats.iterrows():
            print(f"   {row['day_name']}: {row['mean']:.2f}±{row['std']:.2f}°C")
        
        temporal_analysis['daily'] = daily_stats
        
        # Monthly trends
        monthly_stats = target_df.groupby('month')['value'].agg(['mean', 'std', 'count']).reset_index()
        
        print(f"\n📊 Monthly Trends:")
        for _, row in monthly_stats.iterrows():
            print(f"   Month {int(row['month'])}: {row['mean']:.2f}±{row['std']:.2f}°C")
        
        temporal_analysis['monthly'] = monthly_stats
        
        self.physics_features['temporal_patterns'] = temporal_analysis
        return temporal_analysis
    
    def calculate_feature_correlations(self, sensor_data):
        """Calculate correlations between engineered features and target"""
        print(f"\n🔗 7. FEATURE CORRELATION ANALYSIS")
        print("-" * 50)
        
        correlations = {}
        
        # Correlate temperature differentials with target
        if 'temperature_differentials' in self.physics_features:
            print(f"🌡️ Temperature Differential Correlations:")
            
            for diff_name, diff_info in self.physics_features['temperature_differentials'].items():
                try:
                    # Align differential with target data
                    target_ts = self.target_data.set_index('timestamp')
                    diff_data = diff_info['data']
                    
                    merged = target_ts.merge(diff_data[['temp_differential']], 
                                           left_index=True, right_index=True)
                    
                    if len(merged) > 50:
                        corr, p_value = pearsonr(merged['value'], merged['temp_differential'])
                        correlations[f"temp_diff_{diff_name}"] = {
                            'correlation': corr,
                            'p_value': p_value,
                            'sample_size': len(merged)
                        }
                        
                        print(f"   {diff_name}: r={corr:.3f} (p={p_value:.3f}, n={len(merged)})")
                
                except Exception as e:
                    print(f"   ❌ {diff_name}: Error - {e}")
        
        # Correlate individual sensors with target
        print(f"\n📊 Individual Sensor Correlations:")
        
        for sensor_id, info in list(sensor_data.items())[:10]:  # Top 10 sensors
            try:
                sensor_ts = info['data'].set_index('timestamp')
                target_ts = self.target_data.set_index('timestamp')
                
                merged = target_ts.merge(sensor_ts[['value']], 
                                       left_index=True, right_index=True, 
                                       suffixes=('_target', '_sensor'))
                
                if len(merged) > 50:
                    corr, p_value = pearsonr(merged['value_target'], merged['value_sensor'])
                    correlations[sensor_id] = {
                        'correlation': corr,
                        'p_value': p_value,
                        'sample_size': len(merged),
                        'description': info['description'][:30]
                    }
                    
                    print(f"   {sensor_id[:15]}...: r={corr:.3f} ({info['description'][:30]}...)")
            
            except Exception as e:
                continue
        
        self.physics_features['correlations'] = correlations
        return correlations
    
    def create_physics_visualizations(self):
        """Create physics-based visualizations"""
        print(f"\n📈 8. CREATING PHYSICS VISUALIZATIONS")
        print("-" * 50)
        
        # 1. Target variable temporal patterns
        if self.target_data is not None:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Physics-Based Data Analysis - Target Variable', fontsize=16)
            
            # Time series
            target_sample = self.target_data.head(1000)  # Sample for visibility
            axes[0, 0].plot(target_sample['timestamp'], target_sample['value'])
            axes[0, 0].set_title('Chilled Water Return Temperature')
            axes[0, 0].set_xlabel('Time')
            axes[0, 0].set_ylabel('Temperature (°C)')
            axes[0, 0].tick_params(axis='x', rotation=45)
            
            # Distribution
            axes[0, 1].hist(self.target_data['value'], bins=50, alpha=0.7, color='skyblue')
            axes[0, 1].set_title('Temperature Distribution')
            axes[0, 1].set_xlabel('Temperature (°C)')
            axes[0, 1].set_ylabel('Frequency')
            
            # Hourly patterns
            if 'temporal_patterns' in self.physics_features:
                hourly_data = self.physics_features['temporal_patterns']['hourly']
                axes[1, 0].plot(hourly_data['hour'], hourly_data['mean'], marker='o')
                axes[1, 0].fill_between(hourly_data['hour'], 
                                      hourly_data['mean'] - hourly_data['std'],
                                      hourly_data['mean'] + hourly_data['std'], 
                                      alpha=0.3)
                axes[1, 0].set_title('Hourly Temperature Pattern')
                axes[1, 0].set_xlabel('Hour of Day')
                axes[1, 0].set_ylabel('Temperature (°C)')
                axes[1, 0].grid(True, alpha=0.3)
                
                # Daily patterns
                daily_data = self.physics_features['temporal_patterns']['daily']
                axes[1, 1].bar(daily_data['day_name'], daily_data['mean'], 
                              yerr=daily_data['std'], capsize=5, alpha=0.7)
                axes[1, 1].set_title('Daily Temperature Pattern')
                axes[1, 1].set_xlabel('Day of Week')
                axes[1, 1].set_ylabel('Temperature (°C)')
                axes[1, 1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / 'target_physics_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        # 2. Temperature differentials
        if 'temperature_differentials' in self.physics_features:
            differentials = self.physics_features['temperature_differentials']
            
            if differentials:
                fig, axes = plt.subplots(1, 2, figsize=(16, 6))
                fig.suptitle('Temperature Differential Analysis', fontsize=16)
                
                # Differential time series
                for i, (name, info) in enumerate(list(differentials.items())[:3]):
                    sample_data = info['data'].head(500)
                    axes[0].plot(sample_data.index, sample_data['temp_differential'], 
                               label=f"{name} (μ={info['mean_diff']:.1f}°C)", alpha=0.7)
                
                axes[0].set_title('Temperature Differentials Over Time')
                axes[0].set_xlabel('Time')
                axes[0].set_ylabel('ΔT (°C)')
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)
                
                # Differential distribution
                all_diffs = []
                for name, info in differentials.items():
                    all_diffs.extend(info['data']['temp_differential'].values)
                
                axes[1].hist(all_diffs, bins=50, alpha=0.7, color='orange')
                axes[1].set_title('Temperature Differential Distribution')
                axes[1].set_xlabel('ΔT (°C)')
                axes[1].set_ylabel('Frequency')
                axes[1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(PLOTS_DIR / 'temperature_differentials.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        print(f"✅ Physics visualizations saved to {PLOTS_DIR}")
    
    def generate_physics_insights(self):
        """Generate physics-based insights"""
        print(f"\n🧠 9. PHYSICS-BASED INSIGHTS")
        print("=" * 50)
        
        insights = {
            'target_characteristics': {},
            'temperature_relationships': {},
            'system_efficiency': {},
            'temporal_patterns': {},
            'feature_recommendations': []
        }
        
        # Target characteristics
        if self.target_data is not None:
            insights['target_characteristics'] = {
                'mean_temperature': float(self.target_data['value'].mean()),
                'temperature_range': float(self.target_data['value'].max() - self.target_data['value'].min()),
                'variability': float(self.target_data['value'].std()),
                'data_points': len(self.target_data)
            }
            
            print(f"🎯 TARGET CHARACTERISTICS:")
            print(f"   Mean temperature: {insights['target_characteristics']['mean_temperature']:.2f}°C")
            print(f"   Temperature range: {insights['target_characteristics']['temperature_range']:.2f}°C") 
            print(f"   Variability (σ): {insights['target_characteristics']['variability']:.2f}°C")
        
        # Temperature relationships
        if 'temperature_differentials' in self.physics_features:
            temp_diffs = self.physics_features['temperature_differentials']
            if temp_diffs:
                avg_differential = np.mean([info['mean_diff'] for info in temp_diffs.values()])
                insights['temperature_relationships'] = {
                    'differential_count': len(temp_diffs),
                    'average_differential': float(avg_differential),
                    'differential_names': list(temp_diffs.keys())
                }
                
                print(f"\n🌡️ TEMPERATURE RELATIONSHIPS:")
                print(f"   Differential pairs found: {len(temp_diffs)}")
                print(f"   Average ΔT: {avg_differential:.2f}°C")
        
        # Correlations
        if 'correlations' in self.physics_features:
            correlations = self.physics_features['correlations']
            
            # Find strongest correlations
            strong_corrs = [(k, v['correlation']) for k, v in correlations.items() 
                          if abs(v['correlation']) > 0.3]
            strong_corrs.sort(key=lambda x: abs(x[1]), reverse=True)
            
            print(f"\n🔗 STRONGEST CORRELATIONS:")
            for sensor, corr in strong_corrs[:5]:
                print(f"   {sensor[:20]}...: r={corr:.3f}")
        
        # Feature recommendations
        recommendations = [
            "Temperature differential features (supply-return) show system load",
            "Hourly patterns indicate occupancy-driven demand cycles", 
            "Control output stability metrics reveal system efficiency",
            "Cross-system temperature relationships for thermal interactions",
            "Lag features for thermal mass effects (building response delays)",
            "Weather correlation features for external load prediction",
            "Valve position vs flow efficiency ratios",
            "System cycling pattern features (equipment on/off behavior)"
        ]
        
        print(f"\n🚀 FEATURE ENGINEERING RECOMMENDATIONS:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
        
        insights['feature_recommendations'] = recommendations
        
        return insights
    
    def save_physics_analysis(self, insights):
        """Save comprehensive physics analysis"""
        print(f"\n💾 10. SAVING PHYSICS ANALYSIS")
        print("-" * 40)
        
        # Comprehensive report
        analysis_report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'analysis_type': 'physics_based_building_systems',
            'target_sensor': 'B205WC000.AM02 - RETURN TEMPERATURE CHILLED WATER',
            'insights': insights,
            'physics_features': {
                'temperature_differentials': len(self.physics_features.get('temperature_differentials', {})),
                'efficiency_metrics': len(self.physics_features.get('efficiency_metrics', {})),
                'temporal_patterns': bool(self.physics_features.get('temporal_patterns')),
                'correlation_count': len(self.physics_features.get('correlations', {}))
            },
            'methodology': {
                'approach': 'Building physics and HVAC systems knowledge',
                'data_source': 'Water Cooling (WC) system sensors in B205',
                'feature_types': ['temperature_differentials', 'system_efficiency', 'temporal_patterns'],
                'analysis_scope': 'Physics-based feature engineering for cooling load prediction'
            }
        }
        
        # Save main report
        with open(OUTPUTS_DIR / 'physics_analysis_report.json', 'w') as f:
            json.dump(analysis_report, f, indent=2, default=str)
        
        # Save physics features for modeling
        physics_features_export = {}
        
        # Export temperature differentials
        if 'temperature_differentials' in self.physics_features:
            physics_features_export['temperature_differentials'] = {}
            for name, info in self.physics_features['temperature_differentials'].items():
                physics_features_export['temperature_differentials'][name] = {
                    'mean_differential': info['mean_diff'],
                    'std_differential': info['std_diff'],
                    'supply_sensor': info['supply_sensor'],
                    'return_sensor': info['return_sensor']
                }
        
        # Export correlations
        if 'correlations' in self.physics_features:
            physics_features_export['sensor_correlations'] = self.physics_features['correlations']
        
        with open(OUTPUTS_DIR / 'physics_features_for_modeling.json', 'w') as f:
            json.dump(physics_features_export, f, indent=2, default=str)
        
        print(f"✅ Physics analysis saved to {OUTPUTS_DIR}")
        print(f"📊 Visualizations saved to {PLOTS_DIR}")
        
        return analysis_report

def main():
    """Run comprehensive physics-based data analysis"""
    
    analyzer = PhysicsBasedDataAnalysis()
    
    # Load metadata and target data
    if not analyzer.load_metadata_and_target():
        return
    
    # Identify related sensors
    analyzer.identify_related_sensors()
    
    # Load sample sensor data for analysis
    sensor_data = analyzer.load_related_sensor_data(sample_sensors=15)
    
    # Engineer temperature differentials
    analyzer.engineer_temperature_differentials(sensor_data)
    
    # Analyze system efficiency
    analyzer.analyze_system_efficiency(sensor_data)
    
    # Analyze temporal patterns
    analyzer.analyze_temporal_patterns()
    
    # Calculate feature correlations
    analyzer.calculate_feature_correlations(sensor_data)
    
    # Create visualizations
    analyzer.create_physics_visualizations()
    
    # Generate insights
    insights = analyzer.generate_physics_insights()
    
    # Save analysis
    report = analyzer.save_physics_analysis(insights)
    
    print(f"\n🎉 PHYSICS-BASED DATA ANALYSIS COMPLETE!")
    print(f"Ready for advanced feature engineering and modeling!")

if __name__ == "__main__":
    main()