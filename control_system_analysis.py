#!/usr/bin/env python3
"""
ELIAS AI FBO - Control System Features Analysis
==============================================

Advanced control system analysis focusing on:
1. Pump control efficiency (speed vs load relationship)
2. Valve position optimization patterns
3. Control loop performance metrics
4. System response characteristics
5. Equipment cycling behavior

Building on our physics analysis to create control-based predictive features.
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
from scipy.signal import find_peaks
import json

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings")
PLOTS_DIR = Path("reports/control_analysis")
OUTPUTS_DIR = Path("outputs/control_analysis")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

class ControlSystemAnalysis:
    """Advanced control system analysis for building HVAC optimization"""
    
    def __init__(self):
        self.metadata = None
        self.target_data = None
        self.control_sensors = {}
        self.measurement_sensors = {}
        self.control_features = {}
        
        print("⚙️ ADVANCED CONTROL SYSTEM ANALYSIS")
        print("=" * 55)
        print("Analyzing pump controls, valve positions, and system efficiency")
        print("")
    
    def load_data_and_sensors(self):
        """Load metadata, target data, and identify control sensors"""
        print("📋 1. LOADING CONTROL SYSTEM DATA")
        print("-" * 45)
        
        try:
            # Load metadata
            self.metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
            print(f"✅ Metadata loaded: {len(self.metadata)} sensors")
            
            # Load target data (from physics analysis results)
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
                
                print(f"✅ Target data: {len(self.target_data)} records")
            
            # Identify control sensors (AO) in B205
            control_b205 = self.metadata[
                (self.metadata['building'] == 'B205') &
                (self.metadata['bde_channel_typ'] == 'AO')
            ]
            
            print(f"🎛️ Control Outputs (AO) in B205: {len(control_b205)}")
            
            # Categorize by device class and control type
            for device_class in control_b205['device_class'].unique():
                if pd.notna(device_class):
                    sensors = control_b205[control_b205['device_class'] == device_class]
                    self.control_sensors[device_class] = sensors
                    print(f"   {device_class}: {len(sensors)} control outputs")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def analyze_pump_controls(self):
        """Analyze pump speed controls and efficiency"""
        print(f"\n🔄 2. PUMP CONTROL ANALYSIS")
        print("-" * 35)
        
        pump_analysis = {}
        
        # Find pump speed controls
        wc_controls = self.control_sensors.get('WC', pd.DataFrame())
        pump_controls = wc_controls[
            wc_controls['description'].str.contains('pump|speed', case=False, na=False)
        ]
        
        print(f"🔧 Found {len(pump_controls)} pump control sensors:")
        
        pump_data = {}
        for _, sensor in pump_controls.iterrows():
            sensor_id = sensor['object_id']
            description = sensor['description']
            
            print(f"   📊 Loading {sensor_id}: {description}")
            
            # Load pump control data (first month for analysis)
            try:
                sensor_files = []
                for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                    sensor_file = month_dir / "RBHU" / "B205" / f"{sensor_id}.parquet"
                    if sensor_file.exists():
                        sensor_files.append(sensor_file)
                
                if sensor_files:
                    df = pd.read_parquet(sensor_files[0])  # First month
                    df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Pump performance metrics
                    pump_metrics = {
                        'sensor_id': sensor_id,
                        'description': description,
                        'mean_speed': df['value'].mean(),
                        'max_speed': df['value'].max(),
                        'min_speed': df['value'].min(),
                        'speed_variability': df['value'].std(),
                        'operating_ratio': (df['value'] > 0).mean(),  # Fraction of time running
                        'data': df.head(2000)  # Sample for analysis
                    }
                    
                    # Identify cycling behavior
                    speed_changes = np.abs(np.diff(df['value']))
                    pump_metrics['cycling_frequency'] = np.mean(speed_changes > 0.1)
                    
                    pump_data[sensor_id] = pump_metrics
                    
                    print(f"      Speed range: {pump_metrics['min_speed']:.1f} - {pump_metrics['max_speed']:.1f}")
                    print(f"      Operating: {pump_metrics['operating_ratio']*100:.1f}% of time")
                    print(f"      Cycling: {pump_metrics['cycling_frequency']:.3f} frequency")
            
            except Exception as e:
                print(f"      ❌ Error loading: {e}")
        
        self.control_features['pump_analysis'] = pump_data
        
        # Analyze pump coordination (multiple pumps working together)
        if len(pump_data) > 1:
            print(f"\n🔄 Pump Coordination Analysis:")
            
            pump_ids = list(pump_data.keys())
            coordination_metrics = {}
            
            for i, pump1_id in enumerate(pump_ids):
                for pump2_id in pump_ids[i+1:]:
                    try:
                        pump1_df = pump_data[pump1_id]['data'].set_index('timestamp')
                        pump2_df = pump_data[pump2_id]['data'].set_index('timestamp')
                        
                        # Merge on timestamp
                        merged = pump1_df.merge(pump2_df, left_index=True, right_index=True,
                                              suffixes=('_1', '_2'))
                        
                        if len(merged) > 100:
                            # Correlation between pump speeds
                            corr, p_val = pearsonr(merged['value_1'], merged['value_2'])
                            
                            # Load balancing analysis
                            total_load = merged['value_1'] + merged['value_2']
                            load_balance = np.abs(merged['value_1'] - merged['value_2']) / (total_load + 0.001)
                            
                            coordination_metrics[f"{pump1_id}_{pump2_id}"] = {
                                'speed_correlation': corr,
                                'p_value': p_val,
                                'avg_load_balance': load_balance.mean(),
                                'simultaneous_operation': ((merged['value_1'] > 0) & (merged['value_2'] > 0)).mean()
                            }
                            
                            print(f"   {pump1_id[-5:]} ↔ {pump2_id[-5:]}: r={corr:.3f}, Balance={load_balance.mean():.3f}")
                    
                    except Exception as e:
                        continue
            
            self.control_features['pump_coordination'] = coordination_metrics
        
        return pump_data
    
    def analyze_valve_controls(self):
        """Analyze valve position controls and efficiency"""
        print(f"\n🚰 3. VALVE CONTROL ANALYSIS")
        print("-" * 35)
        
        # Find valve position controls
        wc_controls = self.control_sensors.get('WC', pd.DataFrame())
        valve_controls = wc_controls[
            wc_controls['description'].str.contains('valve|position|damper', case=False, na=False)
        ]
        
        print(f"🎛️ Found {len(valve_controls)} valve control sensors")
        
        valve_data = {}
        
        for _, sensor in valve_controls.head(5).iterrows():  # Analyze top 5 valves
            sensor_id = sensor['object_id']
            description = sensor['description']
            
            print(f"   📊 Analyzing {sensor_id}: {description[:40]}...")
            
            try:
                # Load valve data
                sensor_files = []
                for month_dir in DATA_DIR.glob("RBHU-2025-*"):
                    sensor_file = month_dir / "RBHU" / "B205" / f"{sensor_id}.parquet"
                    if sensor_file.exists():
                        sensor_files.append(sensor_file)
                
                if sensor_files:
                    df = pd.read_parquet(sensor_files[0])
                    df = df.rename(columns={'time': 'timestamp', 'data': 'value'})
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Valve performance metrics
                    valve_metrics = {
                        'sensor_id': sensor_id,
                        'description': description,
                        'mean_position': df['value'].mean(),
                        'position_range': df['value'].max() - df['value'].min(),
                        'position_std': df['value'].std(),
                        'fully_open_time': (df['value'] > 90).mean() if df['value'].max() > 50 else 0,
                        'fully_closed_time': (df['value'] < 10).mean(),
                        'data': df.head(2000)
                    }
                    
                    # Control stability analysis
                    position_changes = np.abs(np.diff(df['value']))
                    valve_metrics['control_stability'] = 1 / (1 + np.mean(position_changes))
                    
                    # Hunting detection (rapid back-and-forth movement)
                    peaks, _ = find_peaks(position_changes, height=np.percentile(position_changes, 90))
                    valve_metrics['hunting_frequency'] = len(peaks) / (len(df) / 1440)  # per day
                    
                    valve_data[sensor_id] = valve_metrics
                    
                    print(f"      Position: {valve_metrics['mean_position']:.1f}% (±{valve_metrics['position_std']:.1f})")
                    print(f"      Stability: {valve_metrics['control_stability']:.3f}")
                    print(f"      Hunting: {valve_metrics['hunting_frequency']:.2f} events/day")
            
            except Exception as e:
                print(f"      ❌ Error: {e}")
        
        self.control_features['valve_analysis'] = valve_data
        return valve_data
    
    def analyze_control_target_relationships(self):
        """Analyze how control outputs relate to target cooling load"""
        print(f"\n🎯 4. CONTROL-TARGET RELATIONSHIPS")
        print("-" * 40)
        
        relationships = {}
        
        # Analyze pump speeds vs target temperature
        if 'pump_analysis' in self.control_features:
            print(f"🔄 Pump Speed vs Cooling Load:")
            
            target_ts = self.target_data.set_index('timestamp')
            
            for pump_id, pump_info in self.control_features['pump_analysis'].items():
                try:
                    pump_ts = pump_info['data'].set_index('timestamp')
                    
                    # Merge pump and target data
                    merged = target_ts.merge(pump_ts[['value']], left_index=True, right_index=True,
                                           suffixes=('_target', '_pump'))
                    
                    if len(merged) > 100:
                        # Direct correlation
                        corr, p_val = pearsonr(merged['value_target'], merged['value_pump'])
                        
                        # Lag analysis (pump response to cooling demand)
                        lag_corrs = []
                        for lag_minutes in [0, 10, 30, 60]:
                            try:
                                lagged_pump = pump_ts['value'].shift(freq=f'{lag_minutes}T')
                                merged_lag = target_ts.merge(lagged_pump.to_frame('pump_lag'), 
                                                           left_index=True, right_index=True)
                                if len(merged_lag) > 50:
                                    lag_corr, _ = pearsonr(merged_lag['value'], merged_lag['pump_lag'])
                                    lag_corrs.append((lag_minutes, lag_corr))
                            except:
                                continue
                        
                        best_lag = max(lag_corrs, key=lambda x: abs(x[1])) if lag_corrs else (0, corr)
                        
                        relationships[pump_id] = {
                            'direct_correlation': corr,
                            'p_value': p_val,
                            'best_lag_minutes': best_lag[0],
                            'best_lag_correlation': best_lag[1],
                            'sample_size': len(merged),
                            'description': pump_info['description']
                        }
                        
                        print(f"   {pump_id[-8:]}: r={corr:.3f}, Best lag={best_lag[0]}min (r={best_lag[1]:.3f})")
                
                except Exception as e:
                    print(f"   ❌ {pump_id}: Error - {e}")
        
        # Analyze valve positions vs target
        if 'valve_analysis' in self.control_features:
            print(f"\n🚰 Valve Position vs Cooling Load:")
            
            for valve_id, valve_info in self.control_features['valve_analysis'].items():
                try:
                    valve_ts = valve_info['data'].set_index('timestamp')
                    
                    merged = target_ts.merge(valve_ts[['value']], left_index=True, right_index=True,
                                           suffixes=('_target', '_valve'))
                    
                    if len(merged) > 100:
                        corr, p_val = pearsonr(merged['value_target'], merged['value_valve'])
                        
                        relationships[valve_id] = {
                            'direct_correlation': corr,
                            'p_value': p_val,
                            'sample_size': len(merged),
                            'description': valve_info['description']
                        }
                        
                        print(f"   {valve_id[-8:]}: r={corr:.3f} ({valve_info['description'][:30]}...)")
                
                except Exception as e:
                    continue
        
        self.control_features['control_target_relationships'] = relationships
        return relationships
    
    def analyze_system_response_characteristics(self):
        """Analyze system response times and dynamics"""
        print(f"\n⚡ 5. SYSTEM RESPONSE ANALYSIS")
        print("-" * 35)
        
        response_analysis = {}
        
        if self.target_data is not None:
            target_ts = self.target_data.set_index('timestamp').sort_index()
            
            # Calculate temperature change rates
            target_ts['temp_change'] = target_ts['value'].diff()
            target_ts['temp_change_rate'] = target_ts['temp_change'] / target_ts.index.to_series().diff().dt.total_seconds() * 60  # °C/min
            
            # Identify rapid temperature changes (system responses)
            rapid_changes = target_ts[np.abs(target_ts['temp_change_rate']) > 0.05]  # >0.05°C/min
            
            print(f"📊 Temperature Response Characteristics:")
            print(f"   Rapid changes detected: {len(rapid_changes)}")
            print(f"   Max heating rate: {target_ts['temp_change_rate'].max():.3f} °C/min")
            print(f"   Max cooling rate: {target_ts['temp_change_rate'].min():.3f} °C/min")
            print(f"   Avg response magnitude: {np.abs(target_ts['temp_change_rate']).mean():.4f} °C/min")
            
            response_analysis['temperature_dynamics'] = {
                'rapid_changes_count': len(rapid_changes),
                'max_heating_rate': float(target_ts['temp_change_rate'].max()),
                'max_cooling_rate': float(target_ts['temp_change_rate'].min()),
                'avg_response_rate': float(np.abs(target_ts['temp_change_rate']).mean()),
                'response_variability': float(target_ts['temp_change_rate'].std())
            }
            
            # Analyze system inertia (time to stabilize after changes)
            print(f"\n🔄 System Inertia Analysis:")
            
            # Find periods of stability (low temperature change rate)
            stable_periods = target_ts[np.abs(target_ts['temp_change_rate']) < 0.01]
            unstable_periods = target_ts[np.abs(target_ts['temp_change_rate']) >= 0.01]
            
            stability_ratio = len(stable_periods) / len(target_ts)
            
            print(f"   System stability: {stability_ratio*100:.1f}% of time")
            print(f"   Stable periods: {len(stable_periods)} records")
            print(f"   Dynamic periods: {len(unstable_periods)} records")
            
            response_analysis['system_inertia'] = {
                'stability_ratio': float(stability_ratio),
                'stable_periods_count': len(stable_periods),
                'dynamic_periods_count': len(unstable_periods)
            }
        
        self.control_features['response_analysis'] = response_analysis
        return response_analysis
    
    def engineer_control_based_features(self):
        """Engineer advanced control-based features"""
        print(f"\n🔧 6. CONTROL FEATURE ENGINEERING")
        print("-" * 40)
        
        engineered_features = {}
        
        # 1. Pump efficiency features
        if 'pump_analysis' in self.control_features:
            pump_features = {}
            
            print(f"🔄 Pump Efficiency Features:")
            
            for pump_id, pump_info in self.control_features['pump_analysis'].items():
                # Energy efficiency proxy (speed vs operating time)
                efficiency_score = pump_info['operating_ratio'] / (pump_info['speed_variability'] + 0.001)
                
                # Operational stability
                stability_score = pump_info['operating_ratio'] * (1 - pump_info['cycling_frequency'])
                
                pump_features[pump_id] = {
                    'efficiency_score': efficiency_score,
                    'stability_score': stability_score,
                    'load_factor': pump_info['mean_speed'] / pump_info['max_speed'] if pump_info['max_speed'] > 0 else 0
                }
                
                print(f"   {pump_id[-8:]}: Eff={efficiency_score:.3f}, Stab={stability_score:.3f}")
            
            engineered_features['pump_features'] = pump_features
        
        # 2. Valve performance features
        if 'valve_analysis' in self.control_features:
            valve_features = {}
            
            print(f"\n🚰 Valve Performance Features:")
            
            for valve_id, valve_info in self.control_features['valve_analysis'].items():
                # Control precision (inverse of hunting frequency)
                control_precision = 1 / (1 + valve_info['hunting_frequency'])
                
                # Utilization efficiency (how well valve range is used)
                utilization_score = valve_info['position_range'] / 100.0  # Assuming 0-100% range
                
                valve_features[valve_id] = {
                    'control_precision': control_precision,
                    'utilization_score': utilization_score,
                    'response_stability': valve_info['control_stability']
                }
                
                print(f"   {valve_id[-8:]}: Precision={control_precision:.3f}, Util={utilization_score:.3f}")
            
            engineered_features['valve_features'] = valve_features
        
        # 3. System coordination features
        if 'pump_coordination' in self.control_features:
            coordination_features = {}
            
            print(f"\n⚙️ System Coordination Features:")
            
            for pair_id, coord_info in self.control_features['pump_coordination'].items():
                # Coordination efficiency (high correlation + good load balance)
                coord_efficiency = abs(coord_info['speed_correlation']) * (1 - coord_info['avg_load_balance'])
                
                coordination_features[pair_id] = {
                    'coordination_efficiency': coord_efficiency,
                    'simultaneous_operation_ratio': coord_info['simultaneous_operation']
                }
                
                print(f"   {pair_id[-10:]}: Coord={coord_efficiency:.3f}")
            
            engineered_features['coordination_features'] = coordination_features
        
        self.control_features['engineered_features'] = engineered_features
        return engineered_features
    
    def create_control_visualizations(self):
        """Create control system visualizations"""
        print(f"\n📊 7. CREATING CONTROL VISUALIZATIONS")
        print("-" * 45)
        
        # 1. Pump analysis visualization
        if 'pump_analysis' in self.control_features:
            pump_data = self.control_features['pump_analysis']
            
            if pump_data:
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                fig.suptitle('Pump Control System Analysis', fontsize=16)
                
                # Pump speeds over time
                for i, (pump_id, pump_info) in enumerate(list(pump_data.items())[:3]):
                    sample_data = pump_info['data'].head(500)
                    axes[0, 0].plot(sample_data['timestamp'], sample_data['value'], 
                                   label=f"{pump_id[-5:]} ({pump_info['mean_speed']:.1f}%)", alpha=0.7)
                
                axes[0, 0].set_title('Pump Speed Profiles')
                axes[0, 0].set_xlabel('Time')
                axes[0, 0].set_ylabel('Speed (%)')
                axes[0, 0].legend()
                axes[0, 0].tick_params(axis='x', rotation=45)
                
                # Pump efficiency metrics
                pump_ids = [pump_id[-5:] for pump_id in pump_data.keys()]
                operating_ratios = [info['operating_ratio'] for info in pump_data.values()]
                cycling_freqs = [info['cycling_frequency'] for info in pump_data.values()]
                
                x = np.arange(len(pump_ids))
                width = 0.35
                
                axes[0, 1].bar(x - width/2, operating_ratios, width, label='Operating Ratio', alpha=0.7)
                axes[0, 1].bar(x + width/2, cycling_freqs, width, label='Cycling Frequency', alpha=0.7)
                axes[0, 1].set_title('Pump Operating Characteristics')
                axes[0, 1].set_xlabel('Pump ID')
                axes[0, 1].set_xticks(x)
                axes[0, 1].set_xticklabels(pump_ids)
                axes[0, 1].legend()
                
                # Speed distribution
                all_speeds = []
                for pump_info in pump_data.values():
                    all_speeds.extend(pump_info['data']['value'].values)
                
                axes[1, 0].hist(all_speeds, bins=50, alpha=0.7, color='skyblue')
                axes[1, 0].set_title('Pump Speed Distribution')
                axes[1, 0].set_xlabel('Speed (%)')
                axes[1, 0].set_ylabel('Frequency')
                
                # Control-target correlation
                if 'control_target_relationships' in self.control_features:
                    relationships = self.control_features['control_target_relationships']
                    pump_corrs = [(k, v['direct_correlation']) for k, v in relationships.items() 
                                 if k in pump_data.keys()]
                    
                    if pump_corrs:
                        ids, corrs = zip(*pump_corrs)
                        axes[1, 1].bar([id[-5:] for id in ids], corrs, color='orange', alpha=0.7)
                        axes[1, 1].set_title('Pump-Target Correlations')
                        axes[1, 1].set_xlabel('Pump ID')
                        axes[1, 1].set_ylabel('Correlation with Target')
                        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
                
                plt.tight_layout()
                plt.savefig(PLOTS_DIR / 'pump_control_analysis.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        # 2. System response visualization
        if 'response_analysis' in self.control_features and self.target_data is not None:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            fig.suptitle('System Response Characteristics', fontsize=16)
            
            # Temperature change rates
            target_ts = self.target_data.set_index('timestamp').sort_index()
            target_ts['temp_change_rate'] = target_ts['value'].diff() / target_ts.index.to_series().diff().dt.total_seconds() * 60
            
            sample_data = target_ts.head(1000)
            axes[0].plot(sample_data.index, sample_data['temp_change_rate'], alpha=0.7, color='red')
            axes[0].set_title('Temperature Change Rate')
            axes[0].set_xlabel('Time')
            axes[0].set_ylabel('Rate (°C/min)')
            axes[0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[0].tick_params(axis='x', rotation=45)
            
            # Response rate distribution
            axes[1].hist(target_ts['temp_change_rate'].dropna(), bins=50, alpha=0.7, color='orange')
            axes[1].set_title('System Response Rate Distribution')
            axes[1].set_xlabel('Temperature Change Rate (°C/min)')
            axes[1].set_ylabel('Frequency')
            axes[1].axvline(x=0, color='black', linestyle='--', alpha=0.5)
            
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / 'system_response_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"✅ Control visualizations saved to {PLOTS_DIR}")
    
    def generate_control_insights(self):
        """Generate control system insights"""
        print(f"\n🧠 8. CONTROL SYSTEM INSIGHTS")
        print("=" * 45)
        
        insights = {
            'pump_performance': {},
            'valve_optimization': {},
            'system_efficiency': {},
            'control_recommendations': []
        }
        
        # Pump performance insights
        if 'pump_analysis' in self.control_features:
            pump_data = self.control_features['pump_analysis']
            
            total_pumps = len(pump_data)
            avg_operating_ratio = np.mean([info['operating_ratio'] for info in pump_data.values()])
            avg_cycling = np.mean([info['cycling_frequency'] for info in pump_data.values()])
            
            insights['pump_performance'] = {
                'total_pumps': total_pumps,
                'average_operating_ratio': float(avg_operating_ratio),
                'average_cycling_frequency': float(avg_cycling),
                'efficiency_assessment': 'High' if avg_operating_ratio > 0.7 and avg_cycling < 0.1 else 'Moderate'
            }
            
            print(f"🔄 PUMP PERFORMANCE:")
            print(f"   Total pumps analyzed: {total_pumps}")
            print(f"   Average operating ratio: {avg_operating_ratio*100:.1f}%")
            print(f"   Average cycling frequency: {avg_cycling:.3f}")
            print(f"   Efficiency assessment: {insights['pump_performance']['efficiency_assessment']}")
        
        # Control-target relationships
        if 'control_target_relationships' in self.control_features:
            relationships = self.control_features['control_target_relationships']
            
            strong_relationships = [(k, v['direct_correlation']) for k, v in relationships.items() 
                                  if abs(v['direct_correlation']) > 0.3]
            
            print(f"\n🎯 CONTROL-TARGET RELATIONSHIPS:")
            print(f"   Strong correlations found: {len(strong_relationships)}")
            
            if strong_relationships:
                strongest = max(strong_relationships, key=lambda x: abs(x[1]))
                print(f"   Strongest relationship: {strongest[0][-10:]} (r={strongest[1]:.3f})")
        
        # System response insights
        if 'response_analysis' in self.control_features:
            response_data = self.control_features['response_analysis']
            
            if 'temperature_dynamics' in response_data:
                temp_dynamics = response_data['temperature_dynamics']
                insights['system_efficiency']['response_characteristics'] = temp_dynamics
                
                print(f"\n⚡ SYSTEM RESPONSE:")
                print(f"   Max heating rate: {temp_dynamics['max_heating_rate']:.3f} °C/min")
                print(f"   Max cooling rate: {temp_dynamics['max_cooling_rate']:.3f} °C/min")
                print(f"   System responsiveness: {'High' if abs(temp_dynamics['max_cooling_rate']) > 0.1 else 'Moderate'}")
        
        # Control recommendations
        recommendations = [
            "Optimize pump speed coordination to reduce energy consumption",
            "Implement predictive control using temperature differential features",
            "Use valve position stability metrics for maintenance scheduling",
            "Leverage pump response lag patterns for proactive cooling control",
            "Engineer pump efficiency ratios as model features",
            "Create control loop performance indicators for system health monitoring",
            "Develop equipment cycling pattern features for demand prediction",
            "Use system response characteristics for thermal mass modeling"
        ]
        
        print(f"\n🚀 CONTROL OPTIMIZATION RECOMMENDATIONS:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
        
        insights['control_recommendations'] = recommendations
        
        return insights
    
    def save_control_analysis(self, insights):
        """Save comprehensive control analysis"""
        print(f"\n💾 9. SAVING CONTROL ANALYSIS")
        print("-" * 35)
        
        # Comprehensive control report
        control_report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'analysis_type': 'advanced_control_system_analysis',
            'scope': 'HVAC control optimization for cooling load prediction',
            'insights': insights,
            'control_features_summary': {
                'pumps_analyzed': len(self.control_features.get('pump_analysis', {})),
                'valves_analyzed': len(self.control_features.get('valve_analysis', {})),
                'coordination_pairs': len(self.control_features.get('pump_coordination', {})),
                'control_target_relationships': len(self.control_features.get('control_target_relationships', {}))
            },
            'methodology': {
                'pump_analysis': 'Speed profiles, operating ratios, cycling behavior',
                'valve_analysis': 'Position control, stability metrics, hunting detection',
                'coordination_analysis': 'Multi-pump load balancing and efficiency',
                'response_analysis': 'System dynamics and thermal response characteristics'
            }
        }
        
        # Save main report
        with open(OUTPUTS_DIR / 'control_system_analysis.json', 'w') as f:
            json.dump(control_report, f, indent=2, default=str)
        
        # Save control features for modeling
        control_features_export = {}
        
        if 'engineered_features' in self.control_features:
            control_features_export = self.control_features['engineered_features']
        
        # Add raw control metrics
        if 'pump_analysis' in self.control_features:
            control_features_export['pump_metrics'] = {
                pump_id: {
                    'operating_ratio': info['operating_ratio'],
                    'cycling_frequency': info['cycling_frequency'],
                    'speed_variability': info['speed_variability']
                }
                for pump_id, info in self.control_features['pump_analysis'].items()
            }
        
        with open(OUTPUTS_DIR / 'control_features_for_modeling.json', 'w') as f:
            json.dump(control_features_export, f, indent=2, default=str)
        
        print(f"✅ Control analysis saved to {OUTPUTS_DIR}")
        print(f"📊 Control visualizations saved to {PLOTS_DIR}")
        
        return control_report

def main():
    """Run comprehensive control system analysis"""
    
    analyzer = ControlSystemAnalysis()
    
    # Load data and identify control sensors
    if not analyzer.load_data_and_sensors():
        return
    
    # Analyze pump controls
    analyzer.analyze_pump_controls()
    
    # Analyze valve controls  
    analyzer.analyze_valve_controls()
    
    # Analyze control-target relationships
    analyzer.analyze_control_target_relationships()
    
    # Analyze system response characteristics
    analyzer.analyze_system_response_characteristics()
    
    # Engineer control-based features
    analyzer.engineer_control_based_features()
    
    # Create visualizations
    analyzer.create_control_visualizations()
    
    # Generate insights
    insights = analyzer.generate_control_insights()
    
    # Save analysis
    report = analyzer.save_control_analysis(insights)
    
    print(f"\n🎉 CONTROL SYSTEM ANALYSIS COMPLETE!")
    print(f"Advanced control features ready for machine learning models!")

if __name__ == "__main__":
    main()