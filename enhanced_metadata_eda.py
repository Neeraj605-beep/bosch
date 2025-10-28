#!/usr/bin/env python3
"""
ELIAS AI FBO - Enhanced Metadata-Driven EDA
===========================================

Complete building systems analysis using metadata to understand:
- Device classes and building system hierarchies
- Control vs measurement sensor relationships  
- Building physics and engineering domain knowledge
- Proper sensor categorization for competition success

This is the EDA we should have done from the beginning!
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings")
PLOTS_DIR = Path("reports/enhanced_eda")
OUTPUTS_DIR = Path("outputs/enhanced_eda")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

class EnhancedBuildingSystemsEDA:
    """Comprehensive building systems analysis using metadata"""
    
    def __init__(self):
        self.metadata = None
        self.target_data = None
        self.system_sensors = {}
        self.control_loops = {}
        self.building_hierarchy = {}
        
        print("🏢 ENHANCED BUILDING SYSTEMS EDA")
        print("=" * 60)
        print("Using metadata to understand building physics and control systems")
        print("")
    
    def load_comprehensive_metadata(self):
        """Load and analyze comprehensive metadata"""
        print("📋 1. COMPREHENSIVE METADATA LOADING")
        print("-" * 50)
        
        try:
            self.metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
            print(f"✅ Loaded metadata: {len(self.metadata)} sensors")
            
            print(f"\n📊 Metadata Structure:")
            print(f"   Buildings: {self.metadata['building'].nunique()} unique")
            print(f"   Device Classes: {self.metadata['device_class'].unique()}")
            print(f"   Channel Types: {self.metadata['bde_channel_typ'].value_counts().to_dict()}")
            print(f"   Data Types: {self.metadata['pcl_type'].value_counts().to_dict()}")
            
            # Building distribution
            building_counts = self.metadata['building'].value_counts()
            print(f"\n🏢 Sensor Distribution by Building:")
            for building, count in building_counts.items():
                print(f"   {building}: {count:,} sensors")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            return False
    
    def analyze_device_classes(self):
        """Analyze device classes for building system understanding"""
        print(f"\n🔧 2. DEVICE CLASS ANALYSIS")
        print("-" * 50)
        
        device_info = {
            'FC': 'Fan Coil Units - Local HVAC control',
            'RC': 'Room Controllers - Zone control systems', 
            'AH': 'Air Handlers - Central air processing',
            'WC': 'Water Cooling - Chilled water systems',
            'HW': 'Hot Water - Heating water systems',
            'HP': 'Heat Pumps - Heating/cooling equipment',
            'WS': 'Weather Stations - External conditions',
            'WD': 'Weather Data - Processed weather info'
        }
        
        print("🏗️ Building System Hierarchy:")
        for device_class in self.metadata['device_class'].unique():
            if pd.notna(device_class):
                count = len(self.metadata[self.metadata['device_class'] == device_class])
                description = device_info.get(device_class, 'Unknown system')
                print(f"   {device_class}: {count:,} sensors - {description}")
                
                # Store for analysis
                self.system_sensors[device_class] = self.metadata[
                    self.metadata['device_class'] == device_class
                ]
        
        return self.system_sensors
    
    def analyze_channel_types(self):
        """Analyze channel types for control system understanding"""
        print(f"\n📡 3. CHANNEL TYPE ANALYSIS")
        print("-" * 50)
        
        channel_info = {
            'AI': 'Analog Input - Measurements (temperatures, pressures, flows)',
            'AO': 'Analog Output - Control signals (valve positions, setpoints)',
            'DI': 'Digital Input - Status indicators (switches, alarms)',
            'DO': 'Digital Output - Control commands (pump on/off, valve open/close)',
            'PA': 'Parameters - Configuration values',
            'XX': 'Internal Data - Calculated or derived values'
        }
        
        print("⚙️ Control System Components:")
        channel_analysis = {}
        
        for channel_type in self.metadata['bde_channel_typ'].unique():
            if pd.notna(channel_type):
                count = len(self.metadata[self.metadata['bde_channel_typ'] == channel_type])
                description = channel_info.get(channel_type, 'Unknown channel type')
                print(f"   {channel_type}: {count:,} sensors - {description}")
                
                channel_analysis[channel_type] = {
                    'count': count,
                    'sensors': self.metadata[self.metadata['bde_channel_typ'] == channel_type]
                }
        
        # Key insight: Separate measurements from control
        measurements = channel_analysis.get('AI', {}).get('count', 0)
        controls = channel_analysis.get('AO', {}).get('count', 0)
        
        print(f"\n🎯 Key Insight:")
        print(f"   Measurement sensors (AI): {measurements:,}")
        print(f"   Control outputs (AO): {controls:,}")
        print(f"   Measurement/Control ratio: {measurements/controls:.1f}:1")
        
        return channel_analysis
    
    def analyze_target_system(self):
        """Deep analysis of target variable's system context"""
        print(f"\n🎯 4. TARGET SYSTEM ANALYSIS")
        print("-" * 50)
        
        target_sensor = "B205WC000.AM02"
        target_info = self.metadata[self.metadata['object_id'] == target_sensor]
        
        if len(target_info) > 0:
            target_row = target_info.iloc[0]
            
            print(f"📊 Target Sensor Details:")
            print(f"   Sensor ID: {target_row['object_id']}")
            print(f"   Description: {target_row['description']}")
            print(f"   Building: {target_row['building']}")
            print(f"   Device Class: {target_row['device_class']} (Water Cooling)")
            print(f"   Channel Type: {target_row['bde_channel_typ']} (Analog Input)")
            print(f"   Data Type: {target_row['pcl_type']}")
            print(f"   Units: {target_row['dimension_text']}")
            print(f"   Room: {target_row.get('bim_room_description', 'N/A')}")
            
            # Find related sensors in same system
            same_device = self.metadata[
                (self.metadata['device_class'] == target_row['device_class']) &
                (self.metadata['building'] == target_row['building'])
            ]
            
            print(f"\n🔗 Related Water Cooling Sensors in {target_row['building']}:")
            print(f"   Total WC sensors: {len(same_device)}")
            
            # Categorize by channel type
            for channel_type in same_device['bde_channel_typ'].unique():
                if pd.notna(channel_type):
                    count = len(same_device[same_device['bde_channel_typ'] == channel_type])
                    print(f"   - {channel_type}: {count} sensors")
            
            return target_row, same_device
        else:
            print("❌ Target sensor not found in metadata!")
            return None, None
    
    def identify_control_loops(self):
        """Identify potential control loops and system relationships"""
        print(f"\n⚙️ 5. CONTROL LOOP IDENTIFICATION")
        print("-" * 50)
        
        control_loops = {}
        
        # For each building, analyze control relationships
        for building in self.metadata['building'].unique():
            if pd.notna(building):
                building_sensors = self.metadata[self.metadata['building'] == building]
                
                # Find control loops: setpoints → controllers → actuators → sensors
                setpoints = building_sensors[
                    building_sensors['description'].str.contains(
                        'setpoint|set point|target', case=False, na=False
                    )
                ]
                
                controls = building_sensors[building_sensors['bde_channel_typ'] == 'AO']
                measurements = building_sensors[building_sensors['bde_channel_typ'] == 'AI']
                
                control_loops[building] = {
                    'setpoints': len(setpoints),
                    'controls': len(controls), 
                    'measurements': len(measurements),
                    'setpoint_sensors': setpoints['object_id'].tolist()[:5],  # Top 5
                    'control_sensors': controls['object_id'].tolist()[:5],
                    'measurement_sensors': measurements['object_id'].tolist()[:5]
                }
                
                print(f"🏢 {building}:")
                print(f"   Setpoints: {len(setpoints)}")
                print(f"   Control outputs: {len(controls)}")
                print(f"   Measurements: {len(measurements)}")
        
        self.control_loops = control_loops
        return control_loops
    
    def analyze_building_physics(self):
        """Analyze building physics relationships"""
        print(f"\n🏗️ 6. BUILDING PHYSICS ANALYSIS")
        print("-" * 50)
        
        physics_categories = {
            'Temperature Sensors': [
                'temperature', 'temp', 'thermal'
            ],
            'Flow Sensors': [
                'flow', 'flowrate', 'volume flow', 'mass flow'
            ],
            'Pressure Sensors': [
                'pressure', 'press', 'differential pressure'
            ],
            'Valve Controls': [
                'valve', 'damper', 'position', 'opening'
            ],
            'Pump Controls': [
                'pump', 'fan', 'speed', 'frequency'
            ],
            'Energy Meters': [
                'energy', 'power', 'consumption', 'electric'
            ]
        }
        
        physics_analysis = {}
        
        for category, keywords in physics_categories.items():
            matches = self.metadata[
                self.metadata['description'].str.lower().str.contains(
                    '|'.join(keywords), na=False
                )
            ]
            
            physics_analysis[category] = {
                'count': len(matches),
                'ai_count': len(matches[matches['bde_channel_typ'] == 'AI']),
                'ao_count': len(matches[matches['bde_channel_typ'] == 'AO']),
                'examples': matches['object_id'].tolist()[:3]
            }
            
            print(f"🔧 {category}:")
            print(f"   Total: {physics_analysis[category]['count']}")
            print(f"   Measurements (AI): {physics_analysis[category]['ai_count']}")
            print(f"   Controls (AO): {physics_analysis[category]['ao_count']}")
        
        return physics_analysis
    
    def create_system_hierarchy_visualization(self):
        """Create visualizations of building system hierarchy"""
        print(f"\n📊 7. SYSTEM VISUALIZATION CREATION")
        print("-" * 50)
        
        # Device class distribution
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Building Systems Analysis - Metadata Driven', fontsize=16)
        
        # 1. Device class distribution
        device_counts = self.metadata['device_class'].value_counts()
        axes[0, 0].pie(device_counts.values, labels=device_counts.index, autopct='%1.1f%%')
        axes[0, 0].set_title('Device Class Distribution')
        
        # 2. Channel type distribution  
        channel_counts = self.metadata['bde_channel_typ'].value_counts()
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum', 'orange']
        axes[0, 1].bar(channel_counts.index, channel_counts.values, color=colors)
        axes[0, 1].set_title('Channel Type Distribution')
        axes[0, 1].set_xlabel('Channel Type')
        axes[0, 1].set_ylabel('Count')
        
        # 3. Building distribution
        building_counts = self.metadata['building'].value_counts()
        axes[1, 0].bar(building_counts.index, building_counts.values, color='lightsteelblue')
        axes[1, 0].set_title('Sensors by Building')
        axes[1, 0].set_xlabel('Building')
        axes[1, 0].set_ylabel('Sensor Count')
        
        # 4. Control vs Measurement by device class
        device_channel_matrix = pd.crosstab(
            self.metadata['device_class'], 
            self.metadata['bde_channel_typ']
        )
        
        # Focus on AI vs AO
        if 'AI' in device_channel_matrix.columns and 'AO' in device_channel_matrix.columns:
            ai_ao_data = device_channel_matrix[['AI', 'AO']].fillna(0)
            ai_ao_data.plot(kind='bar', ax=axes[1, 1], color=['skyblue', 'lightcoral'])
            axes[1, 1].set_title('Measurements (AI) vs Controls (AO) by System')
            axes[1, 1].set_xlabel('Device Class')
            axes[1, 1].set_ylabel('Sensor Count')
            axes[1, 1].legend(['Measurements (AI)', 'Controls (AO)'])
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'building_systems_hierarchy.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ System hierarchy visualization saved")
    
    def create_target_system_analysis(self, target_row, same_device):
        """Create target system focused analysis"""
        if target_row is None:
            return
            
        print(f"\n🎯 Creating target system analysis...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(f'Target System Analysis: {target_row["object_id"]}', fontsize=16)
        
        # 1. Water cooling system sensors by type
        if len(same_device) > 0:
            wc_channel_counts = same_device['bde_channel_typ'].value_counts()
            axes[0, 0].pie(wc_channel_counts.values, labels=wc_channel_counts.index, autopct='%1.1f%%')
            axes[0, 0].set_title('Water Cooling System Sensor Types')
        
        # 2. B205 building systems
        b205_sensors = self.metadata[self.metadata['building'] == 'B205']
        b205_device_counts = b205_sensors['device_class'].value_counts()
        axes[0, 1].bar(b205_device_counts.index, b205_device_counts.values)
        axes[0, 1].set_title('B205 Building Systems')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Temperature sensors in B205
        b205_temp_sensors = b205_sensors[
            b205_sensors['description'].str.contains('temperature', case=False, na=False)
        ]
        temp_device_counts = b205_temp_sensors['device_class'].value_counts()
        if len(temp_device_counts) > 0:
            axes[1, 0].bar(temp_device_counts.index, temp_device_counts.values, color='orange')
            axes[1, 0].set_title('Temperature Sensors by System (B205)')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Related chilled water sensors
        chilled_water_sensors = self.metadata[
            self.metadata['description'].str.contains('chilled|cooling|water', case=False, na=False)
        ]
        cw_building_counts = chilled_water_sensors['building'].value_counts()
        axes[1, 1].bar(cw_building_counts.index, cw_building_counts.values, color='lightblue')
        axes[1, 1].set_title('Chilled Water Sensors by Building')
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'target_system_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Target system analysis visualization saved")
    
    def generate_enhanced_insights(self):
        """Generate enhanced insights for competition"""
        print(f"\n🧠 8. ENHANCED COMPETITION INSIGHTS")
        print("=" * 60)
        
        insights = {
            'target_system': 'Water Cooling (WC) - Chilled water return temperature',
            'primary_predictors': [],
            'control_relationships': [],
            'building_physics': [],
            'feature_engineering_opportunities': []
        }
        
        # Target system predictors
        target_building = 'B205'
        target_device_class = 'WC'
        
        # Same system sensors
        same_system = self.metadata[
            (self.metadata['building'] == target_building) &
            (self.metadata['device_class'] == target_device_class)
        ]
        
        print(f"🎯 TARGET SYSTEM INSIGHTS:")
        print(f"   Building: {target_building}")
        print(f"   System: Water Cooling (WC)")
        print(f"   Related sensors: {len(same_system)}")
        
        # Control relationships
        wc_controls = same_system[same_system['bde_channel_typ'] == 'AO']
        wc_measurements = same_system[same_system['bde_channel_typ'] == 'AI']
        
        print(f"\n⚙️ CONTROL SYSTEM INSIGHTS:")
        print(f"   WC Control outputs (AO): {len(wc_controls)}")
        print(f"   WC Measurements (AI): {len(wc_measurements)}")
        
        if len(wc_controls) > 0:
            print(f"   Key controls: {wc_controls['object_id'].tolist()[:3]}")
        
        # Weather relationships
        weather_sensors = self.metadata[self.metadata['device_class'].isin(['WS', 'WD'])]
        print(f"\n🌡️ WEATHER PREDICTORS:")
        print(f"   Weather sensors: {len(weather_sensors)}")
        print(f"   Buildings with weather: {weather_sensors['building'].unique()}")
        
        # Building system interactions
        b205_systems = self.metadata[self.metadata['building'] == target_building]
        system_counts = b205_systems['device_class'].value_counts()
        
        print(f"\n🏢 BUILDING SYSTEM INTERACTIONS (B205):")
        for system, count in system_counts.items():
            if pd.notna(system):
                print(f"   {system}: {count} sensors")
        
        # Feature engineering opportunities
        print(f"\n🔬 FEATURE ENGINEERING OPPORTUNITIES:")
        opportunities = [
            "Temperature differentials (supply vs return)",
            "Flow rate vs temperature relationships",
            "Valve position vs flow efficiency",  
            "Weather impact on cooling demand",
            "Building occupancy proxy from CO2/temp",
            "System efficiency ratios",
            "Control loop performance metrics",
            "Cross-building thermal interactions"
        ]
        
        for i, opp in enumerate(opportunities, 1):
            print(f"   {i}. {opp}")
        
        insights['feature_engineering_opportunities'] = opportunities
        
        return insights
    
    def save_enhanced_analysis(self, insights):
        """Save comprehensive enhanced analysis"""
        print(f"\n💾 9. SAVING ENHANCED ANALYSIS")
        print("-" * 40)
        
        # Create comprehensive report
        report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'metadata_summary': {
                'total_sensors': len(self.metadata),
                'buildings': self.metadata['building'].nunique(),
                'device_classes': self.metadata['device_class'].value_counts().to_dict(),
                'channel_types': self.metadata['bde_channel_typ'].value_counts().to_dict()
            },
            'target_analysis': insights,
            'control_loops': self.control_loops,
            'system_sensors': {k: len(v) for k, v in self.system_sensors.items()},
            'recommendations': [
                "Focus on Water Cooling (WC) system sensors for target prediction",
                "Use Weather Station (WS) data for external condition features", 
                "Leverage Room Controller (RC) data for occupancy proxies",
                "Engineer control system efficiency features from AO sensors",
                "Create temperature differential features across systems",
                "Use Fan Coil (FC) data for local HVAC demand patterns"
            ]
        }
        
        # Save report
        import json
        with open(OUTPUTS_DIR / 'enhanced_building_systems_analysis.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Save sensor categorization
        sensor_categories = {}
        for device_class, sensors_df in self.system_sensors.items():
            sensor_categories[device_class] = {
                'sensor_count': len(sensors_df),
                'measurements_AI': len(sensors_df[sensors_df['bde_channel_typ'] == 'AI']),
                'controls_AO': len(sensors_df[sensors_df['bde_channel_typ'] == 'AO']),
                'sensor_list': sensors_df['object_id'].tolist()
            }
        
        with open(OUTPUTS_DIR / 'sensor_categories_by_system.json', 'w') as f:
            json.dump(sensor_categories, f, indent=2)
        
        print(f"✅ Enhanced analysis saved to {OUTPUTS_DIR}")
        print(f"📊 Visualizations saved to {PLOTS_DIR}")
        
        return report

def main():
    """Run enhanced building systems EDA"""
    
    analyzer = EnhancedBuildingSystemsEDA()
    
    # Load comprehensive metadata
    if not analyzer.load_comprehensive_metadata():
        return
    
    # Analyze device classes (building systems)
    analyzer.analyze_device_classes()
    
    # Analyze channel types (control systems)
    analyzer.analyze_channel_types()
    
    # Deep target system analysis
    target_row, same_device = analyzer.analyze_target_system()
    
    # Identify control loops
    analyzer.identify_control_loops()
    
    # Analyze building physics
    analyzer.analyze_building_physics()
    
    # Create visualizations
    analyzer.create_system_hierarchy_visualization()
    analyzer.create_target_system_analysis(target_row, same_device)
    
    # Generate insights
    insights = analyzer.generate_enhanced_insights()
    
    # Save analysis
    report = analyzer.save_enhanced_analysis(insights)
    
    print(f"\n🎉 ENHANCED BUILDING SYSTEMS EDA COMPLETE!")
    print(f"Now we understand the building physics and can engineer proper features!")

if __name__ == "__main__":
    main()