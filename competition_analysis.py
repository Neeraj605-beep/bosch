#!/usr/bin/env python3
"""
ELIAS AI FBO Competition Analysis & Strategy

This script analyzes the competition requirements and prepares the foundation
for building a predictive model for building cooling load.

Competition Task: Predict B205WC000.AM02 (chilled water return temperature)
using other sensor variables with a 3-hour lead time constraint.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from collections import defaultdict
import re

def analyze_competition_requirements():
    """Analyze competition requirements and constraints"""
    
    print("🏆 ELIAS AI FBO COMPETITION ANALYSIS")
    print("="*80)
    
    requirements = {
        "Target Variable": "B205WC000.AM02 (Chilled water return temperature)",
        "Task Type": "Predictive modeling (not traditional forecasting)", 
        "Time Constraint": "3-hour lead time (causal prediction only)",
        "Evaluation Metric": "Mean Squared Error (MSE)",
        "Training Data": "January-May 2025 (+ optional 2024 data)",
        "Test Data": "June-July 2025 (target removed)",
        "Constraint": "Time-causal: predict t using data from t-3h and earlier"
    }
    
    print("\n📋 COMPETITION REQUIREMENTS:")
    for key, value in requirements.items():
        print(f"✅ {key}: {value}")
    
    return requirements

def analyze_sensor_metadata():
    """Analyze sensor metadata to understand available predictors"""
    
    print("\n\n🔍 SENSOR METADATA ANALYSIS")
    print("="*60)
    
    # Load metadata
    metadata_path = "data/kaggle_dl/14591934/metadata.parquet"
    if not os.path.exists(metadata_path):
        print("❌ Metadata file not found")
        return None
        
    metadata = pd.read_parquet(metadata_path)
    
    # Extract building codes
    def extract_building(file_path):
        if pd.isna(file_path):
            return None
        match = re.search(r'/B(106|201|205)/', str(file_path))
        return f'B{match.group(1)}' if match else None
    
    metadata['building_code'] = metadata['file'].apply(extract_building)
    
    # Analyze target variable
    print("🎯 TARGET VARIABLE:")
    target = metadata[metadata['file'].str.contains('B205WC000.AM02', na=False)]
    if not target.empty:
        t = target.iloc[0]
        print(f"   📄 File: {t['file']}")
        print(f"   📝 Description: {t['description']}")
        print(f"   🌡️ Unit: {t['dimension_text']}")
        print(f"   🔧 Type: {t['bde_channel_typ']} ({t['pcl_type']})")
    
    # Building breakdown
    print(f"\n🏢 AVAILABLE BUILDINGS:")
    building_counts = metadata['building_code'].value_counts()
    for building, count in building_counts.items():
        if building:
            print(f"   {building}: {count:,} sensors")
    
    # Sensor type analysis
    print(f"\n🔧 SENSOR CHANNEL TYPES:")
    channel_counts = metadata['bde_channel_typ'].value_counts()
    for channel, count in channel_counts.head(8).items():
        channel_meaning = {
            'AI': 'Analog Input (sensors)',
            'AO': 'Analog Output (actuators)', 
            'XX': 'Internal/Calculated',
            'DO': 'Digital Output (switches)',
            'DI': 'Digital Input (status)',
            'PA': 'Parameters'
        }
        meaning = channel_meaning.get(channel, 'Unknown')
        print(f"   {channel}: {count:,} ({meaning})")
    
    return metadata

def categorize_predictors(metadata):
    """Categorize potential predictor variables by system type"""
    
    print("\n\n🔍 POTENTIAL PREDICTOR CATEGORIES")
    print("="*60)
    
    # Define predictor categories
    categories = {
        'Weather': ['WS', 'WD', 'OUTDOOR', 'AMBIENT', 'EXTERNAL', 'OUTSIDE'],
        'HVAC_Air': ['AH', 'FC', 'VAV', 'FAN', 'AIR'],
        'HVAC_Water': ['WC', 'HW', 'CW', 'PUMP', 'WATER'],
        'Temperature': ['TEMP', 'TEMPERATURE'],
        'Energy_Power': ['POWER', 'ENERGY', 'CONSUMPTION', 'ELECTRIC'],
        'Pressure': ['PRESS', 'PRESSURE', 'DIFFERENTIAL'],
        'Flow_Volume': ['FLOW', 'VOLUME', 'RATE'],
        'Control': ['SETPOINT', 'VALVE', 'DAMPER', 'CONTROL'],
        'Cooling': ['COOL', 'CHILL', 'REFRIGER', 'AC', 'COOLER'],
        'Heating': ['HEAT', 'WARM', 'BOILER', 'RADIATOR']
    }
    
    predictor_analysis = {}
    
    for category, keywords in categories.items():
        pattern = '|'.join(keywords)
        matching = metadata[
            metadata['description'].str.contains(pattern, case=False, na=False) |
            metadata['file'].str.contains(pattern, case=False, na=False)
        ]
        
        predictor_analysis[category] = matching
        
        if len(matching) > 0:
            print(f"\n🔹 {category}: {len(matching):,} sensors")
            
            # Show building distribution
            building_dist = matching['building_code'].value_counts()
            print(f"   Buildings: {dict(building_dist)}")
            
            # Show sample sensors
            print("   Sample sensors:")
            for i, (idx, row) in enumerate(matching.head(3).iterrows()):
                file_name = row['file'].split('/')[-1] if '/' in str(row['file']) else row['file']
                print(f"      📄 {file_name}: {row['description']}")
    
    return predictor_analysis

def analyze_b205_sensors(metadata):
    """Focus on Building 205 sensors (same building as target)"""
    
    print("\n\n🏢 BUILDING 205 SENSORS (Same as Target)")
    print("="*60)
    
    b205_sensors = metadata[metadata['building_code'] == 'B205']
    
    print(f"📊 Total B205 sensors: {len(b205_sensors):,}")
    
    # Analyze by device class
    print("\n🔧 B205 Device Classes:")
    device_classes = b205_sensors['device_class'].value_counts()
    for device_class, count in device_classes.head(10).items():
        if pd.notna(device_class):
            print(f"   {device_class}: {count} sensors")
    
    # Show sample B205 sensors (excluding target)
    print("\n🔍 Sample B205 Predictors (excluding target):")
    non_target = b205_sensors[~b205_sensors['file'].str.contains('B205WC000.AM02', na=False)]
    
    for i, (idx, row) in enumerate(non_target.head(10).iterrows()):
        file_name = row['file'].split('/')[-1] if '/' in str(row['file']) else row['file']
        print(f"   📄 {file_name}")
        print(f"      📝 {row['description']}")
        print(f"      🔧 {row['bde_channel_typ']} | 📏 {row['dimension_text']}")
    
    return b205_sensors

def create_modeling_strategy():
    """Create strategy for building predictive models"""
    
    print("\n\n🤖 MODELING STRATEGY")
    print("="*60)
    
    strategy = {
        "Data Preparation": [
            "Load 2025 training data (Jan-May)",
            "Identify high-correlation predictors with target",
            "Handle missing values and outliers",
            "Create lagged features (t-3h, t-6h, etc.)",
            "Engineer time-based features (hour, day, season)"
        ],
        
        "Feature Selection": [
            "Weather variables (temperature, humidity, pressure)",
            "B205 HVAC system sensors (same building as target)",
            "Energy consumption patterns from other buildings",
            "Control system outputs (valves, setpoints)",
            "Time-lagged versions of target variable (t-3h+)"
        ],
        
        "Model Approaches": [
            "Linear Regression (baseline)",
            "Random Forest (feature importance)",
            "XGBoost (gradient boosting)",
            "LSTM/GRU (time-series patterns)",
            "Ensemble of multiple models"
        ],
        
        "Validation Strategy": [
            "Time-based cross-validation (respect temporal order)",
            "Ensure 3-hour lead time in all validation splits", 
            "Test on holdout period (April-May 2025)",
            "Validate causal constraint compliance"
        ],
        
        "Evaluation Focus": [
            "Minimize Mean Squared Error (MSE)",
            "Ensure time-causal predictions only",
            "Monitor model interpretability",
            "Check robustness across seasons"
        ]
    }
    
    for phase, tasks in strategy.items():
        print(f"\n🔸 {phase}:")
        for task in tasks:
            print(f"   • {task}")
    
    return strategy

def main():
    """Main analysis function"""
    
    # Step 1: Analyze competition requirements
    requirements = analyze_competition_requirements()
    
    # Step 2: Analyze sensor metadata
    metadata = analyze_sensor_metadata()
    
    if metadata is not None:
        # Step 3: Categorize potential predictors
        predictors = categorize_predictors(metadata)
        
        # Step 4: Focus on B205 sensors
        b205_sensors = analyze_b205_sensors(metadata)
        
        # Step 5: Create modeling strategy
        strategy = create_modeling_strategy()
    
    print("\n\n✅ ANALYSIS COMPLETE")
    print("="*80)
    print("📝 Summary:")
    print("   • Target: B205WC000.AM02 (chilled water return temperature)")
    print("   • Task: Predict cooling load with 3-hour lead time")
    print("   • Data: 5,835+ sensors across 3 buildings")
    print("   • Focus: Time-causal predictive modeling")
    print("   • Next: Get 2025 competition data and build models")

if __name__ == "__main__":
    main()