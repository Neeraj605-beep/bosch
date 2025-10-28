#!/usr/bin/env python3
"""
EDA Gap Analysis - Metadata Relationship Assessment
==================================================

Analyzing what we missed in our EDA compared to the data description requirements.
Focus on metadata-driven sensor analysis and building system relationships.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

def load_and_analyze_metadata():
    """Load and analyze the metadata file we didn't use in our EDA"""
    print("📋 METADATA ANALYSIS - What We Missed!")
    print("=" * 60)
    
    # Load metadata
    metadata_path = Path("data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings/metadata.parquet")
    
    try:
        metadata = pd.read_parquet(metadata_path)
        print(f"✅ Loaded metadata: {len(metadata)} sensors")
        
        print(f"\n📊 Metadata Columns Available:")
        for col in metadata.columns:
            print(f"   - {col}")
        
        print(f"\n📊 Metadata Overview:")
        print(f"   Total sensors: {len(metadata)}")
        print(f"   Unique descriptions: {metadata['description'].nunique()}")
        print(f"   Channel types: {metadata['bde_channel_typ'].nunique()}")
        print(f"   Device classes: {metadata['device_class'].nunique()}")
        
        return metadata
    except Exception as e:
        print(f"❌ Error loading metadata: {e}")
        return None

def analyze_sensor_types(metadata):
    """Analyze sensor types we should have categorized"""
    print(f"\n🔧 SENSOR TYPE ANALYSIS")
    print("-" * 40)
    
    if metadata is None:
        print("❌ No metadata available")
        return
    
    # Channel type analysis
    print("📡 Channel Types Distribution:")
    channel_counts = metadata['bde_channel_typ'].value_counts()
    for channel, count in channel_counts.items():
        print(f"   {channel}: {count} sensors")
    
    # Data type analysis
    print(f"\n💾 Data Types Distribution:")
    data_counts = metadata['pcl_type'].value_counts()
    for dtype, count in data_counts.items():
        print(f"   {dtype}: {count} sensors")
    
    # Device class analysis
    print(f"\n🏗️ Device Classes:")
    device_counts = metadata['device_class'].value_counts().head(10)
    for device, count in device_counts.items():
        print(f"   {device}: {count} sensors")
    
    return {
        'channel_types': channel_counts,
        'data_types': data_counts,
        'device_classes': device_counts
    }

def check_target_sensor_metadata(metadata):
    """Check if our target sensor exists in metadata"""
    print(f"\n🎯 TARGET SENSOR METADATA CHECK")
    print("-" * 40)
    
    target = "B205WC000.AM02"
    
    if metadata is None:
        print("❌ No metadata available")
        return
    
    # Check if target exists in metadata
    target_matches = metadata[metadata['object_id'].str.contains(target, na=False)]
    
    if len(target_matches) > 0:
        print(f"✅ Found target sensor in metadata!")
        target_info = target_matches.iloc[0]
        print(f"   Description: {target_info['description']}")
        print(f"   Channel type: {target_info['bde_channel_typ']}")
        print(f"   Data type: {target_info['pcl_type']}")
        print(f"   Device class: {target_info['device_class']}")
        print(f"   Dimension: {target_info['dimension_text']}")
        return target_info
    else:
        print(f"⚠️  Target sensor not found in metadata")
        # Check for similar sensors
        similar = metadata[metadata['object_id'].str.contains('B205WC000', na=False)]
        if len(similar) > 0:
            print(f"🔍 Found {len(similar)} similar B205WC000 sensors:")
            for idx, row in similar.iterrows():
                print(f"   - {row['object_id']}: {row['description']}")
        return None

def identify_building_systems(metadata):
    """Identify building systems we should have analyzed"""
    print(f"\n🏢 BUILDING SYSTEMS IDENTIFICATION")
    print("-" * 40)
    
    if metadata is None:
        print("❌ No metadata available")
        return
    
    # System categorization based on descriptions
    system_keywords = {
        'HVAC_Air': ['air', 'ventilation', 'fan', 'damper', 'supply', 'return'],
        'HVAC_Water': ['water', 'chilled', 'hot water', 'pump', 'flow', 'valve'],
        'Temperature': ['temperature', 'temp', 'thermal'],
        'Pressure': ['pressure', 'press'],
        'Energy': ['energy', 'power', 'consumption', 'electric'],
        'Control': ['setpoint', 'control', 'output', 'command'],
        'Status': ['status', 'alarm', 'fault', 'switch', 'relay'],
        'Weather': ['outdoor', 'outside', 'weather', 'humidity']
    }
    
    system_sensors = {}
    
    for system, keywords in system_keywords.items():
        matches = metadata[
            metadata['description'].str.lower().str.contains('|'.join(keywords), na=False)
        ]
        system_sensors[system] = len(matches)
        print(f"🔧 {system}: {len(matches)} sensors")
    
    return system_sensors

def check_what_we_missed():
    """Check what critical analysis we missed"""
    print(f"\n❌ WHAT WE MISSED IN OUR EDA")
    print("=" * 50)
    
    missed_analyses = [
        "✗ Metadata-driven sensor categorization",
        "✗ Channel type analysis (AI, AO, DI, DO, PA, XX)",
        "✗ Data type analysis (REAL vs INTEGER vs Boolean)",
        "✗ Device class grouping for building systems",
        "✗ Interpolation mode analysis (continuous vs discrete)",
        "✗ Dimension and unit analysis from metadata",
        "✗ Building system hierarchy understanding",
        "✗ Control system vs measurement sensor distinction",
        "✗ Alarm and fault indicator analysis",
        "✗ Proper sensor description interpretation"
    ]
    
    print("❌ Critical Missing Analyses:")
    for item in missed_analyses:
        print(f"   {item}")
    
    return missed_analyses

def what_we_did_analyze():
    """What we successfully analyzed"""
    print(f"\n✅ WHAT WE SUCCESSFULLY ANALYZED")
    print("=" * 50)
    
    completed_analyses = [
        "✓ Target variable statistical analysis",
        "✓ Time series integrity and quality checks", 
        "✓ Data leakage detection and compliance",
        "✓ Missing data patterns assessment",
        "✓ Temporal consistency validation",
        "✓ 3-hour constraint feasibility",
        "✓ Basic correlation analysis with target",
        "✓ Outlier detection and drift analysis",
        "✓ Historical data comparison (2024 vs 2025)",
        "✓ Data quality scoring and readiness assessment"
    ]
    
    print("✅ Successfully Completed:")
    for item in completed_analyses:
        print(f"   {item}")
    
    return completed_analyses

def recommend_enhanced_eda():
    """Recommend what we need to add to our EDA"""
    print(f"\n🚀 ENHANCED EDA RECOMMENDATIONS")
    print("=" * 50)
    
    recommendations = [
        "1. METADATA-DRIVEN ANALYSIS:",
        "   - Load metadata.parquet and categorize all sensors",
        "   - Group sensors by device_class and bde_channel_typ", 
        "   - Analyze sensor descriptions for building system identification",
        "   - Map sensors to physical building systems (HVAC, controls, etc.)",
        "",
        "2. BUILDING PHYSICS UNDERSTANDING:",
        "   - Separate control outputs (AO) vs measurements (AI)",
        "   - Identify sensor hierarchies (primary vs secondary systems)",
        "   - Map temperature, pressure, flow sensor relationships",
        "   - Understand setpoint vs actual value relationships",
        "",
        "3. CONTROL SYSTEM ANALYSIS:",
        "   - Analyze valve positions vs flow relationships",
        "   - Understand pump operations vs pressure/flow",
        "   - Map control loops (setpoint → controller → actuator → sensor)",
        "   - Identify alarm and fault patterns",
        "",
        "4. ENHANCED FEATURE ENGINEERING:",
        "   - Create features based on building physics",
        "   - Engineer control system efficiency metrics",
        "   - Build system interaction features",
        "   - Add engineering domain knowledge features"
    ]
    
    for rec in recommendations:
        print(f"   {rec}")
    
    return recommendations

def immediate_action_plan():
    """What to do immediately"""
    print(f"\n⚡ IMMEDIATE ACTION PLAN")
    print("-" * 30)
    
    actions = [
        "1. Create enhanced_metadata_eda.py - Deep metadata analysis",
        "2. Categorize ALL sensors using metadata descriptions", 
        "3. Map building systems and control loops",
        "4. Identify measurement vs control sensor relationships",
        "5. Re-run correlation analysis with proper sensor grouping",
        "6. Create building-physics based features",
        "7. Enhance our model with domain knowledge"
    ]
    
    print("🎯 Priority Actions:")
    for action in actions:
        print(f"   {action}")
    
    return actions

def main():
    """Main analysis"""
    
    # Load and analyze metadata
    metadata = load_and_analyze_metadata()
    
    # Analyze sensor types
    sensor_analysis = analyze_sensor_types(metadata)
    
    # Check target sensor
    target_info = check_target_sensor_metadata(metadata)
    
    # Identify building systems
    systems = identify_building_systems(metadata)
    
    # Assessment
    missed = check_what_we_missed()
    completed = what_we_did_analyze()
    recommendations = recommend_enhanced_eda()
    actions = immediate_action_plan()
    
    print(f"\n🎯 CONCLUSION:")
    print(f"Our EDA was good for basic data quality but MISSED critical")
    print(f"building system relationships that are key for this competition!")

if __name__ == "__main__":
    main()