"""
Exploratory Data Analysis (EDA) Script for ELIAS AI-Based Modeling for Energy-Efficient Buildings Competition

This script performs comprehensive EDA on building sensor data located in data/kaggle_dl/
Run with: uv run python eda_building_data.py
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime, timedelta
import warnings
from collections import Counter
import psutil
import gc

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = "data/kaggle_dl"
OUTPUT_DIR = "outputs/eda"
SAMPLE_SIZE = 5000  # Number of rows to sample per file
CHUNK_SIZE = 10000  # For memory-efficient reading
TARGET_VARIABLE = "B205WC000.AM02"  # From main.py
PREDICTOR_VARIABLES = ["B205WC000.AM01", "B106WS01.AM54"]  # From main.py

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def setup_plotting():
    """Configure matplotlib and seaborn for better plots"""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['figure.dpi'] = 100
    print("📊 Plotting environment configured")

def print_memory_usage():
    """Print current memory usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"💾 Current memory usage: {memory_mb:.1f} MB")

def discover_data_files():
    """Discover all CSV and Parquet files in the data directory"""
    print("🔍 Discovering data files...")
    
    file_patterns = [
        f"{DATA_DIR}/**/*.csv",
        f"{DATA_DIR}/**/*.parquet"
    ]
    
    all_files = []
    for pattern in file_patterns:
        files = glob.glob(pattern, recursive=True)
        all_files.extend(files)
    
    print(f"Found {len(all_files)} data files")
    
    # Group by directory for better organization
    file_groups = {}
    for file_path in all_files:
        dir_name = os.path.dirname(file_path).replace(DATA_DIR + "/", "")
        if dir_name not in file_groups:
            file_groups[dir_name] = []
        file_groups[dir_name].append(file_path)
    
    for group, files in file_groups.items():
        print(f"  📁 {group}: {len(files)} files")
    
    return all_files, file_groups

def load_sample_data(file_path, sample_size=SAMPLE_SIZE):
    """Load a sample of data from a file efficiently"""
    try:
        if file_path.endswith('.parquet'):
            # For parquet, read first N rows
            df = pd.read_parquet(file_path)
            if len(df) > sample_size:
                df = df.head(sample_size)
        else:
            # For CSV, read first N rows
            df = pd.read_csv(file_path, nrows=sample_size)
        
        return df, None
    except Exception as e:
        return None, str(e)

def identify_timestamp_columns(df):
    """Identify potential timestamp columns in a DataFrame"""
    timestamp_cols = []
    
    for col in df.columns:
        col_lower = col.lower()
        # Check column names
        if any(keyword in col_lower for keyword in ['time', 'date', 'timestamp', 'datetime']):
            timestamp_cols.append(col)
            continue
        
        # Check if column contains datetime-like strings
        if df[col].dtype == 'object':
            sample_vals = df[col].dropna().head(10)
            if len(sample_vals) > 0:
                try:
                    pd.to_datetime(sample_vals.iloc[0])
                    timestamp_cols.append(col)
                except:
                    pass
    
    return timestamp_cols

def analyze_file_structure(all_files):
    """Analyze the structure of each data file"""
    print("\n📊 Analyzing file structures...")
    
    file_info = []
    sample_data = {}
    
    for i, file_path in enumerate(all_files):
        print(f"Processing {i+1}/{len(all_files)}: {os.path.basename(file_path)}")
        
        df, error = load_sample_data(file_path)
        
        if df is not None:
            # Get file size
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            # Identify timestamp columns
            timestamp_cols = identify_timestamp_columns(df)
            
            # Analyze structure
            info = {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'directory': os.path.dirname(file_path).replace(DATA_DIR + "/", ""),
                'file_size_mb': round(file_size_mb, 2),
                'sample_rows': len(df),
                'total_columns': len(df.columns),
                'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
                'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
                'object_columns': len(df.select_dtypes(include=['object']).columns),
                'timestamp_columns': timestamp_cols,
                'has_target': TARGET_VARIABLE in df.columns,
                'has_predictors': any(pred in df.columns for pred in PREDICTOR_VARIABLES),
                'error': None
            }
            
            # Store sample for further analysis
            sample_data[file_path] = df
        else:
            info = {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'directory': os.path.dirname(file_path).replace(DATA_DIR + "/", ""),
                'error': error,
                'file_size_mb': 0,
                'sample_rows': 0,
                'total_columns': 0,
                'memory_usage_mb': 0,
                'numeric_columns': 0,
                'object_columns': 0,
                'timestamp_columns': [],
                'has_target': False,
                'has_predictors': False
            }
        
        file_info.append(info)
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(file_info)
    successful_files = summary_df[summary_df['error'].isna()]
    
    print(f"\n📋 File Structure Summary:")
    print(f"Total files processed: {len(file_info)}")
    print(f"Successfully loaded: {len(successful_files)}")
    print(f"Total size: {successful_files['file_size_mb'].sum():.1f} MB")
    print(f"Files with target variable '{TARGET_VARIABLE}': {successful_files['has_target'].sum()}")
    print(f"Files with predictor variables: {successful_files['has_predictors'].sum()}")
    
    return summary_df, sample_data

def analyze_timestamps(sample_data):
    """Analyze timestamp patterns across files"""
    print("\n⏰ Analyzing temporal patterns...")
    
    timestamp_analysis = []
    
    for file_path, df in sample_data.items():
        timestamp_cols = identify_timestamp_columns(df)
        
        for col in timestamp_cols:
            try:
                # Convert to datetime
                dt_series = pd.to_datetime(df[col], errors='coerce')
                valid_timestamps = dt_series.dropna()
                
                if len(valid_timestamps) > 1:
                    # Calculate time deltas
                    time_diffs = valid_timestamps.diff().dropna()
                    
                    analysis = {
                        'file_path': file_path,
                        'file_name': os.path.basename(file_path),
                        'timestamp_column': col,
                        'min_timestamp': valid_timestamps.min(),
                        'max_timestamp': valid_timestamps.max(),
                        'time_span_hours': (valid_timestamps.max() - valid_timestamps.min()).total_seconds() / 3600,
                        'median_interval_minutes': time_diffs.median().total_seconds() / 60,
                        'mean_interval_minutes': time_diffs.mean().total_seconds() / 60,
                        'valid_timestamps': len(valid_timestamps),
                        'total_rows': len(df)
                    }
                    
                    timestamp_analysis.append(analysis)
                    
            except Exception as e:
                print(f"Error processing timestamp column {col} in {os.path.basename(file_path)}: {e}")
    
    if timestamp_analysis:
        timestamp_df = pd.DataFrame(timestamp_analysis)
        
        # Plot time coverage
        fig, ax = plt.subplots(figsize=(15, 8))
        
        for i, row in timestamp_df.iterrows():
            ax.barh(i, row['time_span_hours'], 
                   label=f"{row['file_name']} ({row['timestamp_column']})")
        
        ax.set_xlabel('Time Span (Hours)')
        ax.set_ylabel('Files')
        ax.set_title('Data Time Coverage by File')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/eda_timespan_coverage.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved time coverage plot to {OUTPUT_DIR}/eda_timespan_coverage.png")
        
        return timestamp_df
    else:
        print("No valid timestamp columns found")
        return pd.DataFrame()

def analyze_missing_data(sample_data):
    """Analyze missing data patterns"""
    print("\n🕳️ Analyzing missing data patterns...")
    
    missing_analysis = {}
    
    for file_path, df in sample_data.items():
        file_name = os.path.basename(file_path)
        
        # Calculate missing percentages
        missing_pct = (df.isnull().sum() / len(df)) * 100
        missing_analysis[file_name] = missing_pct
        
        # Create heatmap for this file if it has many columns
        if len(df.columns) > 5:
            plt.figure(figsize=(12, max(6, len(df.columns) * 0.3)))
            
            # Create missing data matrix
            missing_matrix = df.isnull()
            
            if missing_matrix.sum().sum() > 0:  # Only if there's missing data
                sns.heatmap(missing_matrix.T, 
                           cbar=True, 
                           yticklabels=True,
                           xticklabels=False,
                           cmap='viridis')
                plt.title(f'Missing Data Pattern - {file_name}')
                plt.tight_layout()
                
                safe_filename = file_name.replace('.', '_').replace('/', '_')
                plt.savefig(f'{OUTPUT_DIR}/eda_missing_heatmap_{safe_filename}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
    
    # Create overall missing data summary
    if missing_analysis:
        # Find common columns across files
        all_columns = set()
        for df in sample_data.values():
            all_columns.update(df.columns)
        
        # Create summary heatmap for common high-missing columns
        common_missing = {}
        for col in all_columns:
            missing_rates = []
            for df in sample_data.values():
                if col in df.columns:
                    missing_rates.append((df[col].isnull().sum() / len(df)) * 100)
            
            if missing_rates:
                common_missing[col] = np.mean(missing_rates)
        
        # Plot top missing columns
        top_missing = sorted(common_missing.items(), key=lambda x: x[1], reverse=True)[:20]
        
        if top_missing:
            cols, rates = zip(*top_missing)
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(cols)), rates)
            plt.yticks(range(len(cols)), cols)
            plt.xlabel('Average Missing Percentage')
            plt.title('Top 20 Columns by Missing Data Rate')
            plt.tight_layout()
            plt.savefig(f'{OUTPUT_DIR}/eda_missing_summary.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved missing data analysis to {OUTPUT_DIR}/")
    
    return missing_analysis

def compute_basic_statistics(sample_data):
    """Compute basic statistics for all numeric columns"""
    print("\n📈 Computing basic statistics...")
    
    all_stats = []
    
    for file_path, df in sample_data.items():
        file_name = os.path.basename(file_path)
        
        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            try:
                stats = {
                    'file_name': file_name,
                    'column': col,
                    'dtype': str(df[col].dtype),
                    'count': df[col].count(),
                    'missing_pct': (df[col].isnull().sum() / len(df)) * 100,
                    'mean': df[col].mean() if df[col].count() > 0 else np.nan,
                    'std': df[col].std() if df[col].count() > 0 else np.nan,
                    'min': df[col].min() if df[col].count() > 0 else np.nan,
                    'q25': df[col].quantile(0.25) if df[col].count() > 0 else np.nan,
                    'median': df[col].median() if df[col].count() > 0 else np.nan,
                    'q75': df[col].quantile(0.75) if df[col].count() > 0 else np.nan,
                    'max': df[col].max() if df[col].count() > 0 else np.nan,
                    'zeros_pct': (df[col] == 0).sum() / len(df) * 100 if df[col].count() > 0 else 0
                }
                all_stats.append(stats)
            except Exception as e:
                print(f"Error processing column {col} in {file_name}: {e}")
        
        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col not in identify_timestamp_columns(df):  # Skip timestamp columns
                try:
                    value_counts = df[col].value_counts()
                    stats = {
                        'file_name': file_name,
                        'column': col,
                        'dtype': 'categorical',
                        'count': df[col].count(),
                        'missing_pct': (df[col].isnull().sum() / len(df)) * 100,
                        'unique_values': df[col].nunique(),
                        'top_category': value_counts.index[0] if len(value_counts) > 0 else None,
                        'top_category_freq': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                        'top_category_pct': (value_counts.iloc[0] / len(df)) * 100 if len(value_counts) > 0 else 0
                    }
                    all_stats.append(stats)
                except Exception as e:
                    print(f"Error processing categorical column {col} in {file_name}: {e}")
    
    stats_df = pd.DataFrame(all_stats)
    
    # Save to CSV
    stats_df.to_csv(f'{OUTPUT_DIR}/eda_summary.csv', index=False)
    print(f"Saved statistics summary to {OUTPUT_DIR}/eda_summary.csv")
    
    return stats_df

def analyze_correlations(sample_data):
    """Analyze correlations between numeric variables"""
    print("\n🔗 Analyzing sensor correlations...")
    
    # Combine all numeric data
    all_numeric_data = []
    
    for file_path, df in sample_data.items():
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            # Add file identifier
            df_numeric = df[numeric_cols].copy()
            df_numeric['file_source'] = os.path.basename(file_path)
            all_numeric_data.append(df_numeric)
    
    if all_numeric_data:
        # Combine data
        combined_df = pd.concat(all_numeric_data, ignore_index=True)
        numeric_only = combined_df.select_dtypes(include=[np.number])
        
        # Compute correlation matrix
        corr_matrix = numeric_only.corr()
        
        # Find top correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                corr_val = corr_matrix.iloc[i, j]
                if not np.isnan(corr_val):
                    corr_pairs.append((col1, col2, abs(corr_val), corr_val))
        
        # Sort by absolute correlation
        corr_pairs.sort(key=lambda x: x[2], reverse=True)
        
        print("\n🔝 Top 20 Correlations:")
        for i, (col1, col2, abs_corr, corr) in enumerate(corr_pairs[:20]):
            print(f"{i+1:2d}. {col1} ↔ {col2}: {corr:.3f}")
        
        # Plot correlation heatmap (top correlated variables)
        if len(corr_matrix) > 2:
            # Select top correlated variables for visualization
            top_vars = set()
            for col1, col2, _, _ in corr_pairs[:50]:  # Top 50 pairs
                top_vars.add(col1)
                top_vars.add(col2)
            
            top_vars = list(top_vars)[:30]  # Limit to 30 variables for readability
            
            if len(top_vars) > 1:
                subset_corr = corr_matrix.loc[top_vars, top_vars]
                
                plt.figure(figsize=(15, 12))
                sns.heatmap(subset_corr, 
                           annot=False, 
                           cmap='RdBu_r', 
                           center=0,
                           square=True)
                plt.title('Correlation Heatmap - Top Correlated Variables')
                plt.tight_layout()
                plt.savefig(f'{OUTPUT_DIR}/eda_correlations.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"Saved correlation heatmap to {OUTPUT_DIR}/eda_correlations.png")
        
        return corr_pairs[:20]
    else:
        print("No numeric data found for correlation analysis")
        return []

def analyze_temporal_patterns(sample_data, timestamp_df):
    """Analyze temporal patterns in the data"""
    print("\n📅 Analyzing temporal patterns...")
    
    if timestamp_df.empty:
        print("No timestamp data available for temporal analysis")
        return
    
    # Find files with target variable and timestamps
    target_files = []
    for file_path, df in sample_data.items():
        if TARGET_VARIABLE in df.columns:
            timestamp_cols = identify_timestamp_columns(df)
            if timestamp_cols:
                target_files.append((file_path, df, timestamp_cols[0]))
    
    if target_files:
        file_path, df, timestamp_col = target_files[0]  # Use first file with target
        
        try:
            # Convert timestamp and set as index
            df_temp = df.copy()
            df_temp[timestamp_col] = pd.to_datetime(df_temp[timestamp_col])
            df_temp = df_temp.set_index(timestamp_col)
            
            # Plot time series
            plt.figure(figsize=(15, 10))
            
            # Main time series plot
            plt.subplot(3, 1, 1)
            plt.plot(df_temp.index, df_temp[TARGET_VARIABLE], alpha=0.7)
            plt.title(f'Time Series: {TARGET_VARIABLE}')
            plt.ylabel('Value')
            
            # Hourly patterns
            if len(df_temp) > 24:
                plt.subplot(3, 1, 2)
                hourly_mean = df_temp.groupby(df_temp.index.hour)[TARGET_VARIABLE].mean()
                plt.plot(hourly_mean.index, hourly_mean.values, marker='o')
                plt.title('Hourly Average Pattern')
                plt.xlabel('Hour of Day')
                plt.ylabel('Average Value')
                plt.grid(True, alpha=0.3)
            
            # Daily patterns (if enough data)
            if len(df_temp) > 7:
                plt.subplot(3, 1, 3)
                daily_mean = df_temp.groupby(df_temp.index.dayofweek)[TARGET_VARIABLE].mean()
                days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                plt.bar(range(len(daily_mean)), daily_mean.values)
                plt.xticks(range(7), days)
                plt.title('Daily Average Pattern')
                plt.ylabel('Average Value')
            
            plt.tight_layout()
            plt.savefig(f'{OUTPUT_DIR}/eda_temporal_patterns.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved temporal patterns to {OUTPUT_DIR}/eda_temporal_patterns.png")
            
        except Exception as e:
            print(f"Error in temporal analysis: {e}")

def detect_target_candidates(stats_df):
    """Detect potential target variable candidates"""
    print("\n🎯 Detecting target variable candidates...")
    
    # Look for columns with energy-related keywords
    energy_keywords = ['power', 'energy', 'load', 'consumption', 'demand', 'watt', 'kwh', 'mwh']
    
    candidates = []
    
    for _, row in stats_df.iterrows():
        col_name = row['column'].lower()
        
        # Check for energy keywords
        energy_score = sum(keyword in col_name for keyword in energy_keywords)
        
        # Check for reasonable variance (not constant)
        variance_score = 0
        if pd.notna(row.get('std', np.nan)) and row.get('std', 0) > 0:
            cv = row.get('std', 0) / abs(row.get('mean', 1) + 1e-6)  # Coefficient of variation
            if 0.01 < cv < 10:  # Reasonable variability
                variance_score = 1
        
        # Check missing data (prefer less missing)
        missing_score = max(0, 1 - (row.get('missing_pct', 100) / 100))
        
        total_score = energy_score * 3 + variance_score + missing_score
        
        if total_score > 0.5:  # Minimum threshold
            candidates.append({
                'column': row['column'],
                'file': row['file_name'],
                'energy_score': energy_score,
                'variance_score': variance_score,
                'missing_score': missing_score,
                'total_score': total_score,
                'mean': row.get('mean', np.nan),
                'std': row.get('std', np.nan)
            })
    
    candidates.sort(key=lambda x: x['total_score'], reverse=True)
    
    print("🏆 Top target variable candidates:")
    for i, candidate in enumerate(candidates[:10]):
        print(f"{i+1:2d}. {candidate['column']} ({candidate['file']}) - Score: {candidate['total_score']:.2f}")
    
    return candidates

def generate_final_summary(file_summary, timestamp_df, stats_df, correlations, candidates):
    """Generate final summary of EDA findings"""
    print("\n" + "="*60)
    print("🏁 ELIAS AI FBO - EDA SUMMARY")
    print("="*60)
    
    # Data overview
    successful_files = file_summary[file_summary['error'].isna()]
    print(f"\n📊 DATA OVERVIEW:")
    print(f"  • Total files found: {len(file_summary)}")
    print(f"  • Successfully processed: {len(successful_files)}")
    print(f"  • Total data size: {successful_files['file_size_mb'].sum():.1f} MB")
    print(f"  • Total columns across all files: {successful_files['total_columns'].sum()}")
    print(f"  • Files with target variable '{TARGET_VARIABLE}': {successful_files['has_target'].sum()}")
    
    # Time coverage
    if not timestamp_df.empty:
        print(f"\n⏰ TIME COVERAGE:")
        print(f"  • Overall time span: {timestamp_df['min_timestamp'].min()} to {timestamp_df['max_timestamp'].max()}")
        print(f"  • Median sampling interval: {timestamp_df['median_interval_minutes'].median():.1f} minutes")
        print(f"  • Files with timestamps: {len(timestamp_df)}")
    
    # Data quality issues
    print(f"\n⚠️  DATA QUALITY ISSUES:")
    high_missing = stats_df[stats_df['missing_pct'] > 50]
    print(f"  • Columns with >50% missing data: {len(high_missing)}")
    
    zero_variance = stats_df[(stats_df['std'] == 0) | (stats_df['std'].isna())]
    print(f"  • Columns with zero variance: {len(zero_variance)}")
    
    # Target variable candidates
    print(f"\n🎯 TARGET VARIABLE CANDIDATES:")
    for i, candidate in enumerate(candidates[:5]):
        print(f"  {i+1}. {candidate['column']} (score: {candidate['total_score']:.2f})")
    
    # High correlations
    print(f"\n🔗 HIGH CORRELATIONS:")
    for i, (col1, col2, abs_corr, corr) in enumerate(correlations[:5]):
        print(f"  {i+1}. {col1} ↔ {col2}: {corr:.3f}")
    
    print(f"\n💾 Memory usage: {psutil.Process().memory_info().rss / 1024 / 1024:.1f} MB")
    print(f"\n📁 All outputs saved to: {OUTPUT_DIR}/")
    
    # List output files
    output_files = glob.glob(f"{OUTPUT_DIR}/*")
    if output_files:
        print("   Generated files:")
        for file in output_files:
            print(f"   • {os.path.basename(file)}")

def main():
    """Main EDA pipeline"""
    print("🚀 Starting ELIAS AI FBO - Exploratory Data Analysis")
    print("="*60)
    
    # Setup
    setup_plotting()
    print_memory_usage()
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"❌ Data directory not found: {DATA_DIR}")
        print("Please ensure Kaggle competition data is downloaded to data/kaggle_dl/")
        return
    
    # Step 1: Discover files
    all_files, file_groups = discover_data_files()
    
    if not all_files:
        print(f"❌ No data files found in {DATA_DIR}")
        print("Please download and extract the Kaggle competition data")
        return
    
    # Step 2: Analyze file structures
    file_summary, sample_data = analyze_file_structure(all_files)
    print_memory_usage()
    
    # Step 3: Timestamp analysis
    timestamp_df = analyze_timestamps(sample_data)
    
    # Step 4: Missing data analysis
    missing_analysis = analyze_missing_data(sample_data)
    
    # Step 5: Basic statistics
    stats_df = compute_basic_statistics(sample_data)
    print_memory_usage()
    
    # Step 6: Correlation analysis
    correlations = analyze_correlations(sample_data)
    
    # Step 7: Temporal patterns
    analyze_temporal_patterns(sample_data, timestamp_df)
    
    # Step 8: Detect target candidates
    candidates = detect_target_candidates(stats_df)
    
    # Step 9: Final summary
    generate_final_summary(file_summary, timestamp_df, stats_df, correlations, candidates)
    
    print("\n✅ EDA Complete!")

if __name__ == "__main__":
    main()