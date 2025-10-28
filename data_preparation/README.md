# Data Preparation Pipeline with Physics Features

This directory contains a systematic data preparation pipeline for creating physics-based datasets for the ELIAS AI FBO cooling load prediction competition. The pipeline prepares data ready for training with any ML framework (XGBoost, Random Forest, Neural Networks, etc.).

## Pipeline Overview

The pipeline creates a comprehensive dataset for predicting chilled water return temperature (`B205WC000.AM02`) with a 3-hour lead time using building physics principles and HVAC system dynamics.

## Directory Structure

```
data_preparation/
├── config.py              # Configuration and parameters
├── data_loader.py          # Data loading and cleaning
├── feature_engineering.py  # Physics-based feature creation
├── dataset_creator.py      # Dataset creation with time-based splits
├── run_pipeline.py         # Master pipeline runner
├── processed/              # Processed datasets
├── features/               # Feature datasets
└── README.md               # This file
```

## Key Components

### 1. Configuration (`config.py`)
- Competition parameters (3-hour prediction horizon, 10-minute intervals)
- Physics-based sensor groupings
- Feature engineering parameters
- XGBoost hyperparameters

### 2. Data Loading (`data_loader.py`)
- Loads training data from parquet files
- Filters to physics-relevant sensors
- Handles missing values and outliers
- Validates data quality

### 3. Feature Engineering (`feature_engineering.py`)
- **Temperature Differentials**: Return-supply temperature differences (strongest signal: r=-0.781)
- **System Efficiency**: Cooling capacity proxies and efficiency metrics
- **Thermal Dynamics**: Temperature rates, momentum, and volatility
- **Control Features**: Pump/valve control signals and coordination
- **Weather Interactions**: Outdoor temperature loads and solar effects
- **Time Features**: Cyclical encoding and operational periods
- **Lag Features**: Historical values up to 3 hours back

### 4. Dataset Creation (`dataset_creator.py`)
- Creates 3-hour ahead prediction targets
- Time-based train/validation splits (80/20)
- Comprehensive data validation
- Handles missing values and feature selection

### 5. Master Pipeline (`run_pipeline.py`)
- Executes complete pipeline end-to-end
- Comprehensive logging and error handling
- Results summary and file organization

## Usage

### Quick Start
```bash
cd /home/inamdar/kaggle/elias_aifbo/data_preparation
python run_pipeline.py
```

### Step-by-Step Execution
```bash
# 1. Load and clean data
python data_loader.py

# 2. Create physics features
python feature_engineering.py

# 3. Create training datasets (ready for any ML framework)
python dataset_creator.py
```

## Physics-Based Features

### Core Temperature Features
- `temp_diff_B205WC000_AM02_minus_B205WC000_AM01`: Chilled water temperature rise (strongest predictor)
- `temp_diff_B205RC001_AM22_minus_B205RC001_AM21`: Air temperature rise
- `temp_diff_B205RC001_AM22_minus_B106WS001_AM01`: Indoor-outdoor temperature gradient

### System Efficiency Features
- `chiller_temp_rise`: Temperature rise across chiller
- `cooling_capacity_proxy`: Temperature rise × flow rate
- `system_efficiency`: Cooling per unit flow
- `air_system_efficiency`: Air system efficiency metric

### Dynamic Features
- `B205WC000_AM02_rate`: Target temperature rate of change
- `target_momentum`: Temperature trend strength
- `target_volatility`: Temperature variability

### Control System Features
- `B205WC000_AO01_activity`: Pump control activity
- `pump_valve_coordination`: Coordinated control signals

### Weather Features
- `outdoor_temp_load`: Cooling load from outdoor temperature
- `indoor_outdoor_gradient`: Temperature gradient driving cooling
- `total_weather_load`: Combined temperature and solar load

## Model Performance Expectations

Based on analysis results:
- **Strong Physics Signal**: Temperature differentials show r=-0.781 correlation
- **System Response**: -5.676°C/min capability enables 3-hour predictions
- **Data Quality**: 90/100 score with 99.3% data retention after cleaning

Expected performance:
- **Target Metric**: MSE (competition evaluation)
- **Validation R²**: >0.6 (based on physics signal strength)
- **Feature Count**: ~100-150 engineered features

## Output Files

### Processed Data
- `processed/train_cleaned.parquet`: Cleaned training data
- `processed/train_features.parquet`: Training features
- `processed/val_features.parquet`: Validation features
- `processed/train_target.parquet`: Training targets
- `processed/val_target.parquet`: Validation targets

### Ready-to-Train Files
- `processed/train_features.parquet`: Training feature matrix
- `processed/train_target.parquet`: Training targets
- `processed/val_features.parquet`: Validation feature matrix  
- `processed/val_target.parquet`: Validation targets

### Metadata
- `processed/feature_metadata.csv`: Feature descriptions and statistics
- `processed/dataset_validation.csv`: Data quality metrics
- `pipeline_results.csv`: Complete pipeline results summary

## Key Parameters

- **Prediction Horizon**: 180 minutes (3 hours)
- **Time Resolution**: 10-minute intervals
- **Validation Split**: 80% train / 20% validation (time-based)
- **Max Missing Values**: 10% threshold
- **Outlier Threshold**: 3 standard deviations
- **Early Stopping**: 50 rounds

## Competition Constraints

- **Target Variable**: B205WC000.AM02 (chilled water return temperature)
- **Lead Time**: 3 hours minimum
- **Evaluation Metric**: Mean Squared Error (MSE)
- **Training Period**: January-May 2025
- **Test Period**: June-July 2025

## Troubleshooting

### Common Issues
1. **Data Not Found**: Ensure training data exists at `/home/inamdar/kaggle/elias_aifbo/data/train.parquet`
2. **Memory Issues**: Reduce feature count or use chunked processing
3. **Time Alignment**: Verify 10-minute timestamp intervals
4. **Missing Target**: Check B205WC000.AM02 availability in data

### Performance Tuning
- Adjust `XGBOOST_PARAMS` in config.py
- Modify `LAG_FEATURES` and `ROLLING_WINDOWS` for different time horizons
- Update `PHYSICS_SENSORS` groups based on available sensors

## Next Steps

After successful dataset preparation:
1. **Model Training**: Use the prepared datasets with your preferred ML framework:
   - XGBoost: `xgb.train()` with the feature matrices
   - Random Forest: `sklearn.ensemble.RandomForestRegressor`
   - Neural Networks: TensorFlow/PyTorch with the structured data
   - LightGBM: `lgb.train()` for fast gradient boosting
2. **Hyperparameter Tuning**: Use cross-validation for optimal parameters
3. **Feature Selection**: Analyze feature importance and remove redundant features
4. **Ensemble Methods**: Combine multiple models for better performance
5. **Test Set Prediction**: Apply trained model to competition test data