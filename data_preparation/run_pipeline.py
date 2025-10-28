"""
Master Pipeline Runner
Executes the complete data preparation and training pipeline
"""

import os
import sys
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from data_loader import DataLoader, DataCleaner
from feature_engineering import PhysicsFeatureEngineer
from dataset_creator import DatasetCreator, DatasetValidator

class MasterPipeline:
    """Master pipeline for Dataset Preparation with Physics Features"""
    
    def __init__(self):
        self.pipeline_start = datetime.now()
        self.results = {}
        
    def run_complete_pipeline(self):
        """Run the complete data preparation and training pipeline"""
        
        print("="*60)
        print("ELIAS AI FBO - Dataset Preparation Pipeline")
        print("="*60)
        print(f"Pipeline started: {self.pipeline_start}")
        print()
        
        try:
            # Step 1: Data Loading and Cleaning
            self._step_1_data_loading()
            
            # Step 2: Physics Feature Engineering
            self._step_2_feature_engineering()
            
            # Step 3: Dataset Creation
            self._step_3_dataset_creation()
            
            # Step 4: Pipeline Summary
            self._step_4_summary()
            
        except Exception as e:
            print(f"Pipeline failed at step: {e}")
            raise e
    
    def _step_1_data_loading(self):
        """Step 1: Load and clean data"""
        
        print("STEP 1: Data Loading and Cleaning")
        print("-" * 40)
        
        # Initialize components
        loader = DataLoader()
        cleaner = DataCleaner()
        
        # Load training data
        train_df = loader.load_train_data()
        
        # Filter to physics-relevant sensors
        train_df = loader.filter_physics_sensors(train_df)
        
        # Clean data
        train_df = cleaner.clean_data(train_df)
        
        # Validate target variable
        cleaner.validate_target_variable(train_df)
        
        # Save cleaned data
        output_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed/train_cleaned.parquet"
        train_df.to_parquet(output_path, index=False)
        
        # Store results
        self.results['step_1'] = {
            'cleaned_data_path': output_path,
            'n_samples': len(train_df),
            'n_sensors': len([col for col in train_df.columns if col != 'timestamp']),
            'time_range': (train_df['timestamp'].min(), train_df['timestamp'].max()) if 'timestamp' in train_df.columns else None
        }
        
        print(f"✓ Data cleaned and saved: {len(train_df):,} samples, {len(train_df.columns):,} sensors")
        print()
    
    def _step_2_feature_engineering(self):
        """Step 2: Create physics-based features"""
        
        print("STEP 2: Physics-Based Feature Engineering")
        print("-" * 40)
        
        # Load cleaned data
        cleaned_path = self.results['step_1']['cleaned_data_path']
        df = pd.read_parquet(cleaned_path)
        
        # Initialize feature engineer
        engineer = PhysicsFeatureEngineer()
        
        # Create all physics features
        df_features = engineer.create_all_features(df)
        
        # Create lag features
        df_features = engineer.create_lag_features(df_features)
        
        # Save features
        output_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/features/train_physics_features.parquet"
        df_features.to_parquet(output_path, index=False)
        
        # Store results
        self.results['step_2'] = {
            'features_path': output_path,
            'n_samples': len(df_features),
            'n_features': len(df_features.columns),
            'physics_features_created': len(df_features.columns) - len(df.columns)
        }
        
        print(f"✓ Physics features created: {len(df.columns):,} → {len(df_features.columns):,} columns")
        print()
    
    def _step_3_dataset_creation(self):
        """Step 3: Create training datasets"""
        
        print("STEP 3: Dataset Creation with 3-Hour Prediction Horizon")
        print("-" * 40)
        
        # Load features
        features_path = self.results['step_2']['features_path']
        df = pd.read_parquet(features_path)
        
        # Initialize dataset creator and validator
        creator = DatasetCreator()
        validator = DatasetValidator()
        
        # Create training dataset with 3-hour prediction horizon
        df_dataset = creator.create_training_dataset(df)
        
        # Prepare features and target
        features, target, timestamps = creator.prepare_features_and_target(df_dataset)
        
        # Validate dataset
        validation_results = validator.validate_dataset(features, target, timestamps)
        
        # Save dataset splits
        output_dir = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed"
        dataset_info = creator.save_dataset_splits(features, target, timestamps, output_dir)
        
        # Save validation results
        validation_df = pd.DataFrame([validation_results])
        validation_df.to_csv(f"{output_dir}/dataset_validation.csv", index=False)
        
        # Store results
        self.results['step_3'] = {
            'dataset_dir': output_dir,
            'train_samples': dataset_info['train_size'],
            'val_samples': dataset_info['val_size'],
            'n_features': dataset_info['n_features'],
            'validation_results': validation_results
        }
        
        print(f"✓ Dataset created: {dataset_info['train_size']:,} train, {dataset_info['val_size']:,} val")
        print(f"✓ Features: {dataset_info['n_features']:,}")
        print()
    
    def _step_4_summary(self):
        """Step 4: Pipeline summary"""
        
        pipeline_end = datetime.now()
        duration = pipeline_end - self.pipeline_start
        
        print("STEP 4: Pipeline Summary")
        print("-" * 40)
        print(f"Pipeline completed: {pipeline_end}")
        print(f"Total duration: {duration}")
        print()
        
        print("=== RESULTS SUMMARY ===")
        
        # Data summary
        print(f"Data processed: {self.results['step_1']['n_samples']:,} samples")
        print(f"Sensors used: {self.results['step_1']['n_sensors']:,}")
        print(f"Features created: {self.results['step_2']['n_features']:,}")
        
        # Dataset summary
        print(f"Training samples: {self.results['step_3']['train_samples']:,}")
        print(f"Validation samples: {self.results['step_3']['val_samples']:,}")
        print(f"Ready for model training!")
        
        print("\n=== FILES CREATED ===")
        print(f"Cleaned data: {self.results['step_1']['cleaned_data_path']}")
        print(f"Physics features: {self.results['step_2']['features_path']}")
        print(f"Dataset directory: {self.results['step_3']['dataset_dir']}")
        print("\n=== DATASET FILES ===")
        print(f"Training features: {self.results['step_3']['dataset_dir']}/train_features.parquet")
        print(f"Training targets: {self.results['step_3']['dataset_dir']}/train_target.parquet")
        print(f"Validation features: {self.results['step_3']['dataset_dir']}/val_features.parquet")
        print(f"Validation targets: {self.results['step_3']['dataset_dir']}/val_target.parquet")
        
        # Save pipeline results
        results_summary = {
            'pipeline_start': self.pipeline_start.isoformat(),
            'pipeline_end': pipeline_end.isoformat(),
            'duration_seconds': duration.total_seconds(),
            'data_samples': self.results['step_1']['n_samples'],
            'features_created': self.results['step_2']['n_features'],
            'train_samples': self.results['step_3']['train_samples'],
            'val_samples': self.results['step_3']['val_samples'],
            'n_features': self.results['step_3']['n_features']
        }
        
        results_df = pd.DataFrame([results_summary])
        results_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/pipeline_results.csv"
        results_df.to_csv(results_path, index=False)
        
        print(f"\nPipeline results saved to: {results_path}")
        print("\n" + "="*60)
        print("DATASET PREPARATION COMPLETED SUCCESSFULLY!")
        print("Ready for model training with your preferred ML framework!")
        print("="*60)


def main():
    """Run the master pipeline"""
    
    # Create pipeline and run
    pipeline = MasterPipeline()
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()