"""
Main Pipeline
Tüm workflow'u yöneten ana pipeline.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

from data.data_loader import DataLoader
from features.session_aggregator import SessionAggregator
from models.model_trainer import ModelTrainer
from config import RESULTS_DIR, RANDOM_SEED

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DatathonPipeline:
    """Datathon 2025 ana pipeline sınıfı."""
    
    def __init__(self, random_seed: int = RANDOM_SEED):
        self.random_seed = random_seed
        self.data_loader = DataLoader(random_seed=random_seed)
        self.feature_engineer = SessionAggregator()
        self.model_trainer = ModelTrainer(random_seed=random_seed)
        
        # Results storage
        self.train_features = None
        self.test_features = None
        self.models = None
        self.results = None
        
        logger.info(f"DatathonPipeline initialized with random seed: {random_seed}")
    
    def run_data_loading(self) -> Dict[str, pd.DataFrame]:
        """Veri yükleme aşamasını çalıştır."""
        logger.info("=" * 50)
        logger.info("STEP 1: DATA LOADING")
        logger.info("=" * 50)
        
        try:
            train_df, test_df, sample_submission = self.data_loader.load_all_data()
            
            # Log data info
            train_info = self.data_loader.get_data_info(train_df)
            test_info = self.data_loader.get_data_info(test_df)
            
            logger.info(f"Train data loaded: {train_info['shape']}")
            logger.info(f"Test data loaded: {test_info['shape']}")
            logger.info(f"Sample submission loaded: {sample_submission.shape}")
            
            return {
                'train': train_df,
                'test': test_df,
                'sample_submission': sample_submission
            }
            
        except Exception as e:
            logger.error(f"Error in data loading: {e}")
            raise
    
    def run_feature_engineering(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Feature engineering aşamasını çalıştır."""
        logger.info("=" * 50)
        logger.info("STEP 2: FEATURE ENGINEERING")
        logger.info("=" * 50)
        
        try:
            # Create features for train data
            logger.info("Creating features for train data...")
            self.train_features = self.feature_engineer.create_all_features(train_df)
            
            # Create features for test data
            logger.info("Creating features for test data...")
            self.test_features = self.feature_engineer.create_all_features(test_df)
            
            # Log feature info
            logger.info(f"Train features created: {self.train_features.shape}")
            logger.info(f"Test features created: {self.test_features.shape}")
            logger.info(f"Number of features: {len(self.train_features.columns)}")
            
            # Save features
            self._save_features()
            
            return {
                'train_features': self.train_features,
                'test_features': self.test_features
            }
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {e}")
            raise
    
    def run_model_training(self) -> Dict[str, Any]:
        """Model eğitimi aşamasını çalıştır."""
        logger.info("=" * 50)
        logger.info("STEP 3: MODEL TRAINING")
        logger.info("=" * 50)
        
        try:
            # Prepare features
            X, y = self.model_trainer.prepare_features(self.train_features)
            
            # Train all models
            self.results = self.model_trainer.train_all_models(X, y)
            
            # Save models
            self._save_models()
            
            # Log results
            self._log_training_results()
            
            return self.results
            
        except Exception as e:
            logger.error(f"Error in model training: {e}")
            raise
    
    def run_prediction(self) -> pd.DataFrame:
        """Tahmin aşamasını çalıştır."""
        logger.info("=" * 50)
        logger.info("STEP 4: PREDICTION")
        logger.info("=" * 50)
        
        try:
            # Prepare test features
            X_test, _ = self.model_trainer.prepare_features(
                self.test_features, 
                target_col='session_value' if 'session_value' in self.test_features.columns else None
            )
            
            # Make predictions with all models
            predictions = {}
            for model_name, model in self.model_trainer.models.items():
                pred = model.predict(X_test)
                predictions[model_name] = pred
                logger.info(f"Predictions made with {model_name}")
            
            # Create ensemble prediction
            ensemble_pred = np.zeros(len(X_test))
            weights = {name: 1.0 / len(predictions) for name in predictions.keys()}
            
            for model_name, pred in predictions.items():
                ensemble_pred += weights[model_name] * pred
            
            # Create submission dataframe
            submission_df = pd.DataFrame({
                'user_session': self.test_features['user_session'],
                'session_value': ensemble_pred
            })
            
            # Save submission
            submission_path = RESULTS_DIR / "submission.csv"
            submission_df.to_csv(submission_path, index=False)
            logger.info(f"Submission saved to {submission_path}")
            
            return submission_df
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            raise
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """Tüm pipeline'ı çalıştır."""
        logger.info("=" * 50)
        logger.info("STARTING FULL DATATHON PIPELINE")
        logger.info("=" * 50)
        
        try:
            # Step 1: Data Loading
            data = self.run_data_loading()
            
            # Step 2: Feature Engineering
            features = self.run_feature_engineering(data['train'], data['test'])
            
            # Step 3: Model Training
            training_results = self.run_model_training()
            
            # Step 4: Prediction
            submission = self.run_prediction()
            
            # Final results
            final_results = {
                'data_loading': data,
                'feature_engineering': features,
                'model_training': training_results,
                'prediction': submission,
                'pipeline_completed': True
            }
            
            logger.info("=" * 50)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 50)
            
            return final_results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
    
    def _save_features(self):
        """Feature'ları kaydet."""
        try:
            features_dir = RESULTS_DIR / "features"
            features_dir.mkdir(parents=True, exist_ok=True)
            
            # Save train features
            train_features_path = features_dir / "train_features.csv"
            self.train_features.to_csv(train_features_path, index=False)
            logger.info(f"Train features saved to {train_features_path}")
            
            # Save test features
            test_features_path = features_dir / "test_features.csv"
            self.test_features.to_csv(test_features_path, index=False)
            logger.info(f"Test features saved to {test_features_path}")
            
        except Exception as e:
            logger.warning(f"Could not save features: {e}")
    
    def _save_models(self):
        """Modelleri kaydet."""
        try:
            models_dir = RESULTS_DIR / "models"
            self.model_trainer.save_models(models_dir)
            logger.info("Models saved successfully")
            
        except Exception as e:
            logger.warning(f"Could not save models: {e}")
    
    def _log_training_results(self):
        """Training sonuçlarını logla."""
        if self.results:
            logger.info("=" * 30)
            logger.info("TRAINING RESULTS SUMMARY")
            logger.info("=" * 30)
            
            # Model performance
            for model_name, metrics in self.results['evaluation_results'].items():
                logger.info(f"{model_name}:")
                logger.info(f"  MSE: {metrics['mse_mean']:.4f} ± {metrics['mse_std']:.4f}")
                logger.info(f"  RMSE: {metrics['rmse_mean']:.4f} ± {metrics['rmse_std']:.4f}")
            
            # Ensemble performance
            ensemble_metrics = self.results['ensemble_metrics']
            logger.info(f"Ensemble:")
            logger.info(f"  MSE: {ensemble_metrics['mse']:.4f}")
            logger.info(f"  RMSE: {ensemble_metrics['rmse']:.4f}")
            logger.info(f"  MAE: {ensemble_metrics['mae']:.4f}")
            
            # Best model
            best_model = min(
                self.results['evaluation_results'].items(),
                key=lambda x: x[1]['rmse_mean']
            )
            logger.info(f"Best model: {best_model[0]} (RMSE: {best_model[1]['rmse_mean']:.4f})")

def main():
    """Ana pipeline'ı çalıştır."""
    try:
        # Initialize pipeline
        pipeline = DatathonPipeline()
        
        # Run full pipeline
        results = pipeline.run_full_pipeline()
        
        print("\n" + "="*50)
        print("🎉 DATATHON PIPELINE COMPLETED SUCCESSFULLY! 🎉")
        print("="*50)
        print(f"✅ Data loaded: {results['data_loading']['train'].shape}")
        print(f"✅ Features created: {results['feature_engineering']['train_features'].shape}")
        print(f"✅ Models trained: {len(results['model_training']['evaluation_results'])}")
        print(f"✅ Predictions made: {len(results['prediction'])}")
        print("="*50)
        
        return results
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()
