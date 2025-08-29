"""
Data Loader Module
Veri yükleme ve temel preprocessing işlemleri.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Optional

from config import TRAIN_FILE, TEST_FILE, RANDOM_SEED

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Veri yükleme ve temel preprocessing sınıfı."""
    
    def __init__(self, random_seed: int = RANDOM_SEED):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        logger.info(f"DataLoader initialized with random seed: {random_seed}")
    
    def load_train_data(self) -> pd.DataFrame:
        """Train verisini yükle."""
        logger.info("Loading train data...")
        
        try:
            df = pd.read_csv(TRAIN_FILE)
            logger.info(f"Train data loaded successfully. Shape: {df.shape}")
            logger.info(f"Columns: {list(df.columns)}")
            
            # Basic info
            logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            logger.info(f"Data types:\n{df.dtypes.value_counts()}")
            
            return df
            
        except FileNotFoundError:
            logger.error(f"Train file not found: {TRAIN_FILE}")
            raise
        except Exception as e:
            logger.error(f"Error loading train data: {e}")
            raise
    
    def load_test_data(self) -> pd.DataFrame:
        """Test verisini yükle."""
        logger.info("Loading test data...")
        
        try:
            df = pd.read_csv(TEST_FILE)
            logger.info(f"Test data loaded successfully. Shape: {df.shape}")
            logger.info(f"Columns: {list(df.columns)}")
            
            return df
            
        except FileNotFoundError:
            logger.error(f"Test file not found: {TEST_FILE}")
            raise
        except Exception as e:
            logger.error(f"Error loading test data: {e}")
            raise
    
    def load_sample_submission(self) -> pd.DataFrame:
        """Sample submission dosyasını yükle."""
        logger.info("Loading sample submission...")
        
        try:
            df = pd.read_csv(Path(TEST_FILE).parent / "sample_submission.csv")
            logger.info(f"Sample submission loaded. Shape: {df.shape}")
            return df
            
        except FileNotFoundError:
            logger.warning("Sample submission file not found, creating empty one")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error loading sample submission: {e}")
            return pd.DataFrame()
    
    def basic_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Temel preprocessing işlemleri."""
        logger.info("Starting basic preprocessing...")
        
        # Copy dataframe
        df_processed = df.copy()
        
        # Convert event_time to datetime
        if 'event_time' in df_processed.columns:
            logger.info("Converting event_time to datetime...")
            df_processed['event_time'] = pd.to_datetime(df_processed['event_time'])
            
            # Extract time features
            df_processed['hour'] = df_processed['event_time'].dt.hour
            df_processed['day_of_week'] = df_processed['event_time'].dt.day_name()
            df_processed['is_weekend'] = df_processed['event_time'].dt.dayofweek.isin([5, 6]).astype(int)
        
        # Check for missing values
        missing_values = df_processed.isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found:\n{missing_values[missing_values > 0]}")
        else:
            logger.info("No missing values found")
        
        # Check for duplicates
        if df_processed.duplicated().sum() > 0:
            logger.warning(f"Duplicates found: {df_processed.duplicated().sum()}")
        else:
            logger.info("No duplicates found")
        
        logger.info("Basic preprocessing completed")
        return df_processed
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """Veri seti hakkında detaylı bilgi döndür."""
        info = {
            'shape': df.shape,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'dtypes': df.dtypes.value_counts().to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
            'unique_counts': {
                'user_id': df['user_id'].nunique() if 'user_id' in df.columns else 0,
                'user_session': df['user_session'].nunique() if 'user_session' in df.columns else 0,
                'product_id': df['product_id'].nunique() if 'product_id' in df.columns else 0,
                'category_id': df['category_id'].nunique() if 'category_id' in df.columns else 0
            }
        }
        
        if 'session_value' in df.columns:
            info['session_value_stats'] = {
                'mean': df['session_value'].mean(),
                'median': df['session_value'].median(),
                'std': df['session_value'].std(),
                'min': df['session_value'].min(),
                'max': df['session_value'].max(),
                'skewness': df['session_value'].skew()
            }
        
        return info
    
    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Tüm veri setlerini yükle ve temel preprocessing uygula."""
        logger.info("Loading all data...")
        
        # Load data
        train_df = self.load_train_data()
        test_df = self.load_test_data()
        sample_submission = self.load_sample_submission()
        
        # Basic preprocessing
        train_df = self.basic_preprocessing(train_df)
        test_df = self.basic_preprocessing(test_df)
        
        # Log data info
        logger.info("Train data info:")
        train_info = self.get_data_info(train_df)
        logger.info(f"Shape: {train_info['shape']}")
        logger.info(f"Unique sessions: {train_info['unique_counts']['user_session']}")
        
        logger.info("Test data info:")
        test_info = self.get_data_info(test_df)
        logger.info(f"Shape: {test_info['shape']}")
        logger.info(f"Unique sessions: {test_info['unique_counts']['user_session']}")
        
        return train_df, test_df, sample_submission

if __name__ == "__main__":
    # Test data loading
    loader = DataLoader()
    train_df, test_df, sample_submission = loader.load_all_data()
    
    print("Data loading test completed successfully!")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Sample submission shape: {sample_submission.shape}")
