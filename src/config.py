"""
Datathon 2025 - Configuration File
Tüm proje parametreleri ve yolları burada tanımlanır.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Data files
TRAIN_FILE = PROJECT_ROOT / "train_with_flags.csv"
TEST_FILE = PROJECT_ROOT / "test.csv"
SAMPLE_SUBMISSION_FILE = PROJECT_ROOT / "sample_submission.csv"

# Feature engineering parameters
SESSION_AGGREGATION_FEATURES = {
    'event_based': [
        'total_events', 'view_count', 'add_cart_count', 'purchase_count',
        'view_to_cart_ratio', 'cart_to_purchase_ratio', 'is_purchase_session'
    ],
    'duplicate_based': [
        'is_duplicate', 'duplicate_count', 'same_product_duplicate_count',
        'duplicate_product_ratio', 'duplicate_event_type_pattern'
    ],
    'outlier_based': [
        'is_outlier', 'session_value_log'
    ],
    'product_category_based': [
        'unique_product_count', 'unique_category_count', 'top_category',
        'top_product', 'purchase_category_ratio', 'high_value_category_count'
    ],
    'time_based': [
        'session_duration', 'hour_of_day', 'day_of_week', 'is_weekend',
        'time_between_events'
    ],
    'user_based': [
        'user_total_sessions', 'user_avg_session_value', 'user_purchase_ratio',
        'user_session_frequency', 'time_since_last_session', 'user_recency_score'
    ]
}

# Model parameters
MODEL_PARAMS = {
    'lightgbm': {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1
    },
    'xgboost': {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    },
    'ridge': {
        'alpha': 1.0,
        'random_state': 42
    },
    'lasso': {
        'alpha': 0.1,
        'random_state': 42
    }
}

# Cross-validation parameters
CV_PARAMS = {
    'n_splits': 5,
    'random_state': 42,
    'shuffle': True
}

# Feature engineering parameters
FEATURE_ENGINEERING_PARAMS = {
    'min_category_freq': 10,  # Minimum kategori frekansı
    'min_product_freq': 5,    # Minimum ürün frekansı
    'min_user_freq': 3,       # Minimum kullanıcı frekansı
    'outlier_threshold': 1.5, # IQR multiplier for outlier detection
    'time_features': True,    # Zaman bazlı feature'ları ekle
    'sequence_features': True, # Event sequence feature'ları ekle
    'user_features': True     # Kullanıcı bazlı feature'ları ekle
}

# Data preprocessing parameters
PREPROCESSING_PARAMS = {
    'fill_missing': 'median',  # Eksik değerleri nasıl doldur
    'scale_numerical': True,   # Sayısal değişkenleri scale et
    'encode_categorical': True, # Kategorik değişkenleri encode et
    'remove_constant': True    # Sabit değişkenleri kaldır
}

# Output parameters
OUTPUT_PARAMS = {
    'save_predictions': True,
    'save_feature_importance': True,
    'save_model': True,
    'save_features': True
}

# Random seed
RANDOM_SEED = 42

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
