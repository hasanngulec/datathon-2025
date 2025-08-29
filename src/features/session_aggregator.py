"""
Session Aggregator Module
Event'leri session bazında birleştirip feature'ları hesaplar.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class SessionAggregator:
    """Event'leri session bazında birleştiren sınıf."""
    
    def __init__(self):
        logger.info("SessionAggregator initialized")
    
    def aggregate_sessions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Event'leri session bazında birleştir."""
        logger.info("Starting session aggregation...")
        logger.info(f"Input shape: {df.shape}")
        
        # Add missing columns if they don't exist
        if 'hour' not in df.columns:
            df['hour'] = pd.to_datetime(df['event_time']).dt.hour
        if 'day_of_week' not in df.columns:
            df['day_of_week'] = pd.to_datetime(df['event_time']).dt.dayofweek
        if 'is_weekend' not in df.columns:
            df['is_weekend'] = pd.to_datetime(df['event_time']).dt.dayofweek.isin([5, 6]).astype(int)
        if 'session_value_log' not in df.columns:
            df['session_value_log'] = np.log1p(df['session_value'])
        if 'is_duplicate' not in df.columns:
            df['is_duplicate'] = 0
        if 'duplicate_count' not in df.columns:
            df['duplicate_count'] = 0
        if 'is_outlier' not in df.columns:
            df['is_outlier'] = 0
        
        # Session bazında grupla
        session_features = df.groupby('user_session').agg({
            # Event counts
            'event_type': lambda x: dict(x.value_counts()),
            
            # Product and category counts
            'product_id': 'nunique',
            'category_id': 'nunique',
            
            # Time features
            'event_time': ['min', 'max'],
            'hour': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0],
            'day_of_week': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0],
            'is_weekend': 'max',
            
            # Session value (target)
            'session_value': 'first',
            'session_value_log': 'first',
            
            # Duplicate and outlier flags
            'is_duplicate': 'max',
            'duplicate_count': 'max',
            'is_outlier': 'max'
        }).reset_index()
        
        # Flatten column names
        session_features.columns = [
            'user_session', 'event_type_counts',
            'unique_product_count', 'unique_category_count',
            'first_event_time', 'last_event_time', 'hour_of_day',
            'day_of_week', 'is_weekend', 'session_value',
            'session_value_log', 'is_duplicate', 'duplicate_count', 'is_outlier'
        ]
        
        # Add total_events column after flattening
        session_features['total_events'] = session_features['event_type_counts'].apply(lambda x: sum(x.values()))
        
        # Add user_id
        user_mapping = df.groupby('user_session')['user_id'].first()
        session_features['user_id'] = session_features['user_session'].map(user_mapping)
        
        logger.info(f"Session aggregation completed. Output shape: {session_features.shape}")
        return session_features
    
    def create_event_based_features(self, session_features: pd.DataFrame) -> pd.DataFrame:
        """Event bazlı feature'ları oluştur."""
        logger.info("Creating event-based features...")
        
        df = session_features.copy()
        
        # Event type counts
        df['view_count'] = df['event_type_counts'].apply(lambda x: x.get('VIEW', 0))
        df['add_cart_count'] = df['event_type_counts'].apply(lambda x: x.get('ADD_CART', 0))
        df['purchase_count'] = df['event_type_counts'].apply(lambda x: x.get('BUY', 0))
        df['remove_cart_count'] = df['event_type_counts'].apply(lambda x: x.get('REMOVE_CART', 0))
        
        # Ratios (with zero division protection)
        df['view_to_cart_ratio'] = np.where(
            df['view_count'] > 0,
            df['add_cart_count'] / df['view_count'],
            0
        )
        
        df['cart_to_purchase_ratio'] = np.where(
            df['add_cart_count'] > 0,
            df['purchase_count'] / df['add_cart_count'],
            0
        )
        
        # Binary flags
        df['is_purchase_session'] = (df['purchase_count'] > 0).astype(int)
        df['is_view_only_session'] = ((df['view_count'] > 0) & 
                                     (df['add_cart_count'] == 0) & 
                                     (df['purchase_count'] == 0)).astype(int)
        
        # Event type distribution percentages
        df['view_percentage'] = np.where(
            df['total_events'] > 0,
            df['view_count'] / df['total_events'] * 100,
            0
        )
        
        df['add_cart_percentage'] = np.where(
            df['total_events'] > 0,
            df['add_cart_count'] / df['total_events'] * 100,
            0
        )
        
        df['purchase_percentage'] = np.where(
            df['total_events'] > 0,
            df['purchase_count'] / df['total_events'] * 100,
            0
        )
        
        logger.info("Event-based features created")
        return df
    
    def create_time_based_features(self, session_features: pd.DataFrame) -> pd.DataFrame:
        """Zaman bazlı feature'ları oluştur."""
        logger.info("Creating time-based features...")
        
        df = session_features.copy()
        
        # Session duration
        df['session_duration'] = (
            pd.to_datetime(df['last_event_time']) - 
            pd.to_datetime(df['first_event_time'])
        ).dt.total_seconds() / 60  # Convert to minutes
        
        # Fill NaN duration with 0 (single event sessions)
        df['session_duration'] = df['session_duration'].fillna(0)
        
        # Time between events (average)
        df['time_between_events'] = np.where(
            df['total_events'] > 1,
            df['session_duration'] / (df['total_events'] - 1),
            0
        )
        
        # Hour categories
        df['hour_category'] = pd.cut(
            df['hour_of_day'],
            bins=[0, 6, 12, 18, 24],
            labels=['night', 'morning', 'afternoon', 'evening'],
            include_lowest=True
        )
        
        # Day type
        df['day_type'] = np.where(df['is_weekend'] == 1, 'weekend', 'weekday')
        
        logger.info("Time-based features created")
        return df
    
    def create_duplicate_features(self, session_features: pd.DataFrame, original_df: pd.DataFrame) -> pd.DataFrame:
        """Gelişmiş duplicate feature'ları oluştur."""
        logger.info("Creating advanced duplicate features...")
        
        df = session_features.copy()
        
        # Same product duplicate count
        product_duplicates = original_df.groupby(['user_session', 'product_id']).size().reset_index(name='product_duplicate_count')
        product_duplicates = product_duplicates[product_duplicates['product_duplicate_count'] > 1]
        
        if len(product_duplicates) > 0:
            session_product_duplicates = product_duplicates.groupby('user_session')['product_duplicate_count'].sum().reset_index()
            session_product_duplicates.columns = ['user_session', 'same_product_duplicate_count']
            df = df.merge(session_product_duplicates, on='user_session', how='left')
            df['same_product_duplicate_count'] = df['same_product_duplicate_count'].fillna(0)
        else:
            df['same_product_duplicate_count'] = 0
        
        # Duplicate product ratio
        df['duplicate_product_ratio'] = np.where(
            df['unique_product_count'] > 0,
            df['same_product_duplicate_count'] / df['unique_product_count'],
            0
        )
        
        # Duplicate event type pattern
        def get_duplicate_event_pattern(event_counts):
            duplicate_events = {k: v for k, v in event_counts.items() if v > 1}
            if duplicate_events:
                return '_'.join([f"{k}_{v}" for k, v in duplicate_events.items()])
            return 'no_duplicates'
        
        df['duplicate_event_type_pattern'] = df['event_type_counts'].apply(get_duplicate_event_pattern)
        
        logger.info("Advanced duplicate features created")
        return df
    
    def create_user_based_features(self, session_features: pd.DataFrame) -> pd.DataFrame:
        """Kullanıcı bazlı feature'ları oluştur."""
        logger.info("Creating user-based features...")
        
        df = session_features.copy()
        
        # User total sessions
        user_session_counts = df.groupby('user_id')['user_session'].count().reset_index()
        user_session_counts.columns = ['user_id', 'user_total_sessions']
        df = df.merge(user_session_counts, on='user_id', how='left')
        
        # User average session value (excluding current session)
        user_avg_values = df.groupby('user_id').apply(
            lambda x: x['session_value'].expanding().mean().shift(1)
        ).reset_index(level=0, drop=True)
        df['user_avg_session_value'] = user_avg_values
        
        # Fill NaN with overall mean
        df['user_avg_session_value'] = df['user_avg_session_value'].fillna(df['session_value'].mean())
        
        # User purchase ratio
        user_purchase_counts = df.groupby('user_id')['is_purchase_session'].sum().reset_index()
        user_purchase_counts.columns = ['user_id', 'user_total_purchases']
        df = df.merge(user_purchase_counts, on='user_id', how='left')
        
        df['user_purchase_ratio'] = np.where(
            df['user_total_sessions'] > 0,
            df['user_total_purchases'] / df['user_total_sessions'],
            0
        )
        
        # User session frequency (sessions per day)
        df['user_session_frequency'] = df['user_total_sessions'] / 30  # Assuming 30 days
        
        logger.info("User-based features created")
        return df
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tüm feature'ları oluştur."""
        logger.info("Creating all features...")
        
        # Step 1: Session aggregation
        session_features = self.aggregate_sessions(df)
        
        # Step 2: Event-based features
        session_features = self.create_event_based_features(session_features)
        
        # Step 3: Time-based features
        session_features = self.create_time_based_features(session_features)
        
        # Step 4: Duplicate features
        session_features = self.create_duplicate_features(session_features, df)
        
        # Step 5: User-based features
        session_features = self.create_user_based_features(session_features)
        
        # Clean up intermediate columns
        columns_to_drop = ['event_type_counts', 'first_event_time', 'last_event_time']
        session_features = session_features.drop(columns=columns_to_drop, errors='ignore')
        
        logger.info(f"All features created. Final shape: {session_features.shape}")
        logger.info(f"Feature columns: {list(session_features.columns)}")
        
        return session_features

if __name__ == "__main__":
    # Test the session aggregator
    from data.data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    train_df, _, _ = loader.load_all_data()
    
    # Create features
    aggregator = SessionAggregator()
    features_df = aggregator.create_all_features(train_df)
    
    print("Session aggregation test completed!")
    print(f"Original shape: {train_df.shape}")
    print(f"Features shape: {features_df.shape}")
    print(f"Number of features: {len(features_df.columns)}")
