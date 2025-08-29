#!/usr/bin/env python3
"""
Datathon 2025 - Week 2, Adım 4: Advanced Sequence Features
==========================================================

Bu script event sequence patterns'dan gelişmiş features çıkarır:
- N-gram analysis (2-gram, 3-gram)
- Sequence embeddings
- Markov chain features
- Pattern frequency features
- Sequence complexity metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

def load_original_data():
    """Original train/test data yükle (sequence bilgisi için)"""
    print("📁 Original veri setleri yükleniyor...")
    
    train_df = pd.read_csv('datasets/train.csv')
    test_df = pd.read_csv('datasets/test.csv')
    
    # Datetime conversion
    train_df['event_time'] = pd.to_datetime(train_df['event_time'])
    test_df['event_time'] = pd.to_datetime(test_df['event_time'])
    
    print(f"✅ Train: {train_df.shape}")
    print(f"✅ Test: {test_df.shape}")
    
    return train_df, test_df

def load_features():
    """Existing features yükle"""
    print("\n📁 Existing features yükleniyor...")
    
    train_features = pd.read_csv('train_features.csv')
    test_features = pd.read_csv('test_features.csv')
    
    print(f"✅ Train features: {train_features.shape}")
    print(f"✅ Test features: {test_features.shape}")
    
    return train_features, test_features

def create_event_sequences(df):
    """Her session için event sequence'ı oluştur"""
    print(f"\n🔗 EVENT SEQUENCES OLUŞTURULUYOR")
    print("=" * 50)
    
    # Session başına event sequences
    sequences = df.groupby('user_session').apply(
        lambda x: ' '.join(x.sort_values('event_time')['event_type'])
    ).reset_index()
    sequences.columns = ['user_session', 'event_sequence']
    
    print(f"📊 Toplam session: {len(sequences):,}")
    
    # Sequence stats
    sequences['sequence_length'] = sequences['event_sequence'].str.split().str.len()
    
    print(f"📏 Sequence uzunluk dağılımı:")
    length_stats = sequences['sequence_length'].describe()
    for stat, value in length_stats.items():
        print(f"   {stat}: {value:.1f}")
    
    # En popüler sequences
    print(f"\n🔥 En popüler sequences (top 10):")
    sequence_counts = sequences['event_sequence'].value_counts()
    for i, (seq, count) in enumerate(sequence_counts.head(10).items(), 1):
        print(f"   {i:2d}. '{seq}' ({count:,} times, {count/len(sequences)*100:.1f}%)")
    
    return sequences

def create_ngram_features(sequences, n_range=(1, 3), max_features=50):
    """N-gram features oluştur"""
    print(f"\n📝 N-GRAM FEATURES")
    print("=" * 40)
    
    ngram_features = {}
    
    for n in range(n_range[0], n_range[1] + 1):
        print(f"\n🔄 {n}-gram analysis:")
        
        # CountVectorizer ile n-grams
        vectorizer = CountVectorizer(
            ngram_range=(n, n),
            max_features=max_features,
            token_pattern=r'\S+',  # Whitespace'le split et
            lowercase=False
        )
        
        # Fit ve transform
        ngram_matrix = vectorizer.fit_transform(sequences['event_sequence'])
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"   📊 {n}-gram features: {len(feature_names)}")
        print(f"   📊 Sparsity: {(1 - ngram_matrix.nnz / ngram_matrix.size) * 100:.1f}%")
        
        # En popüler n-grams
        ngram_sums = np.array(ngram_matrix.sum(axis=0)).flatten()
        top_indices = ngram_sums.argsort()[-5:][::-1]
        
        print(f"   🔝 Top 5 {n}-grams:")
        for i, idx in enumerate(top_indices, 1):
            print(f"      {i}. '{feature_names[idx]}' ({ngram_sums[idx]:,} times)")
        
        # DataFrame'e çevir
        ngram_df = pd.DataFrame(
            ngram_matrix.toarray(), 
            columns=[f'{n}gram_{name}' for name in feature_names]
        )
        ngram_df['user_session'] = sequences['user_session'].values
        
        ngram_features[f'{n}gram'] = ngram_df
    
    return ngram_features

def create_markov_features(sequences):
    """Markov chain transition features"""
    print(f"\n🔄 MARKOV CHAIN FEATURES")
    print("=" * 40)
    
    # Transition matrix hesapla
    transitions = defaultdict(int)
    transition_counts = defaultdict(int)
    
    for seq in sequences['event_sequence']:
        events = seq.split()
        for i in range(len(events) - 1):
            current = events[i]
            next_event = events[i + 1]
            transitions[(current, next_event)] += 1
            transition_counts[current] += 1
    
    # Transition probabilities
    transition_probs = {}
    for (current, next_event), count in transitions.items():
        prob = count / transition_counts[current]
        transition_probs[(current, next_event)] = prob
    
    print(f"📊 Toplam transition: {len(transitions)}")
    print(f"📊 Unique transitions: {len(set(transitions.keys()))}")
    
    # En yaygın transitions
    print(f"\n🔗 En yaygın transitions:")
    sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)
    for i, ((from_event, to_event), count) in enumerate(sorted_transitions[:8], 1):
        prob = transition_probs[(from_event, to_event)]
        print(f"   {i}. {from_event} → {to_event}: {count:,} times ({prob:.3f})")
    
    # Session-level transition features
    markov_features = []
    
    for _, row in sequences.iterrows():
        events = row['event_sequence'].split()
        session_features = {
            'user_session': row['user_session'],
            'unique_transitions': 0,
            'avg_transition_prob': 0,
            'max_transition_prob': 0,
            'transition_entropy': 0
        }
        
        if len(events) > 1:
            session_transitions = []
            session_probs = []
            
            for i in range(len(events) - 1):
                current = events[i]
                next_event = events[i + 1]
                transition = (current, next_event)
                
                if transition in transition_probs:
                    prob = transition_probs[transition]
                    session_transitions.append(transition)
                    session_probs.append(prob)
            
            if session_probs:
                session_features['unique_transitions'] = len(set(session_transitions))
                session_features['avg_transition_prob'] = np.mean(session_probs)
                session_features['max_transition_prob'] = np.max(session_probs)
                
                # Transition entropy
                if len(session_probs) > 1:
                    probs = np.array(session_probs)
                    probs = probs / probs.sum()  # Normalize
                    entropy = -np.sum(probs * np.log2(probs + 1e-10))
                    session_features['transition_entropy'] = entropy
        
        markov_features.append(session_features)
    
    markov_df = pd.DataFrame(markov_features)
    
    print(f"\n📊 Markov features oluşturuldu:")
    for col in ['unique_transitions', 'avg_transition_prob', 'max_transition_prob', 'transition_entropy']:
        print(f"   {col}: mean={markov_df[col].mean():.3f}, std={markov_df[col].std():.3f}")
    
    return markov_df, transition_probs

def create_pattern_features(sequences):
    """Pattern-based features"""
    print(f"\n🎨 PATTERN FEATURES")
    print("=" * 40)
    
    pattern_features = []
    
    for _, row in sequences.iterrows():
        events = row['event_sequence'].split()
        session_features = {
            'user_session': row['user_session'],
            
            # Basic patterns
            'starts_with_view': events[0] == 'VIEW' if events else 0,
            'ends_with_buy': events[-1] == 'BUY' if events else 0,
            'has_cart_abandonment': ('ADD_CART' in events and 'BUY' not in events),
            
            # Sequence patterns
            'has_immediate_buy': 'VIEW BUY' in row['event_sequence'],
            'has_cart_remove_add': 'REMOVE_CART ADD_CART' in row['event_sequence'],
            'has_view_chain': 'VIEW VIEW' in row['event_sequence'],
            
            # Repetition patterns
            'max_consecutive_views': 0,
            'max_consecutive_adds': 0,
            'event_type_switches': 0,
            
            # Purchase patterns
            'buy_after_view_count': row['event_sequence'].count('VIEW BUY'),
            'buy_after_cart_count': row['event_sequence'].count('ADD_CART BUY'),
            
            # Complex patterns
            'full_journey': ('VIEW' in events and 'ADD_CART' in events and 'BUY' in events),
            'exploration_only': ('VIEW' in events and 'ADD_CART' not in events and 'BUY' not in events),
            'cart_focused': (events.count('ADD_CART') > events.count('VIEW') if events else False)
        }
        
        # Calculate consecutive patterns
        if events:
            # Consecutive views
            current_views = 0
            max_views = 0
            for event in events:
                if event == 'VIEW':
                    current_views += 1
                    max_views = max(max_views, current_views)
                else:
                    current_views = 0
            session_features['max_consecutive_views'] = max_views
            
            # Consecutive adds
            current_adds = 0
            max_adds = 0
            for event in events:
                if event == 'ADD_CART':
                    current_adds += 1
                    max_adds = max(max_adds, current_adds)
                else:
                    current_adds = 0
            session_features['max_consecutive_adds'] = max_adds
            
            # Event type switches
            switches = 0
            for i in range(1, len(events)):
                if events[i] != events[i-1]:
                    switches += 1
            session_features['event_type_switches'] = switches
        
        pattern_features.append(session_features)
    
    pattern_df = pd.DataFrame(pattern_features)
    
    # Pattern statistics
    print(f"📊 Pattern statistics:")
    binary_cols = ['starts_with_view', 'ends_with_buy', 'has_cart_abandonment', 
                   'has_immediate_buy', 'full_journey', 'exploration_only']
    
    for col in binary_cols:
        pct = pattern_df[col].mean() * 100
        print(f"   {col}: {pct:.1f}%")
    
    return pattern_df

def create_sequence_complexity_features(sequences):
    """Sequence complexity metrics"""
    print(f"\n🧮 SEQUENCE COMPLEXITY FEATURES")
    print("=" * 40)
    
    complexity_features = []
    
    for _, row in sequences.iterrows():
        events = row['event_sequence'].split()
        session_features = {
            'user_session': row['user_session'],
            'sequence_entropy': 0,
            'event_diversity': 0,
            'repetition_ratio': 0,
            'sequence_compression_ratio': 0,
            'longest_subsequence': 0
        }
        
        if events:
            # Event diversity (unique events / total events)
            unique_events = len(set(events))
            total_events = len(events)
            session_features['event_diversity'] = unique_events / total_events
            
            # Repetition ratio
            event_counts = Counter(events)
            max_count = max(event_counts.values())
            session_features['repetition_ratio'] = max_count / total_events
            
            # Sequence entropy
            event_probs = np.array(list(event_counts.values())) / total_events
            entropy = -np.sum(event_probs * np.log2(event_probs + 1e-10))
            session_features['sequence_entropy'] = entropy
            
            # Compression ratio (unique patterns / total length)
            sequence_str = row['event_sequence']
            compressed_length = len(set(sequence_str.split()))
            session_features['sequence_compression_ratio'] = compressed_length / len(sequence_str.replace(' ', ''))
            
            # Longest increasing subsequence (by event type order)
            event_order = {'VIEW': 1, 'ADD_CART': 2, 'REMOVE_CART': 1.5, 'BUY': 3}
            event_values = [event_order.get(event, 0) for event in events]
            
            # Simple LIS calculation
            if event_values:
                lis_length = 1
                current_length = 1
                for i in range(1, len(event_values)):
                    if event_values[i] >= event_values[i-1]:
                        current_length += 1
                        lis_length = max(lis_length, current_length)
                    else:
                        current_length = 1
                session_features['longest_subsequence'] = lis_length
        
        complexity_features.append(session_features)
    
    complexity_df = pd.DataFrame(complexity_features)
    
    print(f"📊 Complexity metrics:")
    for col in ['sequence_entropy', 'event_diversity', 'repetition_ratio']:
        print(f"   {col}: mean={complexity_df[col].mean():.3f}, std={complexity_df[col].std():.3f}")
    
    return complexity_df

def combine_sequence_features(train_sequences, test_sequences, 
                             train_features, test_features):
    """Tüm sequence features'ı combine et"""
    print(f"\n🔗 SEQUENCE FEATURES COMBINATION")
    print("=" * 50)
    
    # Train sequences
    print("🔄 Train sequence features...")
    train_ngrams = create_ngram_features(train_sequences, n_range=(1, 3), max_features=30)
    train_markov, transition_probs = create_markov_features(train_sequences)
    train_patterns = create_pattern_features(train_sequences)
    train_complexity = create_sequence_complexity_features(train_sequences)
    
    # Test sequences
    print("\n🔄 Test sequence features...")
    test_ngrams = create_ngram_features(test_sequences, n_range=(1, 3), max_features=30)
    test_markov, _ = create_markov_features(test_sequences)  # Same transition probs
    test_patterns = create_pattern_features(test_sequences)
    test_complexity = create_sequence_complexity_features(test_sequences)
    
    # Train features combination
    train_combined = train_features.copy()
    
    # Add sequence features
    train_combined = train_combined.merge(train_markov, on='user_session', how='left')
    train_combined = train_combined.merge(train_patterns, on='user_session', how='left')
    train_combined = train_combined.merge(train_complexity, on='user_session', how='left')
    
    # Add n-grams (sample few important ones)
    for ngram_type, ngram_df in train_ngrams.items():
        # Top 10 most frequent n-grams
        feature_cols = [col for col in ngram_df.columns if col != 'user_session']
        ngram_sums = ngram_df[feature_cols].sum().sort_values(ascending=False)
        top_ngrams = ngram_sums.head(10).index.tolist()
        
        selected_ngram_df = ngram_df[['user_session'] + top_ngrams]
        train_combined = train_combined.merge(selected_ngram_df, on='user_session', how='left')
    
    # Test features combination (same structure)
    test_combined = test_features.copy()
    test_combined = test_combined.merge(test_markov, on='user_session', how='left')
    test_combined = test_combined.merge(test_patterns, on='user_session', how='left')
    test_combined = test_combined.merge(test_complexity, on='user_session', how='left')
    
    # Add same n-grams to test
    for ngram_type, ngram_df in test_ngrams.items():
        feature_cols = [col for col in ngram_df.columns if col != 'user_session']
        if feature_cols:  # Check if any features exist
            # Match train's top n-grams
            train_ngram_cols = [col for col in train_combined.columns if col.startswith(f'{ngram_type}_')]
            matching_cols = [col for col in feature_cols if f'{ngram_type}_{col.split("_", 1)[1]}' in train_ngram_cols]
            
            if matching_cols:
                selected_cols = ['user_session'] + matching_cols[:10]  # Top 10
                # Rename to match train
                rename_dict = {col: f'{ngram_type}_{col.split("_", 1)[1]}' for col in matching_cols}
                selected_ngram_df = ngram_df[selected_cols].rename(columns=rename_dict)
                test_combined = test_combined.merge(selected_ngram_df, on='user_session', how='left')
    
    # Fill missing values
    train_combined = train_combined.fillna(0)
    test_combined = test_combined.fillna(0)
    
    print(f"📊 Final feature counts:")
    print(f"   Train: {train_combined.shape}")
    print(f"   Test: {test_combined.shape}")
    
    return train_combined, test_combined

def evaluate_with_sequence_features(train_combined, test_combined):
    """Sequence features ile model evaluation"""
    print(f"\n🤖 MODEL EVALUATION WITH SEQUENCE FEATURES")
    print("=" * 60)
    
    # Prepare data - ortak features seç
    exclude_cols = ['user_session', 'user_id', 'session_value', 'first_event_time', 'last_event_time']
    
    train_cols = set(train_combined.columns)
    test_cols = set(test_combined.columns)
    common_cols = train_cols.intersection(test_cols)
    
    feature_cols = [col for col in common_cols if col not in exclude_cols]
    feature_cols = [col for col in feature_cols if train_combined[col].dtype in ['int64', 'float64']]
    
    print(f"📊 Ortak features: {len(feature_cols)}/{len(train_combined.columns)-len(exclude_cols)}")
    
    X = train_combined[feature_cols]
    y = train_combined['session_value']
    X_test = test_combined[feature_cols]
    
    print(f"📊 Features used: {len(feature_cols)}")
    
    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Models
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0, random_state=42)
    }
    
    results = []
    
    for model_name, model in models.items():
        print(f"\n🔄 {model_name}:")
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        mse = mean_squared_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        print(f"   MSE: {mse:.2f}")
        print(f"   R²: {r2:.4f}")
        
        results.append({
            'model': model_name,
            'mse': mse,
            'r2': r2,
            'trained_model': model
        })
    
    # Best model seç
    best_result = min(results, key=lambda x: x['mse'])
    
    print(f"\n🏆 EN İYİ MODEL: {best_result['model']}")
    print(f"   MSE: {best_result['mse']:.2f}")
    print(f"   R²: {best_result['r2']:.4f}")
    
    # Test predictions
    best_model = best_result['trained_model']
    best_model.fit(X, y)  # Full train data
    y_test_pred = best_model.predict(X_test)
    y_test_pred = np.clip(y_test_pred, 0, None)
    
    # Submission
    submission = pd.DataFrame({
        'user_session': test_combined['user_session'],
        'session_value': y_test_pred
    })
    
    submission.to_csv('sequence_features_submission.csv', index=False)
    
    print(f"\n📤 SUBMISSION OLUŞTURULDU")
    print(f"✅ sequence_features_submission.csv")
    print(f"   Prediction stats:")
    print(f"      Min: {y_test_pred.min():.2f}")
    print(f"      Max: {y_test_pred.max():.2f}")
    print(f"      Mean: {y_test_pred.mean():.2f}")
    print(f"      Std: {y_test_pred.std():.2f}")
    
    return results

def main():
    """Ana fonksiyon"""
    print("🚀 Week 2 - Adım 4: Advanced Sequence Features")
    print("=" * 70)
    
    # Original data yükle
    train_df, test_df = load_original_data()
    
    # Existing features yükle
    train_features, test_features = load_features()
    
    # Event sequences oluştur
    train_sequences = create_event_sequences(train_df)
    test_sequences = create_event_sequences(test_df)
    
    # Sequence features combine et
    train_combined, test_combined = combine_sequence_features(
        train_sequences, test_sequences, train_features, test_features
    )
    
    # Model evaluation
    results = evaluate_with_sequence_features(train_combined, test_combined)
    
    # Sonuçları kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv('sequence_features_results.csv', index=False)
    
    print(f"\n✅ Advanced sequence features tamamlandı!")
    print(f"📁 Dosyalar:")
    print(f"   - sequence_features_submission.csv")
    print(f"   - sequence_features_results.csv")

if __name__ == "__main__":
    main()
