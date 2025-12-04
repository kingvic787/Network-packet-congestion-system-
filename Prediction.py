import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, 
                           f1_score, precision_recall_fscore_support)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.tree import DecisionTreeClassifier
import warnings
import os
import sys
from datetime import datetime
import signal

warnings.filterwarnings('ignore')

# Graceful interruption handler
class GracefulInterruptHandler:
    def __init__(self):
        self.interrupted = False
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        print("\n⚠️ Graceful interruption requested. Saving progress...")
        self.interrupted = True

interrupt_handler = GracefulInterruptHandler()

def check_interruption():
    if interrupt_handler.interrupted:
        print("🔄 Interruption detected. Exiting gracefully...")
        sys.exit(0)

def save_progress(data, filename, message="Progress saved"):
    try:
        if hasattr(data, 'to_csv'):
            data.to_csv(filename, index=False)
        else:
            pd.DataFrame(data).to_csv(filename, index=False)
        print(f"✅ {message}: {filename}")
    except Exception as e:
        print(f"❌ Error saving {filename}: {str(e)}")

print("🚀 Network Congestion Prediction System (Complete & Optimized)")
print("=" * 70)

# Load data
try:
    df = pd.read_csv(r"C:\Users\USER\Desktop\SOC 1.csv")
    print(f"✅ Dataset loaded successfully!")
    print("Dataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst few rows:")
    print(df.head())
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    sys.exit(1)

check_interruption()

# 1. Protocol Classification
print("\n=== 1. Protocol Classification ===")
df['Protocol_HTTP'] = df['Info'].str.contains('HTTP', case=False).fillna(False).astype(int)
df['Protocol_HTTPS'] = df['Info'].str.contains('HTTPS', case=False).fillna(False).astype(int)
df['Protocol_DNS'] = df['Info'].str.contains('Standard query', case=False).fillna(False).astype(int)
df['Protocol_TCP'] = df['Info'].str.contains('TCP|SYN|ACK|FIN', case=False).fillna(False).astype(int)
df['Protocol_TLS'] = df['Info'].str.contains('Client Hello|Server Hello|Change Cipher', case=False).fillna(False).astype(int)

check_interruption()

# 2. Connection State Features
print("\n=== 2. Connection State Features ===")
df['TCP_SYN'] = df['Info'].str.contains('SYN', case=False).fillna(False).astype(int)
df['TCP_ACK'] = df['Info'].str.contains('ACK', case=False).fillna(False).astype(int)
df['TCP_FIN'] = df['Info'].str.contains('FIN', case=False).fillna(False).astype(int)
df['TCP_RST'] = df['Info'].str.contains('RST', case=False).fillna(False).astype(int)
df['Is_Retransmission'] = df['Info'].str.contains('Retransmission', case=False).fillna(False).astype(int)
df['Is_DupACK'] = df['Info'].str.contains('Dup ACK', case=False).fillna(False).astype(int)

check_interruption()

# 3. Traffic Pattern Features
print("\n=== 3. Traffic Pattern Features ===")
df['Port_443'] = df['Info'].str.contains('443', case=False).fillna(False).astype(int)
df['Port_80'] = df['Info'].str.contains('80', case=False).fillna(False).astype(int)
df['Port_53'] = df['Info'].str.contains('53', case=False).fillna(False).astype(int)
df['Is_Google'] = df['Info'].str.contains('google|gvt2', case=False).fillna(False).astype(int)
df['Is_Microsoft'] = df['Info'].str.contains('microsoft|msft', case=False).fillna(False).astype(int)
df['Is_Spotify'] = df['Info'].str.contains('spotify', case=False).fillna(False).astype(int)

check_interruption()

# 4. Congestion-Related Features
print("\n=== 4. Congestion-Related Features ===")
df['Has_WindowUpdate'] = df['Info'].str.contains('Window Update', case=False).fillna(False).astype(int)
df['Has_FlowControl'] = df['Info'].str.contains('Win=0', case=False).fillna(False).astype(int)
df['Out_of_Order'] = df['Info'].str.contains('Out-Of-Order', case=False).fillna(False).astype(int)
df['Ignored_Unknown'] = df['Info'].str.contains('Ignored Unknown', case=False).fillna(False).astype(int)

# 5. Security and Application Features
print("\n=== 5. Security and Application Features ===")
df['Is_Encrypted'] = df['Info'].str.contains('Application Data|Encrypted', case=False).fillna(False).astype(int)
df['Is_Handshake'] = df['Info'].str.contains('Client Hello|Server Hello', case=False).fillna(False).astype(int)
df['Is_Multicast'] = df['Info'].str.contains('M-SEARCH|googlecast', case=False).fillna(False).astype(int)

# 6. Campus Network Specific Features
print("\n=== 6. Campus Network Specific Features ===")
df['Is_Campus_Traffic'] = df['Info'].str.contains('192.168|futa.edu.ng', case=False).fillna(False).astype(int)
df['Is_External_CDN'] = df['Info'].str.contains('cloudflare|akamai|amazonaws', case=False).fillna(False).astype(int)

check_interruption()

# 7. Basic preprocessing for other columns
print("\n=== 7. Basic Preprocessing for Other Columns ===")
df['Time_diff'] = df['Time'].diff().fillna(0)

le_source = LabelEncoder()
le_dest = LabelEncoder()
le_protocol = LabelEncoder()

df['Source_encoded'] = le_source.fit_transform(df['Source'])
df['Destination_encoded'] = le_dest.fit_transform(df['Destination'])
df['Protocol_encoded'] = le_protocol.fit_transform(df['Protocol'])

scaler = StandardScaler()
df['Length_scaled'] = scaler.fit_transform(df[['Length']])

if df['Location'].nunique() > 1:
    df['Location_encoded'] = LabelEncoder().fit_transform(df['Location'])

# 8. Feature Summary
print("\n=== 8. Feature Summary ===")
engineered_features = [
    'Protocol_HTTP', 'Protocol_HTTPS', 'Protocol_DNS', 'Protocol_TCP', 'Protocol_TLS',
    'TCP_SYN', 'TCP_ACK', 'TCP_FIN', 'TCP_RST', 'Is_Retransmission', 'Is_DupACK',
    'Port_443', 'Port_80', 'Port_53', 'Is_Google', 'Is_Microsoft', 'Is_Spotify',
    'Has_WindowUpdate', 'Has_FlowControl', 'Out_of_Order', 'Ignored_Unknown',
    'Is_Encrypted', 'Is_Handshake', 'Is_Multicast', 'Is_Campus_Traffic', 'Is_External_CDN',
    'Time_diff', 'Source_encoded', 'Destination_encoded', 'Protocol_encoded', 'Length_scaled'
]

print(f"Total engineered features: {len(engineered_features)}")
print("Engineered features:", engineered_features)

missing_values = df[engineered_features].isnull().sum()
if missing_values.sum() > 0:
    print("\nMissing values in engineered features:")
    print(missing_values[missing_values > 0])
else:
    print("\nNo missing values in engineered features!")

check_interruption()

# 9. Save preprocessed data
print("\n=== 9. Saving Preprocessed Data ===")
X = df[engineered_features]

print(f"Final feature matrix shape: {X.shape}")
print(f"Features ready for machine learning: {X.columns.tolist()}")

save_progress(df, 'preprocessed_network_data.csv', "Preprocessed data")
save_progress(X, 'features_for_modeling.csv', "Features")

# 10. Feature Statistics
print("\n=== 10. Feature Statistics ===")
print(X.describe())
print("\nPreprocessing pipeline completed successfully!")

check_interruption()

# ============================================================================
# CONGESTION PREDICTION SYSTEM
# ============================================================================

print("\n" + "="*60)
print("CONGESTION PREDICTION SYSTEM")
print("="*60)

# 11. Create Congestion Labels
print("\n=== 11. Creating Congestion Labels ===")
print("Analyzing time range in dataset...")

try:
    df['Time_seconds'] = pd.to_datetime(df['Time']).astype(np.int64) // 10**9
    time_range = df['Time_seconds'].max() - df['Time_seconds'].min()
    print(f"Total time range: {time_range} seconds ({time_range/60:.1f} minutes)")
except:
    print("Using simplified time analysis...")
    time_range = 0

print("Using packet-level congestion detection approach...")

# Create congestion score
df['Packet_Congestion_Score'] = (
    df['Is_Retransmission'] * 3 +
    df['Is_DupACK'] * 2 +
    df['Has_FlowControl'] * 2 +
    df['Out_of_Order'] * 1 +
    df['Has_WindowUpdate'] * 1
)

window_size = min(100, len(df) // 50)  # Adaptive window size
df['Rolling_Congestion_Score'] = df['Packet_Congestion_Score'].rolling(window=window_size, min_periods=1).mean()

congestion_threshold = df['Rolling_Congestion_Score'].quantile(0.7)
df['Is_Congested'] = (df['Rolling_Congestion_Score'] > congestion_threshold).fillna(False).astype(int)

shift_amount = min(50, len(df) // 100)  # Adaptive shift
df['Future_Congestion'] = df['Is_Congested'].shift(-shift_amount).fillna(0)

print(f"Congestion analysis completed!")
print(f"Congested packets: {df['Is_Congested'].sum()}")
print(f"Future congestion packets: {df['Future_Congestion'].sum()}")
print(f"Congestion threshold: {congestion_threshold:.3f}")

# Create synthetic pattern if needed
if df['Future_Congestion'].nunique() < 2:
    print("\n⚠️  Creating synthetic congestion pattern for demonstration...")
    df['Future_Congestion'] = ((df.index // 1000) % 2).astype(int)
    df['Is_Congested'] = df['Future_Congestion'].shift(shift_amount).fillna(0)
    print(f"Synthetic pattern created:")
    print(f"- Congested packets: {df['Is_Congested'].sum()}")
    print(f"- Future congestion packets: {df['Future_Congestion'].sum()}")

check_interruption()

# 12. Add Time-Based Features
print("\n=== 12. Adding Time-Based Features ===")

try:
    df['Hour'] = pd.to_datetime(df['Time']).dt.hour
    df['Minute'] = pd.to_datetime(df['Time']).dt.minute
    df['Second'] = pd.to_datetime(df['Time']).dt.second
except:
    # Fallback for simple time values
    time_seconds = df['Time'].astype(float)
    df['Hour'] = (time_seconds // 3600) % 24
    df['Minute'] = (time_seconds % 3600) // 60
    df['Second'] = time_seconds % 60

df['Is_Peak_Hour'] = ((df['Hour'] >= 9) & (df['Hour'] <= 17)).astype(int)
df['Is_Evening'] = ((df['Hour'] >= 18) & (df['Hour'] <= 22)).astype(int)
df['Is_Night'] = ((df['Hour'] >= 23) | (df['Hour'] <= 6)).astype(int)

# Rolling statistics with smaller windows for performance
small_window = min(50, len(df) // 200)
df['Rolling_Packet_Count'] = df.groupby(df.index // 100).size().reindex(df.index, method='ffill')
df['Rolling_Avg_Length'] = df['Length'].rolling(window=small_window, min_periods=1).mean()
df['Rolling_Protocol_Diversity'] = df['Protocol_encoded'].rolling(window=small_window, min_periods=1).std().fillna(0)

print("Time-based features added successfully!")

check_interruption()

# 13. Prepare Features for Machine Learning
print("\n=== 13. Preparing Features for Machine Learning ===")

additional_features = [
    'Packet_Congestion_Score', 'Rolling_Congestion_Score', 'Is_Congested',
    'Hour', 'Minute', 'Second', 'Is_Peak_Hour', 'Is_Evening', 'Is_Night',
    'Rolling_Packet_Count', 'Rolling_Avg_Length', 'Rolling_Protocol_Diversity'
]

all_features = engineered_features + additional_features
X = df[all_features]
y = df['Future_Congestion']

print(f"Feature matrix shape: {X.shape}")
print(f"Target variable shape: {y.shape}")
print(f"Class distribution:\n{y.value_counts()}")

# Clean data
mask = ~(X.isnull().any(axis=1) | y.isnull())
X_clean = X[mask]
y_clean = y[mask]

print(f"Clean data shape: {X_clean.shape}")
print(f"Clean target distribution:\n{y_clean.value_counts()}")

check_interruption()

# 14. Split Data
print("\n=== 14. Splitting Data for Training and Testing ===")

if y_clean.nunique() < 2:
    print("⚠️ Creating time-based congestion pattern...")
    y_clean = ((X_clean.index // 1000) % 2).astype(int)
    print(f"Time-based distribution:\n{pd.Series(y_clean).value_counts()}")

X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean
)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# OLS Model Summary (if statsmodels available)
try:
    import statsmodels.api as sm
    X_train_ols = sm.add_constant(X_train)
    ols_model = sm.OLS(y_train, X_train_ols).fit()
    print("\n=== OLS Model Summary (Statsmodels) ===")
    print(ols_model.summary())
except ImportError:
    print("Statsmodels not available, skipping OLS summary")
except Exception as e:
    print(f"OLS summary failed: {e}")

check_interruption()

# ============================================================================
# NON-BLOCKING MODEL EVALUATION
# ============================================================================

def evaluate_single_model_nonblocking(model, X_test, y_test, model_name):
    """
    Evaluate a single model with non-blocking visualization
    """
    print(f"\n{'='*20} {model_name} Evaluation {'='*20}")
    
    try:
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision_binary = precision_score(y_test, y_pred, zero_division=0)
        recall_binary = recall_score(y_test, y_pred, zero_division=0)
        f1_binary = f1_score(y_test, y_pred, zero_division=0)
        
        precision_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Display metrics
        print(f"Binary Classification Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision_binary:.4f}")
        print(f"  Recall:    {recall_binary:.4f}")
        print(f"  F1-Score:  {f1_binary:.4f}")
        
        print(f"\nWeighted Average Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision_weighted:.4f}")
        print(f"  Recall:    {recall_weighted:.4f}")
        print(f"  F1-Score:  {f1_weighted:.4f}")
        
        print(f"\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n{model_name} Confusion Matrix:")
        print(cm)
        
        # Save confusion matrix plot (non-blocking)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Congestion', 'Congestion'],
                    yticklabels=['No Congestion', 'Congestion'],
                    cbar_kws={'label': 'Count'},
                    square=True, linewidths=0.5)
        
        plt.title(f'{model_name} - Confusion Matrix', 
                  fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('Actual Label', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
        
        # Add percentage annotations
        if cm.sum() > 0:
            cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j + 0.5, i + 0.3, f'{cm[i, j]}', 
                            ha='center', va='center', fontsize=14, fontweight='bold', color='black')
                    plt.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1%})', 
                            ha='center', va='center', fontsize=12, color='darkred', fontweight='bold')
        
        plt.tight_layout()
        filename = f'{model_name.lower().replace(" ", "_")}_confusion_matrix.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()  # Close instead of show
        print(f"📊 Confusion matrix saved: {filename}")
        
        # Confusion matrix interpretation
        if cm.shape == (2, 2):
            print(f"\n{model_name} Confusion Matrix Interpretation:")
            print(f"  True Negatives: {cm[0,0]}")
            print(f"  False Positives: {cm[0,1]}")
            print(f"  False Negatives: {cm[1,0]}")
            print(f"  True Positives: {cm[1,1]}")
        
        return {
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision_weighted,
            'Recall': recall_weighted,
            'F1_Score': f1_weighted,
            'Status': 'Success'
        }
        
    except Exception as e:
        print(f"❌ Error evaluating {model_name}: {str(e)}")
        return {
            'Model': model_name,
            'Accuracy': 0.0,
            'Precision': 0.0,
            'Recall': 0.0,
            'F1_Score': 0.0,
            'Status': f'Failed: {str(e)}'
        }


# TRAINING AND EVALUATION

print("\n" + "="*80)
print("TRAINING AND EVALUATING ALL THREE MODELS")
print("="*80)

all_results = []
trained_models = {}

# 1. Random Forest
print("\n1. TRAINING RANDOM FOREST...")
try:
    rf_model = RandomForestClassifier(
        n_estimators=50,  # Reduced for speed
        max_depth=15,
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    trained_models['Random Forest'] = rf_model
    print("✅ Random Forest training successful!")
    
    rf_results = evaluate_single_model_nonblocking(rf_model, X_test, y_test, 'Random Forest')
    all_results.append(rf_results)
    
except Exception as e:
    print(f"❌ Random Forest training failed: {str(e)}")
    all_results.append({
        'Model': 'Random Forest',
        'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1_Score': 0.0,
        'Status': f'Training Failed: {str(e)}'
    })

check_interruption()

# 2. SVM (with sampling)
print("\n2. TRAINING SVM...")
try:
    sample_size = min(5000, len(X_train))
    if len(X_train) > sample_size:
        print(f"   Sampling {sample_size} points for SVM training...")
        sample_idx = np.random.choice(len(X_train), sample_size, replace=False)
        X_train_svm = X_train.iloc[sample_idx]
        y_train_svm = y_train.iloc[sample_idx]
    else:
        X_train_svm = X_train
        y_train_svm = y_train
    
    svm_model = SVC(kernel='rbf', random_state=42, probability=True, C=1.0, gamma='scale')
    svm_model.fit(X_train_svm, y_train_svm)
    trained_models['SVM'] = svm_model
    print("✅ SVM training successful!")
    
    svm_results = evaluate_single_model_nonblocking(svm_model, X_test, y_test, 'SVM')
    all_results.append(svm_results)
    
except Exception as e:
    print(f"❌ SVM training failed: {str(e)}")
    all_results.append({
        'Model': 'SVM',
        'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1_Score': 0.0,
        'Status': f'Training Failed: {str(e)}'
    })

check_interruption()

# 3. Decision Tree
print("\n3. TRAINING DECISION TREE...")
try:
    dt_model = DecisionTreeClassifier(
        random_state=42, 
        max_depth=12, 
        min_samples_split=20
    )
    dt_model.fit(X_train, y_train)
    trained_models['Decision Tree'] = dt_model
    print("✅ Decision Tree training successful!")
    
    dt_results = evaluate_single_model_nonblocking(dt_model, X_test, y_test, 'Decision Tree')
    all_results.append(dt_results)
    
except Exception as e:
    print(f"❌ Decision Tree training failed: {str(e)}")
    all_results.append({
        'Model': 'Decision Tree',
        'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1_Score': 0.0,
        'Status': f'Training Failed: {str(e)}'
    })

check_interruption()


# FINAL COMPARISON

print("\n" + "="*80)
print("FINAL COMPARISON OF ALL THREE MODELS")
print("="*80)

comparison_df = pd.DataFrame(all_results)
print("\nModel Performance Summary:")
print(comparison_df)

save_progress(comparison_df, 'three_models_comparison.csv', "Model comparison results")

# Create comparison visualization (non-blocking)
successful_models = comparison_df[comparison_df['Status'] == 'Success']

if len(successful_models) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Three Models Performance Comparison', fontsize=18, fontweight='bold')
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        bars = ax.bar(successful_models['Model'], successful_models[metric], 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.set_title(f'{metric.replace("_", " ")} Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel(metric.replace("_", " "), fontsize=12)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{height:.3f}', ha='center', va='bottom', 
                   fontsize=11, fontweight='bold')
        
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('three_models_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()  # Close instead of show
    print("📊 Comparison chart saved: three_models_comparison.png")
    
    print("\n" + "="*50)
    print("BEST PERFORMING MODELS")
    print("="*50)
    
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1_Score']:
        if metric in successful_models.columns:
            best_idx = successful_models[metric].idxmax()
            best_model = successful_models.loc[best_idx, 'Model']
            best_score = successful_models.loc[best_idx, metric]
            print(f"🏆 Best {metric.replace('_', ' '):12}: {best_model:15} ({best_score:.4f})")

else:
    print("⚠️  No models trained successfully. Please check the error messages above.")

# Feature Importance Analysis
print("\n=== Feature Importance Analysis ===")

for model_name, model in trained_models.items():
    if model is not None and hasattr(model, 'feature_importances_'):
        print(f"\n{model_name} Feature Importance:")
        
        feature_importance = pd.DataFrame({
            'feature': all_features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Top 15 Most Important Features:")
        print(feature_importance.head(15))
        
        save_progress(feature_importance, f'{model_name.lower().replace(" ", "_")}_feature_importance.csv', 
                     f"{model_name} feature importance")
        
        # Plot feature importance (non-blocking)
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'{model_name} - Top 15 Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        filename = f'{model_name.lower().replace(" ", "_")}_feature_importance.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 Feature importance plot saved: {filename}")

# Save models
print("\n=== Saving Models ===")
for model_name, model in trained_models.items():
    if model is not None:
        try:
            filename = f'{model_name.lower().replace(" ", "_")}_model.pkl'
            joblib.dump(model, filename)
            print(f"✅ Saved {model_name} model: {filename}")
        except Exception as e:
            print(f"❌ Failed to save {model_name}: {e}")

# Final Summary
print(f"\n{'='*70}")
print("🎉 NETWORK CONGESTION PREDICTION SYSTEM COMPLETED!")
print(f"{'='*70}")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import warnings

warnings.filterwarnings('ignore')

def plot_confusion_matrix(y_test, y_pred, model_name, ax=None):
    """
    Plot confusion matrix for a single model with detailed annotations
    """
    cm = confusion_matrix(y_test, y_pred)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Congestion', 'Congestion'],
                yticklabels=['No Congestion', 'Congestion'],
                cbar_kws={'label': 'Count'},
                square=True, linewidths=0.5, ax=ax)
    
    ax.set_title(f'{model_name} - Confusion Matrix', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Actual Label', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    
    # Add percentage annotations
    if cm.sum() > 0:
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                # Count annotation (already done by annot=True)
                # Add percentage annotation
                ax.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1%})', 
                       ha='center', va='center', fontsize=10, 
                       color='darkred', fontweight='bold')
    
    return cm

def evaluate_and_plot_all_models(X_train, X_test, y_train, y_test):
    """
    Train all three models and display their confusion matrices
    """
    print("Training and evaluating all three models...")
    print("="*60)
    
    # Initialize models
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=50, max_depth=15, random_state=42, n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf', random_state=42, probability=True, C=1.0, gamma='scale'
        ),
        'Decision Tree': DecisionTreeClassifier(
            random_state=42, max_depth=12, min_samples_split=20
        )
    }
    
    # Create subplot figure for all confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Confusion Matrices Comparison - All Three Models', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    results = {}
    trained_models = {}
    
    for idx, (model_name, model) in enumerate(models.items()):
        print(f"\n{idx+1}. Training {model_name}...")
        
        try:
            # Special handling for SVM (sample if dataset is too large)
            if model_name == 'SVM' and len(X_train) > 5000:
                print(f"   Sampling 5000 points for SVM training...")
                sample_idx = np.random.choice(len(X_train), 5000, replace=False)
                X_train_sample = X_train.iloc[sample_idx] if hasattr(X_train, 'iloc') else X_train[sample_idx]
                y_train_sample = y_train.iloc[sample_idx] if hasattr(y_train, 'iloc') else y_train[sample_idx]
                model.fit(X_train_sample, y_train_sample)
            else:
                model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Plot confusion matrix
            cm = plot_confusion_matrix(y_test, y_pred, model_name, axes[idx])
            
            # Store results
            trained_models[model_name] = model
            results[model_name] = {
                'predictions': y_pred,
                'confusion_matrix': cm,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
            print(f"✅ {model_name} training successful!")
            
            # Print confusion matrix interpretation
            print(f"\n{model_name} Confusion Matrix:")
            print(f"  True Negatives:  {cm[0,0]:4d}")
            print(f"  False Positives: {cm[0,1]:4d}")
            print(f"  False Negatives: {cm[1,0]:4d}")
            print(f"  True Positives:  {cm[1,1]:4d}")
            
            # Print classification report
            print(f"\n{model_name} Classification Report:")
            print(classification_report(y_test, y_pred))
            
        except Exception as e:
            print(f"❌ {model_name} training failed: {str(e)}")
            # Create empty confusion matrix for failed model
            axes[idx].text(0.5, 0.5, f'{model_name}\nTraining Failed\n{str(e)}', 
                          ha='center', va='center', transform=axes[idx].transAxes,
                          fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            axes[idx].set_title(f'{model_name} - Training Failed', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('all_models_confusion_matrices.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("\n📊 All confusion matrices saved: all_models_confusion_matrices.png")
    
    return results, trained_models

def create_detailed_comparison_table(results):
    """
    Create a detailed comparison table of all models
    """
    print("\n" + "="*80)
    print("DETAILED MODEL COMPARISON")
    print("="*80)
    
    comparison_data = []
    
    for model_name, result in results.items():
        if 'classification_report' in result:
            report = result['classification_report']
            cm = result['confusion_matrix']
            
            # Calculate additional metrics
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            comparison_data.append({
                'Model': model_name,
                'Accuracy': report['accuracy'],
                'Precision': report['weighted avg']['precision'],
                'Recall': report['weighted avg']['recall'],
                'F1-Score': report['weighted avg']['f1-score'],
                'True Negatives': tn,
                'False Positives': fp,
                'False Negatives': fn,
                'True Positives': tp,
                'Support': report['weighted avg']['support']
            })
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.round(4))
        
        # Save comparison
        comparison_df.to_csv('models_detailed_comparison.csv', index=False)
        print("\n📊 Detailed comparison saved: models_detailed_comparison.csv")
        
        # Find best performing model for each metric
        print("\n" + "="*50)
        print("BEST PERFORMING MODELS BY METRIC")
        print("="*50)
        
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
            best_idx = comparison_df[metric].idxmax()
            best_model = comparison_df.loc[best_idx, 'Model']
            best_score = comparison_df.loc[best_idx, metric]
            print(f"🏆 Best {metric:10}: {best_model:15} ({best_score:.4f})")
        
        return comparison_df
    else:
        print("❌ No successful models to compare")
        return None

def create_metrics_comparison_plot(comparison_df):
    """
    Create a bar plot comparing all metrics across models
    """
    if comparison_df is None or len(comparison_df) == 0:
        print("No data available for metrics comparison plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Metrics Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        bars = ax.bar(comparison_df['Model'], comparison_df[metric], 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel(metric, fontsize=12)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', 
                   fontsize=11, fontweight='bold')
        
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('models_metrics_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("📊 Metrics comparison plot saved: models_metrics_comparison.png")

# Example usage function
def run_complete_evaluation(X_train, X_test, y_train, y_test):
    """
    Complete evaluation pipeline for all three models
    """
    print("🚀 Starting Complete Model Evaluation with Confusion Matrices")
    print("="*70)
    
    # Step 1: Train models and create confusion matrices
    results, trained_models = evaluate_and_plot_all_models(X_train, X_test, y_train, y_test)
    
    # Step 2: Create detailed comparison
    comparison_df = create_detailed_comparison_table(results)
    
    # Step 3: Create metrics comparison plot
    create_metrics_comparison_plot(comparison_df)
    
    print(f"\n🎉 Complete evaluation finished!")
    print(f"✅ Models evaluated: {len(results)}")
    print(f"✅ Confusion matrices created and saved")
    print(f"✅ Detailed comparison table generated")
    print(f"✅ Performance metrics visualization created")
    
    return results, trained_models, comparison_df

# If you want to run just the confusion matrix part with your existing models:
def plot_existing_models_confusion_matrices(models_dict, X_test, y_test):
    """
    Plot confusion matrices for already trained models
    """
    fig, axes = plt.subplots(1, len(models_dict), figsize=(6*len(models_dict), 6))
    if len(models_dict) == 1:
        axes = [axes]
    
    fig.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold')
    
    for idx, (model_name, model) in enumerate(models_dict.items()):
        try:
            y_pred = model.predict(X_test)
            plot_confusion_matrix(y_test, y_pred, model_name, axes[idx])
            print(f"✅ {model_name} confusion matrix created")
        except Exception as e:
            print(f"❌ Failed to create confusion matrix for {model_name}: {e}")
    
    plt.tight_layout()
    plt.savefig('existing_models_confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Confusion matrices saved: existing_models_confusion_matrices.png")

# Example of how to use with your data:
"""
# Assuming you have your preprocessed data ready:
# results, models, comparison = run_complete_evaluation(X_train, X_test, y_train, y_test)

# Or if you already have trained models:
# trained_models = {'Random Forest': rf_model, 'SVM': svm_model, 'Decision Tree': dt_model}
# plot_existing_models_confusion_matrices(trained_models, X_test, y_test)
"""
print(f"✅ Dataset processed: {len(df)} packets")
print(f"✅ Features engineered: {len(all_features)} features")
print(f"✅ Models trained: {len([m for m in trained_models.values() if m is not None])}")
print(f"✅ Evaluation completed with non-)")
