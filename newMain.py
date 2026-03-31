"""
CONFIGURATION SCRIPT - Energy Prediction
This script helps you set up the correct dataset path and run the prediction
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    print("✓ XGBoost is available")
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠ XGBoost not available. Install with: pip install xgboost")

np.random.seed(42)

# ==================== CONFIGURATION ====================
print("\n" + "="*70)
print("SMART HOME ENERGY PREDICTION - CONFIGURATION")
print("="*70)

# STEP 1: SET YOUR DATASET PATH HERE
# Examples:
# DATASET_PATH = 'smart_home_data.csv'
# DATASET_PATH = 'D:/data science/Feb/2026-02-ARTC-CFI-013/smart_home_data.csv'
# DATASET_PATH = r'C:\Users\ADMIN\Documents\energy_data.csv'

DATASET_PATH = 'smart_home_energy_usage_dataset.csv'  # <<< CHANGE THIS TO YOUR ACTUAL FILE PATH

# Check if file exists
if not os.path.exists(DATASET_PATH):
    print(f"\n❌ ERROR: Dataset file not found!")
    print(f"   Looking for: {DATASET_PATH}")
    print(f"\nPlease update the DATASET_PATH variable in this script to point to your dataset.")
    print(f"\nCurrent directory contents:")
    for file in os.listdir('.'):
        if file.endswith('.csv'):
            print(f"   - {file}")
    
    # Try to find CSV files automatically
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    if csv_files:
        print(f"\n💡 Found CSV files in current directory:")
        for i, file in enumerate(csv_files, 1):
            print(f"   {i}. {file}")
        print(f"\nUpdate DATASET_PATH to one of these files and run again.")
    
    exit(1)

print(f"✓ Dataset file found: {DATASET_PATH}")

# ==================== DATA LOADING ====================
print("\n[1/5] Loading and Preparing Data...")
df = pd.read_csv(DATASET_PATH)
print(f"✓ Dataset loaded successfully!")
print(f"  Total records: {len(df):,}")
print(f"  Columns: {list(df.columns)}")

# Validate required columns
required_columns = [
    'timestamp', 'home_id', 'energy_consumption_kWh',
    'temperature_setting_C', 'occupancy_status', 'appliance',
    'usage_duration_minutes', 'season', 'day_of_week', 'holiday'
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"\n❌ ERROR: Missing required columns: {missing_columns}")
    print(f"   Available columns: {list(df.columns)}")
    exit(1)

print("✓ All required columns present")

# Sample 20,000 records
SAMPLE_SIZE = 20000
if len(df) < SAMPLE_SIZE:
    print(f"\n⚠ Warning: Dataset has only {len(df):,} records (less than {SAMPLE_SIZE:,})")
    print(f"  Using all available data...")
    df_sample = df.copy()
else:
    df_sample = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
    print(f"✓ Sampled {SAMPLE_SIZE:,} records from dataset")

# ==================== FEATURE ENGINEERING ====================
print("\n[2/5] Advanced Feature Engineering...")

# Convert timestamp to datetime
df_sample['timestamp'] = pd.to_datetime(df_sample['timestamp'])

# Temporal features
df_sample['hour'] = df_sample['timestamp'].dt.hour
df_sample['day'] = df_sample['timestamp'].dt.day
df_sample['month'] = df_sample['timestamp'].dt.month
df_sample['day_of_year'] = df_sample['timestamp'].dt.dayofyear
df_sample['week_of_year'] = df_sample['timestamp'].dt.isocalendar().week
df_sample['is_weekend'] = df_sample['timestamp'].dt.dayofweek.isin([5, 6]).astype(int)
df_sample['quarter'] = df_sample['timestamp'].dt.quarter

# Cyclic encoding
df_sample['hour_sin'] = np.sin(2 * np.pi * df_sample['hour'] / 24)
df_sample['hour_cos'] = np.cos(2 * np.pi * df_sample['hour'] / 24)
df_sample['month_sin'] = np.sin(2 * np.pi * df_sample['month'] / 12)
df_sample['month_cos'] = np.cos(2 * np.pi * df_sample['month'] / 12)
df_sample['day_sin'] = np.sin(2 * np.pi * df_sample['day'] / 31)
df_sample['day_cos'] = np.cos(2 * np.pi * df_sample['day'] / 31)

# Label encoding
le_occupancy = LabelEncoder()
le_appliance = LabelEncoder()
le_season = LabelEncoder()
le_day = LabelEncoder()

df_sample['occupancy_encoded'] = le_occupancy.fit_transform(df_sample['occupancy_status'])
df_sample['appliance_encoded'] = le_appliance.fit_transform(df_sample['appliance'])
df_sample['season_encoded'] = le_season.fit_transform(df_sample['season'])
df_sample['day_encoded'] = le_day.fit_transform(df_sample['day_of_week'])

# Interaction features
df_sample['temp_occupancy'] = df_sample['temperature_setting_C'] * df_sample['occupancy_encoded']
df_sample['usage_appliance'] = df_sample['usage_duration_minutes'] * df_sample['appliance_encoded']
df_sample['temp_usage'] = df_sample['temperature_setting_C'] * df_sample['usage_duration_minutes']
df_sample['appliance_occupancy'] = df_sample['appliance_encoded'] * df_sample['occupancy_encoded']
df_sample['hour_appliance'] = df_sample['hour'] * df_sample['appliance_encoded']
df_sample['temp_hour'] = df_sample['temperature_setting_C'] * df_sample['hour']
df_sample['season_temp'] = df_sample['season_encoded'] * df_sample['temperature_setting_C']
df_sample['weekend_hour'] = df_sample['is_weekend'] * df_sample['hour']

# Polynomial features
df_sample['temp_squared'] = df_sample['temperature_setting_C'] ** 2
df_sample['usage_squared'] = df_sample['usage_duration_minutes'] ** 2
df_sample['temp_cubed'] = df_sample['temperature_setting_C'] ** 3
df_sample['usage_cubed'] = df_sample['usage_duration_minutes'] ** 3

# Statistical aggregations
# By home_id
home_stats = df_sample.groupby('home_id')['energy_consumption_kWh'].agg([
    ('home_avg_energy', 'mean'),
    ('home_std_energy', 'std'),
    ('home_max_energy', 'max'),
    ('home_min_energy', 'min'),
    ('home_median_energy', 'median')
]).reset_index()
df_sample = df_sample.merge(home_stats, on='home_id', how='left')
df_sample['home_std_energy'] = df_sample['home_std_energy'].fillna(0)

# By appliance
appliance_stats = df_sample.groupby('appliance_encoded')['energy_consumption_kWh'].agg([
    ('appliance_avg_energy', 'mean'),
    ('appliance_std_energy', 'std'),
    ('appliance_max_energy', 'max')
]).reset_index()
df_sample = df_sample.merge(appliance_stats, on='appliance_encoded', how='left')
df_sample['appliance_std_energy'] = df_sample['appliance_std_energy'].fillna(0)

# By hour
hour_stats = df_sample.groupby('hour')['energy_consumption_kWh'].agg([
    ('hour_avg_energy', 'mean'),
    ('hour_std_energy', 'std')
]).reset_index()
df_sample = df_sample.merge(hour_stats, on='hour', how='left')
df_sample['hour_std_energy'] = df_sample['hour_std_energy'].fillna(0)

# By season
season_stats = df_sample.groupby('season_encoded')['energy_consumption_kWh'].agg([
    ('season_avg_energy', 'mean')
]).reset_index()
df_sample = df_sample.merge(season_stats, on='season_encoded', how='left')

# Complex interactions
df_sample['temp_deviation'] = df_sample['temperature_setting_C'] - 20

print(f"✓ Total features created: {df_sample.shape[1]}")

# ==================== FEATURE SELECTION ====================
feature_cols = [
    # Original features
    'home_id', 'temperature_setting_C', 'occupancy_encoded', 
    'appliance_encoded', 'usage_duration_minutes', 'season_encoded',
    'day_encoded', 'holiday',
    
    # Temporal features
    'hour', 'day', 'month', 'day_of_year', 'week_of_year', 'is_weekend', 'quarter',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
    
    # Interaction features
    'temp_occupancy', 'usage_appliance', 'temp_usage', 
    'appliance_occupancy', 'hour_appliance', 'temp_hour',
    'season_temp', 'weekend_hour',
    
    # Polynomial features
    'temp_squared', 'usage_squared', 'temp_cubed', 'usage_cubed',
    
    # Aggregated features
    'home_avg_energy', 'home_std_energy', 'home_max_energy', 'home_min_energy', 'home_median_energy',
    'appliance_avg_energy', 'appliance_std_energy', 'appliance_max_energy',
    'hour_avg_energy', 'hour_std_energy',
    'season_avg_energy',
    
    # Complex features
    'temp_deviation'
]

X = df_sample[feature_cols]
y = df_sample['energy_consumption_kWh']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"✓ Training: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,} | Features: {len(feature_cols)}")

# ==================== MODEL TRAINING ====================
print("\n[3/5] Training Multiple Models...")

models_performance = []

# Model 1: Random Forest
print("\n  → Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=1000,
    max_depth=35,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
models_performance.append(('Random Forest', r2_rf, mae_rf, rmse_rf, rf_model, y_pred_rf))
print(f"     MAE: {mae_rf:.4f} | RMSE: {rmse_rf:.4f} | R²: {r2_rf:.4f}")

# Model 2: Gradient Boosting
print("\n  → Gradient Boosting...")
gb_model = GradientBoostingRegressor(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=0.8,
    random_state=42
)
gb_model.fit(X_train, y_train)
y_pred_gb = gb_model.predict(X_test)
r2_gb = r2_score(y_test, y_pred_gb)
mae_gb = mean_absolute_error(y_test, y_pred_gb)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
models_performance.append(('Gradient Boosting', r2_gb, mae_gb, rmse_gb, gb_model, y_pred_gb))
print(f"     MAE: {mae_gb:.4f} | RMSE: {rmse_gb:.4f} | R²: {r2_gb:.4f}")

# Model 3: XGBoost (if available)
if XGBOOST_AVAILABLE:
    print("\n  → XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=10,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    models_performance.append(('XGBoost', r2_xgb, mae_xgb, rmse_xgb, xgb_model, y_pred_xgb))
    print(f"     MAE: {mae_xgb:.4f} | RMSE: {rmse_xgb:.4f} | R²: {r2_xgb:.4f}")

# ==================== ENSEMBLE STACKING ====================
print("\n[4/5] Creating Stacking Ensemble...")

# Create base estimators
estimators = [
    ('rf', RandomForestRegressor(n_estimators=500, max_depth=30, random_state=42, n_jobs=-1)),
    ('gb', GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=8, random_state=42))
]

if XGBOOST_AVAILABLE:
    estimators.append(('xgb', xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=8, random_state=42)))

# Stack with Ridge meta-learner
stacking_model = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    n_jobs=-1
)

print("  → Training stacking ensemble...")
stacking_model.fit(X_train, y_train)
y_pred_stack = stacking_model.predict(X_test)
r2_stack = r2_score(y_test, y_pred_stack)
mae_stack = mean_absolute_error(y_test, y_pred_stack)
rmse_stack = np.sqrt(mean_squared_error(y_test, y_pred_stack))
models_performance.append(('Stacking Ensemble', r2_stack, mae_stack, rmse_stack, stacking_model, y_pred_stack))
print(f"     MAE: {mae_stack:.4f} | RMSE: {rmse_stack:.4f} | R²: {r2_stack:.4f}")

# ==================== SELECT BEST MODEL ====================
print("\n[5/5] Selecting Best Model...")

models_performance.sort(key=lambda x: x[1], reverse=True)

print("\nModel Performance Ranking:")
print("-" * 70)
for i, (name, r2, mae, rmse, _, _) in enumerate(models_performance, 1):
    status = "✓✓✓" if r2 >= 0.97 else "   "
    print(f"{status} {i}. {name:25s} : R²={r2:.6f} | MAE={mae:.4f} | RMSE={rmse:.4f}")
print("-" * 70)

best_model_name, best_r2, best_mae, best_rmse, best_model, best_pred = models_performance[0]

# ==================== FINAL RESULTS ====================
print("\n" + "="*70)
print("FINAL RESULTS - BEST MODEL")
print("="*70)
print(f"Model Name        : {best_model_name}")
print(f"Training Samples  : {X_train.shape[0]:,}")
print(f"Test Samples      : {X_test.shape[0]:,}")
print(f"Number of Features: {len(feature_cols)}")
print("-"*70)
print(f"MAE  (Mean Absolute Error)           : {best_mae:.4f} kWh")
print(f"RMSE (Root Mean Square Error)        : {best_rmse:.4f} kWh")
print(f"R²   (Coefficient of Determination)  : {best_r2:.6f}")
print("-"*70)

if best_r2 >= 0.97:
    print("✓✓✓ TARGET ACHIEVED: R² ≥ 0.97 ✓✓✓")
    print(f"Exceeds target by: {(best_r2 - 0.97)*100:.2f}%")
else:
    print(f"Current R²: {best_r2:.6f}")
    print(f"Gap to target: {(0.97 - best_r2)*100:.2f}%")
    print("\nSuggestions:")
    print("  • Increase sample size to 30,000-50,000")
    print("  • Check data quality and outliers")
    print("  • Add more domain-specific features")

print("="*70)

# ==================== SAVE RESULTS ====================
print("\nSaving Results...")

# Create output directory if it doesn't exist
os.makedirs('output_results', exist_ok=True)

# Save predictions
results_df = pd.DataFrame({
    'Actual_Energy_kWh': y_test.values,
    'Predicted_Energy_kWh': best_pred,
    'Error': y_test.values - best_pred,
    'Absolute_Error': np.abs(y_test.values - best_pred),
    'Percentage_Error': np.abs((y_test.values - best_pred) / (y_test.values + 1e-6)) * 100
})
results_df.to_csv('output_results/prediction_results.csv', index=False)
print("✓ Predictions saved to: output_results/prediction_results.csv")

# Save model comparison
comparison_df = pd.DataFrame([
    {'Model': name, 'R2_Score': r2, 'MAE': mae, 'RMSE': rmse} 
    for name, r2, mae, rmse, _, _ in models_performance
])
comparison_df.to_csv('output_results/model_comparison.csv', index=False)
print("✓ Model comparison saved to: output_results/model_comparison.csv")

# Save feature importance
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    feature_importance.to_csv('output_results/feature_importance.csv', index=False)
    print("✓ Feature importance saved to: output_results/feature_importance.csv")
    
    print("\nTop 10 Most Important Features:")
    print("-" * 50)
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['Feature']:30s} : {row['Importance']:.4f}")

print("\n" + "="*70)
print("SCRIPT COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\n✓ All results saved in 'output_results/' folder")