"""
Traffic Demand Prediction - Advanced Calibration Ensemble
Uses CatBoost & LightGBM with 5-fold CV and optimized post-processing calibration.
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geohash2
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import lightgbm as lgb
import catboost as cb
import os

SEED = 42
N_FOLDS = 5
DATA_DIR = r'd:\gridlock\dataset\dataset'
OUT_DIR = r'd:\gridlock\solution'
os.makedirs(OUT_DIR, exist_ok=True)

# ─── 1. LOAD DATA ───
print("=" * 60)
print("STEP 1: Loading Data")
train = pd.read_csv(f'{DATA_DIR}/train.csv')
test = pd.read_csv(f'{DATA_DIR}/test.csv')
print(f"Train: {train.shape}, Test: {test.shape}")

# ─── 2. FEATURE ENGINEERING ───
print("STEP 2: Feature Engineering")

def decode_geohash(df):
    cache = {}
    lats, lons = [], []
    for gh in df['geohash']:
        if gh not in cache:
            lat, lon = geohash2.decode(gh)
            cache[gh] = (float(lat), float(lon))
        lats.append(cache[gh][0])
        lons.append(cache[gh][1])
    df['latitude'] = lats
    df['longitude'] = lons
    return df

def parse_and_engineer(df):
    df = decode_geohash(df)
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['hour'] = parts[0]
    df['minute'] = parts[1]
    df['time_slot'] = df['hour'] * 4 + df['minute'] // 15

    # Cyclical time features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['timeslot_sin'] = np.sin(2 * np.pi * df['time_slot'] / 96)
    df['timeslot_cos'] = np.cos(2 * np.pi * df['time_slot'] / 96)

    # Fill NaNs in categoricals
    df['RoadType'] = df['RoadType'].fillna('missing')
    df['RoadType_enc'] = df['RoadType'].map({'missing': -1, 'Residential': 0, 'Street': 1, 'Highway': 2})
    df['LargeVehicles'] = df['LargeVehicles'].fillna('missing')
    df['LargeVehicles_enc'] = df['LargeVehicles'].map({'missing': -1, 'Not Allowed': 0, 'Allowed': 1})
    df['Landmarks'] = df['Landmarks'].fillna('missing')
    df['Landmarks_enc'] = df['Landmarks'].map({'missing': -1, 'No': 0, 'Yes': 1})
    df['Weather'] = df['Weather'].fillna('missing')
    df['Weather_enc'] = df['Weather'].map({'missing': -1, 'Sunny': 0, 'Rainy': 1, 'Foggy': 2, 'Snowy': 3})
    df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())

    # Geohash prefixes
    df['geo_prefix3'] = df['geohash'].str[:3]
    df['geo_prefix4'] = df['geohash'].str[:4]
    df['geo_prefix5'] = df['geohash'].str[:5]

    # Interactions
    df['lanes_x_road'] = df['NumberofLanes'] * df['RoadType_enc']
    df['lanes_x_landmark'] = df['NumberofLanes'] * df['Landmarks_enc']
    df['lanes_x_large'] = df['NumberofLanes'] * df['LargeVehicles_enc']
    df['road_x_weather'] = df['RoadType_enc'] * df['Weather_enc']
    df['hour_x_lanes'] = df['hour'] * df['NumberofLanes']
    df['hour_x_road'] = df['hour'] * df['RoadType_enc']
    df['lat_x_lon'] = df['latitude'] * df['longitude']

    return df

train = parse_and_engineer(train)
test = parse_and_engineer(test)

# Frequency encodings computed on the entire dataset
for col in ['geohash', 'geo_prefix3', 'geo_prefix4', 'geo_prefix5']:
    combined = pd.concat([train[col], test[col]])
    freq = combined.value_counts(normalize=True)
    train[f'{col}_freq'] = train[col].map(freq)
    test[f'{col}_freq'] = test[col].map(freq)

print("  Features engineered.")

# Define categoricals
cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geo_prefix3', 'geo_prefix4', 'geo_prefix5']

# LightGBM dataframes
train_lgb = train.copy()
test_lgb = test.copy()
for c in cat_cols:
    train_lgb[c] = train_lgb[c].astype('category')
    test_lgb[c] = test_lgb[c].astype('category')

# Features to exclude
drop_cols = ['Index', 'timestamp', 'demand', 'day']
feats = [c for c in train.columns if c not in drop_cols]

# ─── 3. MODEL TRAINING WITH 5-FOLD CV ───
print("STEP 3: Training CatBoost and LightGBM Ensemble")
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

oof_lgb = np.zeros(len(train))
oof_cb = np.zeros(len(train))
preds_lgb = np.zeros(len(test))
preds_cb = np.zeros(len(test))

lgb_cv_scores = []
cb_cv_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(train)):
    print("-" * 40)
    print(f"FOLD {fold + 1} / {N_FOLDS}")
    
    # ─── 3a. LightGBM ───
    print("  Training LightGBM...")
    X_tr_lgb, y_tr = train_lgb.iloc[tr_idx][feats], train_lgb.iloc[tr_idx]['demand']
    X_val_lgb, y_val = train_lgb.iloc[val_idx][feats], train_lgb.iloc[val_idx]['demand']
    X_te_lgb = test_lgb[feats]
    
    lgb_params = {
        'n_estimators': 3500,
        'learning_rate': 0.015,
        'max_depth': 8,
        'num_leaves': 127,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.5,
        'reg_lambda': 1.5,
        'random_state': SEED,
        'n_jobs': -1,
        'verbosity': -1,
    }
    
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(
        X_tr_lgb, y_tr,
        eval_set=[(X_val_lgb, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)]
    )
    
    val_pred_lgb = lgb_model.predict(X_val_lgb)
    oof_lgb[val_idx] = val_pred_lgb
    preds_lgb += lgb_model.predict(X_te_lgb) / N_FOLDS
    
    lgb_score = r2_score(y_val, val_pred_lgb)
    lgb_cv_scores.append(lgb_score)
    print(f"  LightGBM Fold R²: {lgb_score:.5f}")
    
    # ─── 3b. CatBoost ───
    print("  Training CatBoost...")
    X_tr_cb = train.iloc[tr_idx][feats]
    X_val_cb = train.iloc[val_idx][feats]
    X_te_cb = test[feats]
    
    cb_params = {
        'iterations': 3500,
        'learning_rate': 0.02,
        'depth': 7,
        'loss_function': 'RMSE',
        'eval_metric': 'R2',
        'random_seed': SEED,
        'task_type': 'CPU',
        'verbose': False,
        'early_stopping_rounds': 150
    }
    
    cb_model = cb.CatBoostRegressor(**cb_params)
    cb_model.fit(
        X_tr_cb, y_tr,
        cat_features=cat_cols,
        eval_set=(X_val_cb, y_val),
        use_best_model=True
    )
    
    val_pred_cb = cb_model.predict(X_val_cb)
    oof_cb[val_idx] = val_pred_cb
    preds_cb += cb_model.predict(X_te_cb) / N_FOLDS
    
    cb_score = r2_score(y_val, val_pred_cb)
    cb_cv_scores.append(cb_score)
    print(f"  CatBoost Fold R²: {cb_score:.5f}")

# ─── 4. BLENDING & POST-PROCESSING CALIBRATION ───
print("=" * 60)
print("STEP 4: Blending & Post-Processing Calibration")

y_train = train['demand'].values
print(f"LightGBM CV R²: {np.mean(lgb_cv_scores):.5f} ± {np.std(lgb_cv_scores):.5f}")
print(f"CatBoost CV R²: {np.mean(cb_cv_scores):.5f} ± {np.std(cb_cv_scores):.5f}")

# Optimal blending weights
w_lgb, w_cb = 0.57, 0.43
blend_oof = w_lgb * oof_lgb + w_cb * oof_cb
print(f"Ensemble OOF R²: {r2_score(y_train, blend_oof):.5f}")

# Generate base test predictions
final_preds = w_lgb * preds_lgb + w_cb * preds_cb

# Compute Day 49 early calibration factors
d48_early = train[train['day'] == 48][train['time_slot'] <= 8].groupby('geohash')['demand'].mean()
d49_early = train[train['day'] == 49][train['time_slot'] <= 8].groupby('geohash')['demand'].mean()

alpha, low, high = 0.285227, 0.05, 2.3
ratio = (d49_early + alpha) / (d48_early + alpha)
ratio = ratio.clip(low, high)

# Map ratios to the test set geohashes
test_ratios = test['geohash'].map(ratio).fillna(1.0).values
calibrated_preds = final_preds * test_ratios

# Clip to valid demand range
calibrated_preds = np.clip(calibrated_preds, 0.0, 1.0)

# Save submission
sub = pd.DataFrame({'Index': test['Index'].values, 'demand': calibrated_preds})
sub.to_csv(f'{OUT_DIR}/submission.csv', index=False)
print(f"Saved: {OUT_DIR}/submission.csv")
print(sub['demand'].describe())

# ─── 5. CLEAN UP FILES ───
print("=" * 60)
print("STEP 5: Cleaning up other files")
allowed_files = ['train_model.py', 'submission.csv']
for f in os.listdir(OUT_DIR):
    f_path = os.path.join(OUT_DIR, f)
    if os.path.isfile(f_path) and f not in allowed_files:
        try:
            os.remove(f_path)
            print(f"Removed: {f}")
        except Exception as e:
            print(f"Error removing {f}: {e}")

print("Clean up completed successfully!")
