import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geohash2
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge, RidgeCV
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import os
import gc
import json

SEED = 42
N_FOLDS = 5
ITERATIONS = 3000
DATA_DIR = r'd:\gridlock\dataset\dataset'
OUT_DIR = r'd:\gridlock\solution_ultimate'
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("Loading Data...")
train = pd.read_csv(f'{DATA_DIR}/train.csv')
test = pd.read_csv(f'{DATA_DIR}/test.csv')
print(f"Train: {train.shape}, Test: {test.shape}")

# ─── 1. FEATURE ENGINEERING ───
print("\nEngineering Spatial & Temporal Features...")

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

# Geohash decoding
train = decode_geohash(train)
test = decode_geohash(test)

# Calculate dist_from_center
mean_lat, mean_lon = train['latitude'].mean(), train['longitude'].mean()
train['dist_from_center'] = np.sqrt((train['latitude'] - mean_lat)**2 + (train['longitude'] - mean_lon)**2)
test['dist_from_center'] = np.sqrt((test['latitude'] - mean_lat)**2 + (test['longitude'] - mean_lon)**2)

# K-Means Clustering (n=20)
print("Computing Geographic Clusters...")
kmeans = KMeans(n_clusters=20, random_state=SEED, n_init=10)
train['geo_cluster'] = kmeans.fit_predict(train[['latitude', 'longitude']])
test['geo_cluster'] = kmeans.predict(test[['latitude', 'longitude']])

def engineer_features(df):
    # Time features
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['hour'] = parts[0]
    df['minute'] = parts[1]
    df['time_slot'] = df['hour'] * 4 + df['minute'] // 15
    
    # Cyclical time & Rush hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['is_rush_hour'] = (((df['hour'] >= 7) & (df['hour'] <= 9)) | 
                          ((df['hour'] >= 17) & (df['hour'] <= 19))).astype(int)
    
    # 168-slot day x hour fingerprint
    df['day_hour_fp'] = (df['day'] % 7) * 24 + df['hour']
    
    # Geohash prefixes (p1 to p6)
    for i in range(1, 7):
        df[f'geo_p{i}'] = df['geohash'].str[:i]
    
    # Categoricals
    df['RoadType'] = df['RoadType'].fillna('Residential')
    df['RoadType_enc'] = df['RoadType'].map({'Residential': 0, 'Street': 1, 'Highway': 2})
    df['LargeVehicles_enc'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_enc'] = (df['Landmarks'] == 'Yes').astype(int)
    df['Weather'] = df['Weather'].fillna('Sunny')
    df['Weather_enc'] = df['Weather'].map({'Sunny': 0, 'Rainy': 1, 'Foggy': 2, 'Snowy': 3})
    
    df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())
    
    # Domain Interactions
    df['lane_lv_ratio'] = df['NumberofLanes'] / (df['LargeVehicles_enc'] + 0.1)
    df['Road_LV'] = df['RoadType_enc'].astype(str) + "_" + df['LargeVehicles_enc'].astype(str)
    df['Road_Weather'] = df['RoadType_enc'].astype(str) + "_" + df['Weather_enc'].astype(str)
    df['gh_p4_hour'] = df['geo_p4'] + "_" + df['hour'].astype(str)
    df['road_hour'] = df['RoadType_enc'].astype(str) + "_" + df['hour'].astype(str)
    
    return df

train = engineer_features(train)
test = engineer_features(test)

# ─── 2. MOMENTUM FEATURE (lag_gh_hour) ───
print("Computing Momentum lag_gh_hour from Freshest Data...")
max_train_day = train['day'].max()
freshest_train = train[train['day'] == max_train_day].groupby(['geohash', 'hour'])['demand'].mean().reset_index()
freshest_train.rename(columns={'demand': 'lag_gh_hour'}, inplace=True)

train = train.merge(freshest_train, on=['geohash', 'hour'], how='left')
test = test.merge(freshest_train, on=['geohash', 'hour'], how='left')
# Fill missing lags with global mean
train['lag_gh_hour'] = train['lag_gh_hour'].fillna(train['demand'].mean())
test['lag_gh_hour'] = test['lag_gh_hour'].fillna(train['demand'].mean())

# ─── 3. LEAK-FREE OOF TARGET ENCODING ───
print("Applying Deep Leak-Free OOF Target Encoding...")
global_mean = train['demand'].mean()
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

target_cols = [
    'geohash', 'geo_p1', 'geo_p2', 'geo_p3', 'geo_p4', 'geo_p5', 'geo_p6',
    'geo_cluster', 'time_slot', 'day_hour_fp', 'Road_LV', 'Road_Weather',
    'gh_p4_hour', 'road_hour'
]

for col in target_cols:
    train[f'{col}_te'] = global_mean
    for tr_idx, val_idx in kf.split(train):
        means = train.iloc[tr_idx].groupby(col)['demand'].mean()
        train.iloc[val_idx, train.columns.get_loc(f'{col}_te')] = \
            train.iloc[val_idx][col].map(means).fillna(global_mean).values
    full_means = train.groupby(col)['demand'].mean()
    test[f'{col}_te'] = test[col].map(full_means).fillna(global_mean)

# Select features
drop_cols = ['Index', 'geohash', 'timestamp', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 
             'Road_LV', 'Road_Weather', 'gh_p4_hour', 'road_hour', 'demand']
for i in range(1, 7): drop_cols.append(f'geo_p{i}')

features = [c for c in train.columns if c not in drop_cols and train[c].dtype != 'object']

X = np.nan_to_num(train[features].values.astype(np.float32))
y = train['demand'].values.astype(np.float32)
X_test = np.nan_to_num(test[features].values.astype(np.float32))

print(f"Total features utilized: {len(features)}")
del train, test
gc.collect()

# ─── 4. TRI-MODEL TRAINING ───
print("\nTraining Advanced Ensemble (LGBM, CatBoost, XGBoost)...")

oof_lgb = np.zeros(len(X))
test_lgb = np.zeros(len(X_test))
oof_cb = np.zeros(len(X))
test_cb = np.zeros(len(X_test))
oof_xgb = np.zeros(len(X))
test_xgb = np.zeros(len(X_test))

# Lightweight hyperparams to fit 3 models rapidly with deep trees
lgb_params = {'n_estimators': ITERATIONS, 'learning_rate': 0.02, 'max_depth': 8, 'num_leaves': 63, 'n_jobs': 2, 'random_state': SEED, 'verbosity': -1}
cb_params = {'iterations': ITERATIONS, 'learning_rate': 0.03, 'depth': 8, 'random_seed': SEED, 'verbose': 0}
xgb_params = {'n_estimators': 2000, 'learning_rate': 0.03, 'max_depth': 7, 'tree_method': 'hist', 'n_jobs': 2, 'random_state': SEED}

for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
    print(f"\nFold {fold+1}/{N_FOLDS}")
    
    # LightGBM
    print("  -> LightGBM...")
    m_lgb = lgb.LGBMRegressor(**lgb_params)
    m_lgb.fit(X[tr_idx], y[tr_idx], eval_set=[(X[val_idx], y[val_idx])], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[val_idx] = m_lgb.predict(X[val_idx])
    test_lgb += m_lgb.predict(X_test) / N_FOLDS
    print(f"     LGB R²: {r2_score(y[val_idx], oof_lgb[val_idx]):.6f}")

    # CatBoost
    print("  -> CatBoost...")
    m_cb = cb.CatBoostRegressor(**cb_params)
    m_cb.fit(X[tr_idx], y[tr_idx], eval_set=(X[val_idx], y[val_idx]), early_stopping_rounds=50, verbose=0)
    oof_cb[val_idx] = m_cb.predict(X[val_idx])
    test_cb += m_cb.predict(X_test) / N_FOLDS
    print(f"     CB R²:  {r2_score(y[val_idx], oof_cb[val_idx]):.6f}")

    # XGBoost
    print("  -> XGBoost...")
    m_xgb = xgb.XGBRegressor(**xgb_params)
    m_xgb.fit(X[tr_idx], y[tr_idx], eval_set=[(X[val_idx], y[val_idx])], verbose=False)
    oof_xgb[val_idx] = m_xgb.predict(X[val_idx])
    test_xgb += m_xgb.predict(X_test) / N_FOLDS
    print(f"     XGB R²: {r2_score(y[val_idx], oof_xgb[val_idx]):.6f}")

    del m_lgb, m_cb, m_xgb
    gc.collect()

print(f"\nFinal LGB OOF R²: {r2_score(y, oof_lgb):.6f}")
print(f"Final CB OOF R²:  {r2_score(y, oof_cb):.6f}")
print(f"Final XGB OOF R²: {r2_score(y, oof_xgb):.6f}")

# ─── 5. STACKING & BLENDING ───
print("\nExecuting Ridge Meta-Learner Stack & 60/40 Blending...")
blend_60_40_oof = 0.6 * oof_lgb + 0.4 * oof_cb
blend_60_40_test = 0.6 * test_lgb + 0.4 * test_cb
print(f">>> 60% LGB / 40% CB Blend R²: {r2_score(y, blend_60_40_oof):.6f}")

oof_mat = np.column_stack([oof_lgb, oof_cb, oof_xgb])
test_mat = np.column_stack([test_lgb, test_cb, test_xgb])

stack_oof = np.zeros(len(X))
stack_test = np.zeros(len(X_test))
for tr_idx, val_idx in kf.split(X):
    meta = RidgeCV(alphas=[0.01, 0.1, 1, 10])
    meta.fit(oof_mat[tr_idx], y[tr_idx])
    stack_oof[val_idx] = meta.predict(oof_mat[val_idx])
    stack_test += meta.predict(test_mat) / N_FOLDS

stack_r2 = r2_score(y, stack_oof)
print(f">>> Ridge Meta-Learner Stack R²: {stack_r2:.6f}")

# ─── 6. OUTPUT ───
final_preds = np.clip(stack_test if stack_r2 > r2_score(y, blend_60_40_oof) else blend_60_40_test, 0, 1)

sub = pd.read_csv(f'{DATA_DIR}/test.csv')[['Index']]
sub['demand'] = final_preds
sub.to_csv(f'{OUT_DIR}/submission.csv', index=False)
print(f"Saved optimal submission to {OUT_DIR}/submission.csv")

# Save as notebook
import nbformat as nbf
nb = nbf.v4.new_notebook()
with open(__file__) as f: code = f.read()
nb['cells'] = [
    nbf.v4.new_markdown_cell("# Ultimate Advanced Approach\nIncorporates K-Means, Momentum Lags, and massive 12-group OOF Target Encoding. Stacked via Ridge."),
    nbf.v4.new_code_cell(code)
]
nbf.write(nb, f'{OUT_DIR}/Ultimate_Approach.ipynb')
