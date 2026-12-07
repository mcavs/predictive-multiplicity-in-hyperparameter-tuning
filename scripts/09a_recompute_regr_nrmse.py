# NRMSE-based regression summary (default NRMSE, tunability) for all learners.
# Recovered from the original analysis session (13 Nov 2026).
import glob, os, re
import pandas as pd
import numpy as np
RES = os.environ.get('PM_RESULTS_DIR', '../data/results')
INTER = os.environ.get('PM_INTER_DIR', '../intermediate')
os.makedirs(INTER, exist_ok=True)

# Map all dataset y_range
metadata_ranges = {}
for f in glob.glob(f'{RES}/*/*regr*.csv'):
    bn = os.path.basename(f)
    m = re.search(r'regr_([0-9]+)', bn)
    if not m: continue
    ds_id = m.group(1)
    if ds_id in metadata_ranges: continue
    try:
        df = pd.read_csv(f, nrows=5)
        if 'fold1_truth' in df.columns and pd.notna(df.iloc[0]['fold1_truth']):
            t_vals = np.array([float(x) for x in str(df.iloc[0]['fold1_truth']).split(';') if x.strip()])
            if len(t_vals) > 0:
                rng = float(np.max(t_vals) - np.min(t_vals))
                if rng > 0:
                    metadata_ranges[ds_id] = rng
    except Exception:
        continue

print(f"Total regression datasets with valid y_range: {len(metadata_ranges)}")

df_r = pd.read_csv(f'{RES}/summary_metrics/regr_model_discrepancy_clean.csv')
df_r['y_range'] = df_r['dataset_id'].astype(str).map(metadata_ranges)

# Fallback for remaining if any
for idx, row in df_r[df_r['y_range'].isna()].iterrows():
    ds_id = str(row['dataset_id'])
    # try searching other files with ds_id
    f_match = glob.glob(f'{RES}/*/*regr_{ds_id}*.csv')
    for fm in f_match:
        try:
            df_m = pd.read_csv(fm, nrows=5)
            if 'fold1_truth' in df_m.columns and pd.notna(df_m.iloc[0]['fold1_truth']):
                t_vals = np.array([float(x) for x in str(df_m.iloc[0]['fold1_truth']).split(';') if x.strip()])
                rng = float(np.max(t_vals) - np.min(t_vals))
                if rng > 0:
                    metadata_ranges[ds_id] = rng
                    break
        except Exception:
            pass

df_r['y_range'] = df_r['dataset_id'].astype(str).map(metadata_ranges)
# If still missing, fill with 1.0 (already normalized data)
df_r['y_range'] = df_r['y_range'].fillna(1.0)

df_r['default_nrmse'] = df_r['default_rmse'] / df_r['y_range']
df_r['best_nrmse'] = df_r['best_rmse'] / df_r['y_range']
df_r['tunability_nrmse'] = (df_r['default_nrmse'] - df_r['best_nrmse']).clip(lower=0)

df_r.to_csv(os.path.join(INTER, 'regr_model_discrepancy_nrmse.csv'), index=False)

summary = df_r.groupby('learner').agg(
    def_nrmse_mean=('default_nrmse', 'mean'),
    def_nrmse_sd=('default_nrmse', 'std'),
    tun_nrmse_mean=('tunability_nrmse', 'mean'),
    tun_nrmse_sd=('tunability_nrmse', 'std'),
    mult_mean=('multiplicity_clamped', 'mean'),
    mult_sd=('multiplicity_clamped', 'std')
).reset_index()

print(summary.to_string())
