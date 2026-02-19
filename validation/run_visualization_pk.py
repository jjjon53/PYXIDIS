# %% [markdown]
# # PKSmart Model Validation Visualization
# 
# Visualize performance of PK (pharmacokinetics), LD50 (acute toxicity), and Tox21 (environmental toxicity) models.
# - **Internal Validation**: Train/Test Split (80/20) on training data
# - **External Validation** (PK only): `External_test_315.csv` (315 new compounds)

# %%
import os, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-GUI backend
import seaborn as sns
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, roc_curve, confusion_matrix, accuracy_score, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import joblib

# Project root setup
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Style settings
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
sns.set_style("whitegrid")

SPECIES = ["rat", "dog", "monkey"]
ANIMAL_PARAMS = ["CL_mL_min_kg", "VDss_L_kg", "fup"]
HUMAN_PARAMS = ["human_CL_mL_min_kg", "human_VDss_L_kg", "human_fup", "human_mrt", "human_thalf"]
HUMAN_LABELS = {
    "human_CL_mL_min_kg": "CL (mL/min/kg)",
    "human_VDss_L_kg": "VDss (L/kg)",
    "human_fup": "fup",
    "human_mrt": "MRT (h)",
    "human_thalf": "t½ (h)"
}

TOX21_TASKS = [
    'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
    'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
]

print("Setup complete ✅")

# %% [markdown]
# ---
# ## 1. PK Model — Internal Validation (Train/Test Split)
# 
# Evaluate model reproducibility using 80/20 split on training data (1,283 compounds)

# %%
print("=" * 60)
print("1. PK Model - Internal Validation")
print("=" * 60)

# Load existing prediction results
pk_pred_path = os.path.join(RESULTS_DIR, "pk_predictions.csv")

if os.path.exists(pk_pred_path):
    pk_preds = pd.read_csv(pk_pred_path)
    print(f"Loaded {len(pk_preds)} PK predictions from cache")
else:
    print("pk_predictions.csv not found - generating...")
    from pyxidis.features import generate_features
    
    df = pd.read_csv(os.path.join(DATA_DIR, "Human_PK_data.csv"))
    df = df.dropna(subset=['smiles_r'])
    df['smiles_r'] = df['smiles_r'].astype(str)
    
    # Sampling (for speed)
    if len(df) > 500:
        df = df.sample(n=500, random_state=42).reset_index(drop=True)
    
    features_df = generate_features(df['smiles_r'].tolist())
    features_df.columns = features_df.columns.astype(str)
    df = df.iloc[:len(features_df)].reset_index(drop=True)
    
    X_numeric = features_df.select_dtypes(include=[np.number])
    
    # Animal predictions
    animal_preds = pd.DataFrame()
    for sp in SPECIES:
        for pa in ANIMAL_PARAMS:
            mn = f"{sp}_{pa}"
            mp = os.path.join(MODEL_DIR, f"{mn}_model.joblib")
            ip = os.path.join(MODEL_DIR, f"{mn}_imputer.joblib")
            if os.path.exists(mp):
                model = joblib.load(mp)
                imp = joblib.load(ip)
                animal_preds[mn] = model.predict(imp.transform(X_numeric))
    
    X_combined = pd.concat([X_numeric, animal_preds], axis=1)
    
    pk_preds_list = []
    for target in HUMAN_PARAMS:
        mp = os.path.join(MODEL_DIR, f"{target}_model.joblib")
        ip = os.path.join(MODEL_DIR, f"{target}_imputer.joblib")
        if not os.path.exists(mp) or target not in df.columns: continue
        
        model = joblib.load(mp)
        imputer = joblib.load(ip)
        
        valid_mask = df[target].notna() & (df[target] > 0 if 'fup' not in target else True)
        X = X_combined[valid_mask].values
        y = df[target][valid_mask].values
        is_log = 'fup' not in target
        if is_log: y = np.log10(y + 1e-10)
        
        X = imputer.transform(X)
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred = model.predict(X_test)
        
        for t, p in zip(y_test, y_pred):
            pk_preds_list.append({'model': target, 'y_true': t, 'y_pred': p, 'log_transformed': is_log})
    
    pk_preds = pd.DataFrame(pk_preds_list)
    pk_preds.to_csv(pk_pred_path, index=False)
    print(f"Generated {len(pk_preds)} predictions")

# %% [markdown]
# ### 1-1. Predicted vs Actual Scatter Plot (Internal Validation)

# %%
fig, axes = plt.subplots(1, 5, figsize=(22, 4))

for i, target in enumerate(HUMAN_PARAMS):
    ax = axes[i]
    subset = pk_preds[pk_preds['model'] == target]
    
    if len(subset) == 0:
        ax.set_title(f"{HUMAN_LABELS.get(target, target)}\n(No data)")
        continue
    
    y_true = subset['y_true'].values
    y_pred = subset['y_pred'].values
    
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='#2196F3', edgecolors='white', linewidths=0.3)
    
    # Diagonal (perfect prediction)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1, label='Perfect')
    
    # 2-fold boundary lines
    if subset['log_transformed'].iloc[0]:
        offset = np.log10(2)
        ax.plot(lims, [l + offset for l in lims], 'r:', alpha=0.3, linewidth=0.8)
        ax.plot(lims, [l - offset for l in lims], 'r:', alpha=0.3, linewidth=0.8, label='2-fold')
    
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual (log scale)" if subset['log_transformed'].iloc[0] else "Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{HUMAN_LABELS.get(target, target)}\nR²={r2:.3f}, RMSE={rmse:.3f}")
    ax.set_aspect('equal')
    ax.legend(fontsize=7, loc='lower right')

fig.suptitle("PK Internal Validation - Predicted vs Actual", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pk_internal_scatter.png"), bbox_inches='tight', dpi=150)
plt.show()
print("✅ 저장: figures/pk_internal_scatter.png")

# %% [markdown]
# ### 1-2. Fold Error Distribution (Internal Validation)

# %%
fig, axes = plt.subplots(1, 5, figsize=(22, 4))

for i, target in enumerate(HUMAN_PARAMS):
    ax = axes[i]
    subset = pk_preds[pk_preds['model'] == target]
    if len(subset) == 0: continue
    
    y_true = subset['y_true'].values
    y_pred = subset['y_pred'].values
    is_log = subset['log_transformed'].iloc[0]
    
    if is_log:
        fold_errors = 10 ** np.abs(y_pred - y_true)
    else:
        fold_errors = np.maximum(y_pred / (y_true + 1e-10), y_true / (y_pred + 1e-10))
    
    # 2-fold, 3-fold 비율
    pct_2fold = np.mean(fold_errors <= 2) * 100
    pct_3fold = np.mean(fold_errors <= 3) * 100
    
    ax.hist(fold_errors, bins=30, color='#4CAF50', alpha=0.7, edgecolor='white')
    ax.axvline(x=2, color='orange', linestyle='--', linewidth=1.5, label=f'2-fold ({pct_2fold:.0f}%)')
    ax.axvline(x=3, color='red', linestyle='--', linewidth=1.5, label=f'3-fold ({pct_3fold:.0f}%)')
    
    ax.set_xlabel("Fold Error")
    ax.set_ylabel("Count")
    ax.set_title(f"{HUMAN_LABELS.get(target, target)}")
    ax.legend(fontsize=7)
    ax.set_xlim(0, min(fold_errors.max(), 10))

fig.suptitle("PK Internal Validation - Fold Error Distribution", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pk_internal_fold_error.png"), bbox_inches='tight', dpi=150)
plt.show()
print("✅ 저장: figures/pk_internal_fold_error.png")

# %% [markdown]
# ---
# ## 2. PK Model — External Validation (External Test Set, 315 compounds)
# 
# Validation using 315 new compounds not seen during training (FDA 2021-2022 approved drugs, etc.)

# %%
print("=" * 60)
print("2. PK Model - External Validation (315 compounds)")
print("=" * 60)

external_path = os.path.join(DATA_DIR, "External_test_315.csv")

if not os.path.exists(external_path):
    print("External_test_315.csv not found!")
else:
    from pyxidis.features import generate_features
    
    ext_df = pd.read_csv(external_path)
    ext_df = ext_df.dropna(subset=['smiles_r'])
    ext_df['smiles_r'] = ext_df['smiles_r'].astype(str)
    print(f"Loaded {len(ext_df)} external test compounds")
    
    # Feature generation
    print("Generating features for external test set...")
    ext_features = generate_features(ext_df['smiles_r'].tolist())
    
    if ext_features is not None:
        ext_features.columns = ext_features.columns.astype(str)
        ext_df = ext_df.iloc[:len(ext_features)].reset_index(drop=True)
        ext_features = ext_features.reset_index(drop=True)
        
        X_ext_numeric = ext_features.select_dtypes(include=[np.number])
        
        # Animal predictions
        animal_preds_ext = pd.DataFrame()
        for sp in SPECIES:
            for pa in ANIMAL_PARAMS:
                mn = f"{sp}_{pa}"
                mp = os.path.join(MODEL_DIR, f"{mn}_model.joblib")
                ip = os.path.join(MODEL_DIR, f"{mn}_imputer.joblib")
                if os.path.exists(mp):
                    model = joblib.load(mp)
                    imp = joblib.load(ip)
                    animal_preds_ext[mn] = model.predict(imp.transform(X_ext_numeric))
        
        X_ext_combined = pd.concat([X_ext_numeric, animal_preds_ext], axis=1)
        
        # External validation results
        ext_results = []
        ext_predictions = []
        
        for target in HUMAN_PARAMS:
            mp = os.path.join(MODEL_DIR, f"{target}_model.joblib")
            ip = os.path.join(MODEL_DIR, f"{target}_imputer.joblib")
            if not os.path.exists(mp) or target not in ext_df.columns: continue
            
            model = joblib.load(mp)
            imputer = joblib.load(ip)
            
            valid_mask = ext_df[target].notna() & (ext_df[target] > 0 if 'fup' not in target else True)
            if valid_mask.sum() < 5:
                print(f"  {target}: insufficient external data ({valid_mask.sum()} samples), skipping")
                continue
            
            X = X_ext_combined[valid_mask].values
            y = ext_df[target][valid_mask].values
            is_log = 'fup' not in target
            if is_log: y = np.log10(y + 1e-10)
            
            X = imputer.transform(X)
            y_pred = model.predict(X)
            
            r2 = r2_score(y, y_pred)
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            
            if is_log:
                fold_errors = 10 ** np.abs(y_pred - y)
            else:
                fold_errors = np.maximum(y_pred / (y + 1e-10), y / (y_pred + 1e-10))
            
            pct_2 = np.mean(fold_errors <= 2) * 100
            pct_3 = np.mean(fold_errors <= 3) * 100
            gmfe_val = 10 ** np.mean(np.abs(y_pred - y)) if is_log else np.nan
            
            ext_results.append({
                'param': target, 'N': len(y), 'R2': r2, 'RMSE': rmse,
                'GMFE': gmfe_val, '2-Fold%': pct_2, '3-Fold%': pct_3
            })
            
            for t, p in zip(y, y_pred):
                ext_predictions.append({'model': target, 'y_true': t, 'y_pred': p, 'log_transformed': is_log})
            
            print(f"  {HUMAN_LABELS.get(target, target)}: N={len(y)}, R²={r2:.3f}, GMFE={gmfe_val:.2f}, 2-Fold={pct_2:.1f}%")
        
        ext_preds_df = pd.DataFrame(ext_predictions)
        ext_results_df = pd.DataFrame(ext_results)
        
        # Save results
        ext_results_df.to_csv(os.path.join(RESULTS_DIR, "pk_external_validation_results.csv"), index=False)
        ext_preds_df.to_csv(os.path.join(RESULTS_DIR, "pk_external_predictions.csv"), index=False)
        print(f"\nExternal validation results saved")
    else:
        print("Feature generation failed")

# %% [markdown]
# ### 2-1. External Validation Predicted vs Actual

# %%
if 'ext_preds_df' in dir() and len(ext_preds_df) > 0:
    available_params = ext_preds_df['model'].unique()
    n_params = len(available_params)
    
    fig, axes = plt.subplots(1, n_params, figsize=(4.5 * n_params, 4))
    if n_params == 1: axes = [axes]
    
    for i, target in enumerate(available_params):
        ax = axes[i]
        subset = ext_preds_df[ext_preds_df['model'] == target]
        y_true = subset['y_true'].values
        y_pred = subset['y_pred'].values
        
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        ax.scatter(y_true, y_pred, alpha=0.6, s=25, c='#E91E63', edgecolors='white', linewidths=0.3)
        
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        margin = (lims[1] - lims[0]) * 0.05
        lims = [lims[0] - margin, lims[1] + margin]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1)
        
        if subset['log_transformed'].iloc[0]:
            offset = np.log10(2)
            ax.plot(lims, [l + offset for l in lims], 'r:', alpha=0.3, linewidth=0.8)
            ax.plot(lims, [l - offset for l in lims], 'r:', alpha=0.3, linewidth=0.8)
        
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Actual (log scale)" if subset['log_transformed'].iloc[0] else "Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{HUMAN_LABELS.get(target, target)}\nR²={r2:.3f}, N={len(y_true)}")
        ax.set_aspect('equal')
    
    fig.suptitle("PK External Validation (315 compounds) - Predicted vs Actual", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pk_external_scatter.png"), bbox_inches='tight', dpi=150)
    plt.show()
    print("✅ 저장: figures/pk_external_scatter.png")

# %% [markdown]
# ### 2-2. Internal vs External Performance Comparison

# %%
if 'ext_results_df' in dir() and len(ext_results_df) > 0:
    # Load internal results
    internal_path = os.path.join(RESULTS_DIR, "pk_validation_results.csv")
    if os.path.exists(internal_path):
        int_results = pd.read_csv(internal_path)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # R2 comparison
        ax = axes[0]
        params_both = [p for p in ext_results_df['param'].values if p in int_results['Model'].values]
        labels = [HUMAN_LABELS.get(p, p) for p in params_both]
        
        r2_internal = [int_results[int_results['Model'] == p]['R2'].values[0] for p in params_both]
        r2_external = [ext_results_df[ext_results_df['param'] == p]['R2'].values[0] for p in params_both]
        
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, r2_internal, w, label='Internal (Train/Test)', color='#2196F3', alpha=0.8)
        ax.bar(x + w/2, r2_external, w, label='External (315 compounds)', color='#E91E63', alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('R2'); ax.set_title('R2 Comparison')
        ax.legend(fontsize=8); ax.set_ylim(0, 1)
        
        # GMFE comparison
        ax = axes[1]
        gmfe_internal = [int_results[int_results['Model'] == p]['GMFE'].values[0] for p in params_both]
        gmfe_external = [ext_results_df[ext_results_df['param'] == p]['GMFE'].values[0] for p in params_both]
        
        ax.bar(x - w/2, gmfe_internal, w, label='Internal', color='#2196F3', alpha=0.8)
        ax.bar(x + w/2, gmfe_external, w, label='External', color='#E91E63', alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('GMFE (lower is better)'); ax.set_title('GMFE Comparison')
        ax.legend(fontsize=8); ax.axhline(y=2, color='gray', linestyle=':', alpha=0.5)
        
        # 2-Fold% comparison
        ax = axes[2]
        f2_internal = [int_results[int_results['Model'] == p]['2-Fold%'].values[0] for p in params_both]
        f2_external = [ext_results_df[ext_results_df['param'] == p]['2-Fold%'].values[0] for p in params_both]
        
        ax.bar(x - w/2, f2_internal, w, label='Internal', color='#2196F3', alpha=0.8)
        ax.bar(x + w/2, f2_external, w, label='External', color='#E91E63', alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('2-Fold Accuracy (%)'); ax.set_title('2-Fold% Comparison')
        ax.legend(fontsize=8); ax.set_ylim(0, 100)
        
        fig.suptitle("PK Model - Internal vs External Validation", fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "pk_internal_vs_external.png"), bbox_inches='tight', dpi=150)
        plt.show()
        print("✅ 저장: figures/pk_internal_vs_external.png")

# %% [markdown]
# ---
# ## 3. LD50 Model Validation

# %%
print("=" * 60)
print("3. LD50 Model Validation")
print("=" * 60)

ld50_pred_path = os.path.join(RESULTS_DIR, "ld50_predictions.csv")

if os.path.exists(ld50_pred_path):
    ld50_preds = pd.read_csv(ld50_pred_path)
    print(f"Loaded {len(ld50_preds)} LD50 predictions")
else:
    print("ld50_predictions.csv not found - generating...")
    from pyxidis.features import standardize_smiles, calculate_morgan_fingerprints, calculate_mordred_descriptors
    
    df_ld50 = pd.read_csv(os.path.join(DATA_DIR, "ld50.csv"))
    df_ld50 = df_ld50.dropna(subset=['smiles', 'LD50'])
    df_ld50 = df_ld50[df_ld50['LD50'] > 0]
    
    if len(df_ld50) > 500:
        df_ld50 = df_ld50.sample(n=500, random_state=42).reset_index(drop=True)
    
    df_ld50['smiles_r'] = df_ld50['smiles'].apply(standardize_smiles)
    df_ld50 = df_ld50.dropna(subset=['smiles_r']).reset_index(drop=True)
    
    df_morgan = calculate_morgan_fingerprints(df_ld50['smiles_r'].tolist())
    df_mordred = calculate_mordred_descriptors(df_ld50['smiles_r'].tolist())
    X = pd.concat([df_mordred, df_morgan], axis=1)
    
    for col in X.select_dtypes(include=['bool']).columns:
        X[col] = X[col].astype(int)
    
    y_ld50 = np.log10(df_ld50['LD50'].values + 1)
    
    model = joblib.load(os.path.join(MODEL_DIR, "ld50", "ld50_model.joblib"))
    imputer = joblib.load(os.path.join(MODEL_DIR, "ld50", "imputer.joblib"))
    
    exclude = ['smiles', 'smiles_r', 'mol_id']
    feat_cols = [c for c in X.columns if c.lower() not in exclude]
    X = X[feat_cols]
    
    X_imp = imputer.transform(X)
    _, X_test, _, y_test = train_test_split(X_imp, y_ld50, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    
    ld50_preds = pd.DataFrame({'model': 'LD50', 'y_true': y_test, 'y_pred': y_pred, 'log_transformed': True})
    ld50_preds.to_csv(ld50_pred_path, index=False)
    print(f"Generated {len(ld50_preds)} predictions")

# %% [markdown]
# ### 3-1. LD50 Predicted vs Actual + Residuals

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

y_true = ld50_preds['y_true'].values
y_pred = ld50_preds['y_pred'].values
r2 = r2_score(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
residuals = y_pred - y_true

# (1) Scatter
ax = axes[0]
ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='#FF9800', edgecolors='white', linewidths=0.3)
lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
margin = (lims[1] - lims[0]) * 0.05
lims = [lims[0] - margin, lims[1] + margin]
ax.plot(lims, lims, 'k--', alpha=0.5)
ax.set_xlabel("Actual log10(LD50+1)")
ax.set_ylabel("Predicted")
ax.set_title(f"LD50 Predicted vs Actual\nR²={r2:.3f}, RMSE={rmse:.3f}, N={len(y_true)}")
ax.set_aspect('equal')
ax.set_xlim(lims); ax.set_ylim(lims)

# (2) Residual plot
ax = axes[1]
ax.scatter(y_pred, residuals, alpha=0.5, s=20, c='#FF9800', edgecolors='white', linewidths=0.3)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel("Predicted")
ax.set_ylabel("Residual (Predicted - Actual)")
ax.set_title("Residual Plot")

# (3) GHS classification accuracy
ax = axes[2]
def ghs_class(ld50_log):
    ld50 = 10 ** ld50_log - 1
    if ld50 <= 5: return "I"
    elif ld50 <= 50: return "II"
    elif ld50 <= 300: return "III"
    elif ld50 <= 2000: return "IV"
    elif ld50 <= 5000: return "V"
    else: return "VI"

true_classes = [ghs_class(v) for v in y_true]
pred_classes = [ghs_class(v) for v in y_pred]

class_labels = ["I", "II", "III", "IV", "V", "VI"]
cm = confusion_matrix(true_classes, pred_classes, labels=class_labels)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=class_labels, 
            yticklabels=class_labels, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_xlabel("Predicted GHS Class")
ax.set_ylabel("Actual GHS Class")

class_acc = np.sum(np.array(true_classes) == np.array(pred_classes)) / len(true_classes)
ax.set_title(f"GHS Toxicity Class Accuracy: {class_acc:.1%}")

plt.suptitle("LD50 Model Validation", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "ld50_validation.png"), bbox_inches='tight', dpi=150)
plt.show()
print("✅ 저장: figures/ld50_validation.png")

# %% [markdown]
# ---
# ## 4. Tox21 Model Validation (12 endpoints)

# %%
print("=" * 60)
print("4. Tox21 Model Validation")
print("=" * 60)

tox_pred_path = os.path.join(RESULTS_DIR, "tox21_predictions.csv")

if os.path.exists(tox_pred_path):
    tox_preds = pd.read_csv(tox_pred_path)
    print(f"Loaded {len(tox_preds)} Tox21 predictions")
else:
    print("tox21_predictions.csv not found - run validate_custom_models.py first")
    tox_preds = pd.DataFrame()

# %% [markdown]
# ### 4-1. Tox21 ROC Curves

# %%
if len(tox_preds) > 0:
    tasks_available = tox_preds['model'].unique()
    n_tasks = len(tasks_available)
    
    cols = 4
    rows = (n_tasks + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes_flat = axes.flatten() if n_tasks > 1 else [axes]
    
    auc_values = {}
    
    for i, task in enumerate(tasks_available):
        ax = axes_flat[i]
        subset = tox_preds[tox_preds['model'] == task]
        
        y_true = subset['y_true'].values
        y_score = subset['y_pred_proba'].values
        
        if len(np.unique(y_true)) < 2:
            ax.set_title(f"{task}\n(single class)")
            continue
        
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        auc_values[task] = auc_val
        
        ax.plot(fpr, tpr, color='#9C27B0', linewidth=2)
        ax.fill_between(fpr, tpr, alpha=0.1, color='#9C27B0')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.set_title(f"{task}\nAUC = {auc_val:.3f}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
    
    # Hide empty subplots
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)
    
    fig.suptitle("Tox21 Model Validation - ROC Curves", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "tox21_roc_curves.png"), bbox_inches='tight', dpi=150)
    plt.show()
    print("✅ 저장: figures/tox21_roc_curves.png")
    
    # AUC 평균
    if auc_values:
        mean_auc = np.mean(list(auc_values.values()))
        print(f"\n📊 평균 AUC: {mean_auc:.3f}")

# %% [markdown]
# ### 4-2. Tox21 Performance Summary Heatmap

# %%
if len(tox_preds) > 0:
    tox_results_path = os.path.join(RESULTS_DIR, "tox21_validation_results.csv")
    if os.path.exists(tox_results_path):
        tox_results = pd.read_csv(tox_results_path)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        metrics_cols = ['AUC', 'Accuracy', 'F1', 'Precision', 'Recall']
        heatmap_data = tox_results.set_index('Model')[metrics_cols]
        
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', 
                    linewidths=0.5, ax=ax, vmin=0.5, vmax=1.0,
                    cbar_kws={'label': 'Score'})
        
        ax.set_title("Tox21 Model Performance Summary", fontsize=14, fontweight='bold')
        ax.set_ylabel("Endpoint")
        ax.set_xlabel("Metric")
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "tox21_heatmap.png"), bbox_inches='tight', dpi=150)
        plt.show()
        print("✅ 저장: figures/tox21_heatmap.png")

# %% [markdown]
# ### 4-3. Tox21 Confusion Matrix

# %%
if len(tox_preds) > 0:
    tasks_available = tox_preds['model'].unique()
    cols = 4
    rows = (len(tasks_available) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3 * rows))
    axes_flat = axes.flatten()
    
    for i, task in enumerate(tasks_available):
        ax = axes_flat[i]
        subset = tox_preds[tox_preds['model'] == task]
        y_true = subset['y_true'].values.astype(int)
        y_pred = (subset['y_pred_proba'].values >= 0.5).astype(int)
        
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=ax,
                    xticklabels=['Neg', 'Pos'], yticklabels=['Neg', 'Pos'])
        
        acc = accuracy_score(y_true, y_pred)
        ax.set_title(f"{task}\nAcc={acc:.1%}", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)
    
    fig.suptitle("Tox21 모델 — Confusion Matrix", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "tox21_confusion_matrices.png"), bbox_inches='tight', dpi=150)
    plt.show()
    print("✅ 저장: figures/tox21_confusion_matrices.png")

# %% [markdown]
# ---
# ## 5. Summary

# %%
print("\n" + "=" * 60)
print("Validation Results Summary")
print("=" * 60)

# PK Internal
pk_res_path = os.path.join(RESULTS_DIR, "pk_validation_results.csv")
if os.path.exists(pk_res_path):
    pk_res = pd.read_csv(pk_res_path)
    print("\nPK Model (Internal Validation):")
    for _, row in pk_res.iterrows():
        label = HUMAN_LABELS.get(row['Model'], row['Model'])
        print(f"  {label:>15}: R²={row['R2']:.3f}, GMFE={row['GMFE']:.2f}, 2-Fold={row['2-Fold%']:.0f}%")

# PK External
ext_res_path = os.path.join(RESULTS_DIR, "pk_external_validation_results.csv")
if os.path.exists(ext_res_path):
    ext_res = pd.read_csv(ext_res_path)
    print("\nPK Model (External Validation - 315 compounds):")
    for _, row in ext_res.iterrows():
        label = HUMAN_LABELS.get(row['param'], row['param'])
        print(f"  {label:>15}: R²={row['R2']:.3f}, GMFE={row['GMFE']:.2f}, 2-Fold={row['2-Fold%']:.0f}%")

# LD50
ld50_res_path = os.path.join(RESULTS_DIR, "ld50_validation_results.csv")
if os.path.exists(ld50_res_path):
    ld50_res = pd.read_csv(ld50_res_path)
    print("\nLD50 Model:")
    for _, row in ld50_res.iterrows():
        print(f"  R²={row['R2']:.3f}, RMSE={row['RMSE']:.3f}, 2-Fold={row['2-Fold%']:.0f}%")

# Tox21
tox_res_path = os.path.join(RESULTS_DIR, "tox21_validation_results.csv")
if os.path.exists(tox_res_path):
    tox_res = pd.read_csv(tox_res_path)
    print(f"\nTox21 Model (Mean AUC: {tox_res['AUC'].mean():.3f}):")
    for _, row in tox_res.iterrows():
        print(f"  {row['Model']:>15}: AUC={row['AUC']:.3f}, F1={row['F1']:.3f}")

print("\nAll plots saved to: validation/figures/")
print("=" * 60)
