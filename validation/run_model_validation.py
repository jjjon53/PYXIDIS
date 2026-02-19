
import os, sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, roc_curve, auc,
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix
)
from sklearn.impute import SimpleImputer

# Project setup
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_library"))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
VALIDATION_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(VALIDATION_DIR, "figures")
RESULTS_DIR = os.path.join(VALIDATION_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, "ld50"), exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, "tox"), exist_ok=True)

from validation_utils import eval_regression_metrics
from pyxidis.features import generate_features

# Style
sns.set(style="whitegrid", font_scale=1.2)
plt.rcParams["figure.figsize"] = (6, 6)
plt.rcParams['figure.dpi'] = 150

def align_features_numeric(df_features):
    """Ensure numeric features for training"""
    df = df_features.copy()
    for col in df.select_dtypes(include=['bool']).columns:
        df[col] = df[col].astype(int)
    df = df.select_dtypes(include=[np.number])
    df = df.apply(pd.to_numeric, errors='coerce')
    return df.values

def main():
    print("Startup: Re-training and Validating LD50 & Tox21 Models")
    print("Note: Using multiprocessing for features (fast)")
    
    # --- LD50 ---
    print("\n" + "="*60)
    print("3. Re-training LD50 Model")
    print("="*60)
    
    df_ld50 = pd.read_csv(os.path.join(DATA_DIR, "ld50.csv"))
    smiles_col = 'smiles' if 'smiles' in df_ld50.columns else 'smiles_r'
    df_ld50 = df_ld50.dropna(subset=[smiles_col, 'LD50'])
    df_ld50[smiles_col] = df_ld50[smiles_col].astype(str)
    
    # Use full dataset or large sample? 
    # Use 2000 for speed as requested/done before.
    if len(df_ld50) > 2000:
        df_ld50 = df_ld50.sample(n=2000, random_state=42).reset_index(drop=True)
        print(f"Sampled LD50 data to {len(df_ld50)} compounds")
    
    print("Generating LD50 features...")
    features = generate_features(df_ld50[smiles_col].tolist())
    
    if features is not None:
        # Align
        df_ld50 = df_ld50.iloc[:len(features)].reset_index(drop=True)
        features = features.reset_index(drop=True)
        
        X = align_features_numeric(features)
        y = np.log10(df_ld50['LD50'].values + 1)
        
        # Impute
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)
        
        # Save Imputer
        joblib.dump(imputer, os.path.join(MODEL_DIR, "ld50", "imputer.joblib"))
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train
        print(f"Training RF (N_train={len(X_train)})...")
        model = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Save Model
        joblib.dump(model, os.path.join(MODEL_DIR, "ld50", "ld50_model.joblib"))
        
        # Validate
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"LD50 Results: R2={r2:.3f}, RMSE={rmse:.3f}")
        
        metrics = eval_regression_metrics(y_pred, y_test, log_transformed=True)
        metrics['N'] = len(y_test)
        metrics['R2'] = r2
        metrics['RMSE'] = rmse
        pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "ld50_metrics.csv"), index=False)
        
        # Plots
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        
        # Scatter
        ax = axes[0]
        ax.scatter(y_test, y_pred, alpha=0.5, c='#FF9800', edgecolors='white', linewidths=0.3)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, 'k--', alpha=0.5)
        ax.set_title(f"LD50 Prediction (R2={r2:.3f})")
        ax.set_xlabel("Actual log10(LD50)"); ax.set_ylabel("Predicted")
        
        # Residual
        ax = axes[1]
        ax.scatter(y_pred, y_pred - y_test, alpha=0.5, c='#FF9800')
        ax.axhline(0, color='k', linestyle='--')
        ax.set_title("Residuals")
        
        # Confusion
        def ghs(v): 
            val = 10**v - 1
            if val<=5: return 1
            elif val<=50: return 2
            elif val<=300: return 3
            elif val<=2000: return 4
            else: return 5
        
        yt_cls = [ghs(v) for v in y_test]
        yp_cls = [ghs(v) for v in y_pred]
        cm = confusion_matrix(yt_cls, yp_cls)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[2])
        axes[2].set_title("GHS Class Matrix")
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "ld50_validation.png"))
        print("Saved LD50 plots")

    # --- Tox21 ---
    print("\n" + "="*60)
    print("4. Re-training Tox21 Models")
    print("="*60)
    
    df_tox = pd.read_csv(os.path.join(DATA_DIR, "tox21.csv"))
    df_tox = df_tox.dropna(subset=['smiles'])
    df_tox['smiles'] = df_tox['smiles'].astype(str)
    
    if len(df_tox) > 2000:
        df_tox = df_tox.sample(n=2000, random_state=42).reset_index(drop=True)
        print(f"Sampled Tox21 data to {len(df_tox)}")
        
    print("Generating Tox features...")
    tox_features = generate_features(df_tox['smiles'].tolist())
    
    if tox_features is not None:
        df_tox = df_tox.iloc[:len(tox_features)].reset_index(drop=True)
        tox_features = tox_features.reset_index(drop=True)
        
        X_base = align_features_numeric(tox_features)
        
        # One imputer for all tox models
        tox_imputer = SimpleImputer(strategy='median')
        X_imputed = tox_imputer.fit_transform(X_base)
        joblib.dump(tox_imputer, os.path.join(MODEL_DIR, "tox", "imputer.joblib"))
        
        TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
                 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
        
        results = []
        preds_all = []
        
        for task in TASKS:
            if task not in df_tox.columns: continue
            
            mask = df_tox[task].notna()
            if mask.sum() < 50: continue # Skip if too few labels
            
            X_task = X_imputed[mask]
            y_task = df_tox[task][mask].astype(int).values
            
            X_tr, X_te, y_tr, y_te = train_test_split(X_task, y_task, test_size=0.2, random_state=42)
            if len(np.unique(y_te)) < 2: continue
            
            # Train
            clf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=5, 
                                         class_weight='balanced', n_jobs=-1, random_state=42)
            clf.fit(X_tr, y_tr)
            joblib.dump(clf, os.path.join(MODEL_DIR, "tox", f"{task}_model.joblib"))
            
            # Predict
            y_score = clf.predict_proba(X_te)[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            
            auc_val = auc(*roc_curve(y_te, y_score)[:2])
            acc = accuracy_score(y_te, y_pred)
            f1 = f1_score(y_te, y_pred, zero_division=0)
            
            print(f"  {task}: AUC={auc_val:.3f}, Acc={acc:.3f}")
            results.append({'Model': task, 'AUC': auc_val, 'Accuracy': acc, 'F1': f1, 'N': len(y_te)})
            
            for t, p, s in zip(y_te, y_pred, y_score):
                preds_all.append({'task': task, 'y_true': t, 'y_pred': p, 'y_pred_proba': s})
                
        # Save results
        res_df = pd.DataFrame(results)
        res_df.to_csv(os.path.join(RESULTS_DIR, "tox21_metrics.csv"), index=False)
        pd.DataFrame(preds_all).to_csv(os.path.join(RESULTS_DIR, "tox21_predictions.csv"), index=False)
        
        if not res_df.empty:
            print(f"Mean AUC: {res_df['AUC'].mean():.3f}")
            
            # Plot Heatmap
            plt.figure(figsize=(10, 6))
            sns.heatmap(res_df.set_index('Model')[['AUC', 'Accuracy', 'F1']], annot=True, cmap='RdYlGn', vmin=0.5, vmax=1.0)
            plt.title("Tox21 Validation Performance (Re-trained)")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "tox21_heatmap.png"))
            
            # Plot ROCs (Simplified)
            n = len(res_df)
            rows = (n+3)//4
            fig, axes = plt.subplots(rows, 4, figsize=(16, 4*rows))
            axes = axes.flatten()
            for i, task in enumerate(res_df['Model']):
                ax = axes[i]
                sub = pd.DataFrame(preds_all).query(f"task=='{task}'")
                fpr, tpr, _ = roc_curve(sub['y_true'], sub['y_pred_proba'])
                ax.plot(fpr, tpr, label=f"AUC={res_df.iloc[i]['AUC']:.2f}")
                ax.plot([0,1],[0,1],'k--')
                ax.set_title(task)
                ax.legend()
            for j in range(i+1, len(axes)): axes[j].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "tox21_roc_curves.png"))
            print("Saved Tox plots")

    print("\nDone.")

if __name__ == "__main__":
    main()
