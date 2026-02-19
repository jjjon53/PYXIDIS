"""
Fast Model Evaluation: BigPro vs PYXIDIS
=========================================
- pd.get_dummies 대신 수동 인코딩으로 속도 개선
- 10K 샘플로 공유 테스트셋 구성
- BigPro(14 피처) / PYXIDIS(15 피처) 정렬
"""
import sys, types, pickle, glob, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

# ── __main__ + src 패치 ────────────────────────────────────────────────────
import pyxidis.mpbpk_ml as _ml
main_mod = sys.modules.get("__main__")
for attr in dir(_ml):
    if not attr.startswith("_"):
        setattr(main_mod, attr, getattr(_ml, attr))
for alias in ["src", "src.models", "src.models.mpbpk_ml"]:
    sys.modules.setdefault(alias, types.ModuleType(alias))
sys.modules["src.models.mpbpk_ml"] = _ml
# ──────────────────────────────────────────────────────────────────────────────

MODELS_DIR = Path(__file__).parent.parent / "models" / "mpbpk"

# ── 모델 로드 ─────────────────────────────────────────────────────────────────
BP_PKL = MODELS_DIR / "mpbpk_classifier_20260121_143933.pkl"
with open(BP_PKL, "rb") as f:
    bp = pickle.load(f)

px_pkls = sorted(glob.glob(str(MODELS_DIR / "mpbpk_classifier_2026021*.pkl")))
assert px_pkls, "PYXIDIS pkl not found in models/mpbpk/"
with open(px_pkls[-1], "rb") as f:
    px = pickle.load(f)

bp_feat = bp["feature_names"]
px_feat = px["feature_names"]
print(f"BigPro:  {len(bp_feat)} features  | RF estimators: {bp['rf_model'].n_estimators}")
print(f"PYXIDIS: {len(px_feat)} features  | pkl: {Path(px_pkls[-1]).name}")
print(f"Extra in PYXIDIS: {set(px_feat) - set(bp_feat)}")

# ── 빠른 수동 피처 엔지니어링 ─────────────────────────────────────────────────
def fast_features(df: pd.DataFrame):
    """prepare_features 대신 빠른 수동 버전."""
    # 수치 컬럼 (charge 포함: BigPro 14피처 중 하나)
    NUM = ["log_KD", "log_dose", "charge", "log_MW", "log_T0", "log_halflife",
           "activity_score", "cl_multiplier"]
    parts = [df[c].values.astype(np.float32).reshape(-1, 1) for c in NUM if c in df.columns]
    names = [c for c in NUM if c in df.columns]

    # log_potency (PYXIDIS 추가 피처)
    if "log_dose" in df.columns and "log_KD" in df.columns:
        pot = (df["log_dose"] - df["log_KD"]).values.astype(np.float32)
        parts.append(pot.reshape(-1, 1))
        names.append("log_potency")

    # population one-hot (5열: pop_AFR, pop_AMR, pop_EAS, pop_EUR, pop_SAS)
    POP_CATS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
    for p in POP_CATS:
        col = (df["population"] == p).astype(np.float32).values
        parts.append(col.reshape(-1, 1))
        names.append(f"pop_{p}")

    # phenotype ordinal
    phen_map = {"PM": 0, "IM": 1, "NM": 2, "UM": 3}
    phen = df["phenotype"].map(phen_map).fillna(2).astype(np.float32).values
    parts.append(phen.reshape(-1, 1))
    names.append("phenotype_encoded")

    return np.hstack(parts), names


# ── 데이터 로드 (10K 샘플) ────────────────────────────────────────────────────
DATA = Path(__file__).parent.parent / "data" / "processed" / "mpbpk_training_data_pyxidis.csv"
SAMPLE = 10_000
df = pd.read_csv(DATA).sample(SAMPLE, random_state=42)
print(f"\n공유 데이터: {len(df):,}행 (전체 {SAMPLE:,} 샘플)")

X_full, all_feats = fast_features(df)
y_full = df["efficacy_success"].values
print(f"피처 행렬: {X_full.shape}  성공률: {y_full.mean()*100:.1f}%")

_, X_test, _, y_test = train_test_split(
    X_full, y_full, test_size=0.3, random_state=42, stratify=y_full
)
print(f"공유 테스트셋: {len(y_test)}행")

# ── feature→index 맵 ─────────────────────────────────────────────────────────
feat_to_idx = {f: i for i, f in enumerate(all_feats)}

# BigPro: bp_feat 순서대로 컬럼 선택 (존재하는 것만)
bp_idx = [feat_to_idx[f] for f in bp_feat if f in feat_to_idx]
bp_feat_used = [bp_feat[i] for i, f in enumerate(bp_feat) if f in feat_to_idx]
X_test_bp = X_test[:, bp_idx]

# 순서 검증
print(f"\nBigPro 피처 ({len(bp_idx)}개) 순서:")
for i, (orig, used) in enumerate(zip(bp_feat, bp_feat_used)):
    print(f"  [{i}] {orig} -> {used}  {'OK' if orig==used else 'MISMATCH'}")


# ── 평가 ─────────────────────────────────────────────────────────────────────
def evaluate(rf, dt, X, label):
    results = {}
    for name, m in [("DT", dt), ("RF", rf)]:
        yp = m.predict(X)
        yb = m.predict_proba(X)[:, 1]
        results[name] = {
            "acc": accuracy_score(y_test, yp),
            "f1":  f1_score(y_test, yp, zero_division=0),
            "auc": roc_auc_score(y_test, yb),
            "report": classification_report(y_test, yp, target_names=["Fail", "Success"]),
        }
    return results


print("\n[평가 중...]")
r_bp = evaluate(bp["rf_model"], bp["dt_model"], X_test_bp, "BigPro")
r_px = evaluate(px["rf_model"], px["dt_model"], X_test,    "PYXIDIS")
print("완료!")

# ── 비교표 출력 ───────────────────────────────────────────────────────────────
print()
print("=" * 72)
print("  📊 mPBPK 모델 성능 비교  (공유 테스트셋: %d행)" % len(y_test))
print("=" * 72)
print(f"  {'메트릭':<28} {'BigPro(구)':>12} {'PYXIDIS(신)':>12}  {'Δ':>8}  우위")
print("  " + "-" * 68)

rows = [
    ("Decision Tree Accuracy", r_bp["DT"]["acc"], r_px["DT"]["acc"]),
    ("Decision Tree F1",       r_bp["DT"]["f1"],  r_px["DT"]["f1"]),
    ("Decision Tree ROC-AUC",  r_bp["DT"]["auc"], r_px["DT"]["auc"]),
    ("Random Forest Accuracy", r_bp["RF"]["acc"], r_px["RF"]["acc"]),
    ("Random Forest F1",       r_bp["RF"]["f1"],  r_px["RF"]["f1"]),
    ("Random Forest ROC-AUC",  r_bp["RF"]["auc"], r_px["RF"]["auc"]),
]
for name, va, vb in rows:
    d = vb - va
    flag = ("+" if d >= 0 else "") + f"{d:.4f}"
    w = "PYXIDIS ✅" if vb > va else ("BigPro ✅" if va > vb else "동점")
    print(f"  {name:<28} {va:>12.4f} {vb:>12.4f}  {flag:>8}  {w}")

print("=" * 72)
print()

print("[BigPro] Random Forest:")
print(r_bp["RF"]["report"])
print("[PYXIDIS] Random Forest:")
print(r_px["RF"]["report"])

# ── CSV 저장 ─────────────────────────────────────────────────────────────────
from datetime import datetime
out_rows = []
for model, r in [("BigPro", r_bp), ("PYXIDIS", r_px)]:
    for clf_name in ["DT", "RF"]:
        for metric in ["acc", "f1", "auc"]:
            out_rows.append({
                "model": model, "classifier": clf_name,
                "metric": metric, "value": r[clf_name][metric]
            })
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = MODELS_DIR / f"comparison_{ts}.csv"
pd.DataFrame(out_rows).to_csv(out_path, index=False)
print(f"결과 저장: {out_path.relative_to(Path(__file__).parent.parent)}")
