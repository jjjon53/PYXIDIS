"""
BigPro (구) vs PYXIDIS (신) mPBPK 모델 성능 비교
=================================================
1. BigPro에서 가져온 pkl 모델을 로드 (sys.modules 패치로 호환)
2. 동일한 시뮬레이션 조건으로 새 학습 데이터 생성
   - 1000 drugs × 5 populations × 20 patients = 100,000 simulations
3. 새 데이터로 mPBPKClassifier 재학습
4. 두 모델의 성능 비교 출력

실행:
  cd d:/KTaivle/PYXIDIS-main/PYXIDIS
  python scripts/run_comparison.py
"""

import sys
import types
import pickle
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─── 경로 설정 ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent          # .../PYXIDIS/
sys.path.insert(0, str(ROOT_DIR))

from pyxidis.mpbpk_ml import mPBPKClassifier, MLConfig, prepare_features
from pyxidis.batch_simulator import SimulationMatrix, SimulationConfig, save_training_data
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

# ─── 경로 상수 ───────────────────────────────────────────────────────────────
BIGPRO_PKL    = ROOT_DIR / "models" / "mpbpk" / "mpbpk_classifier_20260121_143933.pkl"
NEW_CSV       = ROOT_DIR / "data"   / "processed" / "mpbpk_training_data_pyxidis.csv"
MODELS_DIR    = ROOT_DIR / "models" / "mpbpk"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ─── 시뮬레이션 조건 (BigPro 원본과 동일) ─────────────────────────────────
# batch_simulator.py __main__ 기준:
#   hard_mode=False, 1000 drugs, 5 populations, 20 patients/pop
SAME_CONFIG = SimulationConfig(
    hard_mode=False,
    hard_t0_scale=1.0,
    hard_kint=0.1,
    hard_ksyn_scale=1.0,
    patients_per_pop=20,
    populations=['EUR', 'EAS', 'AFR', 'AMR', 'SAS'],
    kd_range=(0.01, 20),
    dose_range=(0.5, 20),
    mw_range=(140, 160),
    t0_range=(1, 100),
    halflife_range=(1, 1000),
    to_success_threshold=90.0,
    cmax_toxic_threshold=500.0,
    auc_toxic_threshold=10000.0,
)
N_DRUGS = 1000   # BigPro 원본과 동일


# =============================================================================
# 1. BigPro 모델 로드 (pkl 네임스페이스 패치)
# =============================================================================

def load_bigpro_model(pkl_path: Path) -> dict:
    """
    BigPro pkl은 __main__ 네임스페이스로 저장됨 (mlpbpk_ml.py 단독 실행).
    sys.modules['__main__']'MLConfig'를 PYXIDIS 모듈로 패치.
    """
    import pyxidis.mpbpk_ml as _ml_module

    # __main__ 안에 MLConfig 등 필요한 클래스 등록
    import sys
    main_mod = sys.modules.get('__main__')
    if main_mod is not None:
        for attr in ['MLConfig', 'mPBPKClassifier', 'prepare_features',
                     'FEATURE_COLUMNS', 'CATEGORICAL_COLUMNS']:
            if hasattr(_ml_module, attr):
                setattr(main_mod, attr, getattr(_ml_module, attr))

    # BigPro src 패키지 가상 모듈 등록
    for alias in ['src', 'src.models', 'src.models.mpbpk_ml']:
        if alias not in sys.modules:
            sys.modules[alias] = types.ModuleType(alias)
    sys.modules['src.models.mpbpk_ml'] = _ml_module

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    return data


def build_bigpro_classifier(data: dict) -> mPBPKClassifier:
    """pkl 데이터로 mPBPKClassifier 인스턴스를 복원."""
    cfg = data.get('config', MLConfig())
    clf = mPBPKClassifier(cfg)
    clf.dt_model      = data['dt_model']
    clf.rf_model      = data['rf_model']
    clf.feature_names = data.get('feature_names', [])
    clf.results       = data.get('results', {})
    return clf


# =============================================================================
# 2. 새 학습 데이터 생성
# =============================================================================

def generate_new_data() -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("  [STEP 2] 새 학습 데이터 생성 (PYXIDIS)")
    print("=" * 60)
    print(f"  약물 수        : {N_DRUGS:,}")
    print(f"  인구 집단      : {SAME_CONFIG.populations}")
    print(f"  환자 수/인구   : {SAME_CONFIG.patients_per_pop}")
    print(f"  하드 모드      : {SAME_CONFIG.hard_mode}")
    total = N_DRUGS * len(SAME_CONFIG.populations) * SAME_CONFIG.patients_per_pop
    print(f"  총 시뮬레이션  : {total:,}")
    print()

    simulator = SimulationMatrix(SAME_CONFIG)
    df = simulator.run(n_drugs=N_DRUGS, verbose=True)

    df.to_csv(NEW_CSV, index=False)
    print(f"\n  저장 완료: {NEW_CSV.name}")
    print(f"  ├─ 행 수     : {len(df):,}")
    print(f"  ├─ 성공률    : {df['efficacy_success'].mean()*100:.1f}%")
    print(f"  └─ 독성위험  : {df['exposure_toxicity_risk'].mean()*100:.1f}%")
    return df


# =============================================================================
# 3. 새 모델 학습
# =============================================================================

def train_new_model(csv_path: Path, ml_config: MLConfig) -> mPBPKClassifier:
    print("\n" + "=" * 60)
    print("  [STEP 3] 새 모델 학습 (PYXIDIS 데이터)")
    print("=" * 60)

    clf = mPBPKClassifier(ml_config)
    clf.train(data_path=csv_path)

    saved = clf.save(MODELS_DIR)
    print(f"  모델 저장: {saved.relative_to(ROOT_DIR)}")
    return clf


# =============================================================================
# 4. 성능 지표 추출
# =============================================================================

def extract_metrics(clf: mPBPKClassifier, csv_path: Path, label: str,
                    X_shared=None, y_shared=None) -> dict:
    """학습된 clf를 평가. X_shared/y_shared가 있으면 공유 test set 사용."""
    df = pd.read_csv(csv_path)
    X, feat = prepare_features(df)
    y = df['efficacy_success'].values

    if X_shared is not None and y_shared is not None:
        # 공유 test set으로 평가 (fair comparison)
        X_test, y_test = X_shared, y_shared
    else:
        from sklearn.model_selection import train_test_split
        cfg = clf.config
        _, X_test, _, y_test = train_test_split(
            X, y,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=y,
        )

    out = {"label": label, "n_train": len(df)}
    for model_name, model in [("DT", clf.dt_model), ("RF", clf.rf_model)]:
        if model is None:
            continue
        try:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
            out[f"{model_name}_acc"]    = accuracy_score(y_test, y_pred)
            out[f"{model_name}_f1"]     = f1_score(y_test, y_pred, zero_division=0)
            out[f"{model_name}_auc"]    = roc_auc_score(y_test, y_prob)
            out[f"{model_name}_report"] = classification_report(y_test, y_pred, target_names=["Fail", "Success"])
        except Exception as e:
            print(f"  [WARN] {model_name} prediction error: {e}")
            out[f"{model_name}_acc"] = 0
            out[f"{model_name}_f1"]  = 0
            out[f"{model_name}_auc"] = 0
            out[f"{model_name}_report"] = str(e)
    return out


# =============================================================================
# 5. 비교표 출력
# =============================================================================

def print_comparison(bigpro: dict, pyxidis: dict):
    print("\n" + "=" * 70)
    print(f"  📊 성능 비교: BigPro (구) vs PYXIDIS (신)")
    print("=" * 70)

    metrics = [
        ("Decision Tree Accuracy", "DT_acc"),
        ("Decision Tree F1",       "DT_f1"),
        ("Decision Tree ROC-AUC",  "DT_auc"),
        ("Random Forest Accuracy", "RF_acc"),
        ("Random Forest F1",       "RF_f1"),
        ("Random Forest ROC-AUC",  "RF_auc"),
    ]

    a_label = f"BigPro ({bigpro['n_train']:,}행)"
    b_label = f"PYXIDIS ({pyxidis['n_train']:,}행)"

    print(f"\n  {'메트릭':<32} {a_label:>18} {b_label:>18}  {'Δ':>8}  우위")
    print("  " + "-" * 88)

    for display, key in metrics:
        va = bigpro.get(key, 0)
        vb = pyxidis.get(key, 0)
        delta = vb - va
        flag = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        winner = "PYXIDIS ✅" if vb > va else ("BigPro ✅" if va > vb else "동점")
        print(f"  {display:<32} {va:>18.4f} {vb:>18.4f}  {flag:>8}  {winner}")

    print("=" * 70)

    # 상세 분류 리포트
    for name, res in [("BigPro (구)", bigpro), ("PYXIDIS (신)", pyxidis)]:
        print(f"\n  [{name}] Random Forest 분류 리포트:")
        rep = res.get("RF_report", "(없음)")
        for line in rep.split("\n"):
            print(f"    {line}")

    # 결과 CSV 저장
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = MODELS_DIR / f"comparison_{ts}.csv"
    rows = []
    for key, val in bigpro.items():
        if key.endswith(("_acc", "_f1", "_auc")):
            rows.append({"model": "BigPro", "metric": key, "value": val})
    for key, val in pyxidis.items():
        if key.endswith(("_acc", "_f1", "_auc")):
            rows.append({"model": "PYXIDIS", "metric": key, "value": val})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n  결과 CSV 저장: {out_csv.relative_to(ROOT_DIR)}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("  BigPro vs PYXIDIS mPBPK 모델 성능 비교")
    print(f"  시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ── Step 1: BigPro 모델 로드 ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  [STEP 1] BigPro 모델 로드")
    print("=" * 60)
    print(f"  파일: {BIGPRO_PKL.name}")

    try:
        data_pkl = load_bigpro_model(BIGPRO_PKL)
        clf_bigpro = build_bigpro_classifier(data_pkl)
        print("  BigPro 모델 로드 성공 ✅")
        print(f"  DT model : {type(clf_bigpro.dt_model).__name__}")
        print(f"  RF model : {type(clf_bigpro.rf_model).__name__}")
        print(f"  Features : {clf_bigpro.feature_names}")
        bigpro_ml_config = data_pkl.get('config', MLConfig())
    except Exception as e:
        print(f"  [ERROR] BigPro 모델 로드 실패: {e}")
        print("  → 기본 MLConfig으로 대체합니다.")
        clf_bigpro = None
        bigpro_ml_config = MLConfig()

    # ── Step 2: 새 데이터 생성 (동일 시뮬레이션 조건) ─────────────────────
    if not NEW_CSV.exists():
        generate_new_data()
    else:
        print(f"\n  기존 PYXIDIS 데이터 재사용: {NEW_CSV.name}")
        existing = pd.read_csv(NEW_CSV)
        print(f"  행 수: {len(existing):,}  성공률: {existing['efficacy_success'].mean()*100:.1f}%")

    # ── Step 3: 새 모델 학습 ─────────────────────────────────────────────────
    clf_pyxidis = train_new_model(NEW_CSV, bigpro_ml_config)

    # ── Step 4–5: 성능 평가 및 비교 ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  [STEP 4] 성능 평가")
    print("=" * 60)

    bigpro_csv = ROOT_DIR / "data" / "processed" / "mpbpk_training_data_latest.csv"

    # 공유 test set 구성 (PYXIDIS 생성 데이터 기준, 두 모델 동일 조건)
    from sklearn.model_selection import train_test_split
    df_new = pd.read_csv(NEW_CSV)
    X_all, _ = prepare_features(df_new)
    y_all = df_new['efficacy_success'].values
    _, X_shared, _, y_shared = train_test_split(
        X_all, y_all, test_size=bigpro_ml_config.test_size,
        random_state=bigpro_ml_config.random_state, stratify=y_all
    )
    print(f"  공유 테스트셋: {len(X_shared):,}행")

    if clf_bigpro is not None:
        print("  BigPro 모델 (공유 test set 평가)...")
        metrics_bigpro = extract_metrics(clf_bigpro, bigpro_csv, "BigPro",
                                         X_shared=X_shared, y_shared=y_shared)
        print(f"  → DT Acc={metrics_bigpro.get('DT_acc',0):.4f}  RF AUC={metrics_bigpro.get('RF_auc',0):.4f}")
    else:
        print("  [SKIP] BigPro 모델 없음")
        metrics_bigpro = {"label": "BigPro", "n_train": 0,
                          "DT_acc": 0, "DT_f1": 0, "DT_auc": 0,
                          "RF_acc": 0, "RF_f1": 0, "RF_auc": 0,
                          "DT_report": "N/A", "RF_report": "N/A"}

    print("\n  PYXIDIS 모델 (공유 test set 평가)...")
    metrics_pyxidis = extract_metrics(clf_pyxidis, NEW_CSV, "PYXIDIS",
                                      X_shared=X_shared, y_shared=y_shared)
    print(f"  → DT Acc={metrics_pyxidis.get('DT_acc',0):.4f}  RF AUC={metrics_pyxidis.get('RF_auc',0):.4f}")

    print_comparison(metrics_bigpro, metrics_pyxidis)

    print("\n" + "=" * 60)
    print(f"  종료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
