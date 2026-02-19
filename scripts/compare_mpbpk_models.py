"""
mPBPK-ML Model Performance Comparison
======================================
BigPro 복사 학습 데이터 vs PYXIDIS 새로 생성한 학습 데이터의
모델 성능을 비교합니다.

실행 방법:
  cd d:/KTaivle/PYXIDIS-main/PYXIDIS
  python scripts/compare_mpbpk_models.py [--generate-new] [--n-drugs N]

옵션:
  --generate-new    : PYXIDIS에서 새 학습 데이터를 생성 (시간 소요)
  --n-drugs N       : 새 데이터 생성 시 약물 수 (기본 300)
"""

import sys
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─── 경로 설정 ───────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from pyxidis.mpbpk_ml import mPBPKClassifier, MLConfig, prepare_features
from pyxidis.batch_simulator import SimulationMatrix, SimulationConfig, save_training_data


# ─── 데이터 경로 ─────────────────────────────────────────────────────────────
BIGPRO_DATA   = ROOT_DIR / "data" / "processed" / "mpbpk_training_data_latest.csv"
PYXIDIS_DATA  = ROOT_DIR / "data" / "processed" / "mpbpk_training_data_pyxidis.csv"
MODELS_DIR    = ROOT_DIR / "models" / "mpbpk"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─── 유틸 ─────────────────────────────────────────────────────────────────────
def print_section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def evaluate_model(classifier: mPBPKClassifier, data_path: Path, label: str) -> dict:
    """주어진 데이터셋으로 모델을 학습/평가하고 결과를 반환."""
    print(f"\n>>> [{label}] 학습 시작: {data_path.name}")
    print(f"    경로: {data_path}")

    if not data_path.exists():
        print(f"    [ERROR] 파일 없음: {data_path}")
        return {}

    results = classifier.train(data_path=data_path)

    dt  = results.get("decision_tree",  {})
    rf  = results.get("random_forest",  {})
    dt_cv = results.get("dt_cv_scores", {})
    rf_cv = results.get("rf_cv_scores", {})

    # Handle both dict format {mean, std} and raw numpy array format
    def extract_cv(cv):
        if isinstance(cv, dict):
            return cv.get("mean", 0), cv.get("std", 0)
        arr = np.array(cv) if cv is not None and len(cv) > 0 else np.array([0])
        return float(arr.mean()), float(arr.std())

    dt_cv_mean, dt_cv_std = extract_cv(dt_cv)
    rf_cv_mean, rf_cv_std = extract_cv(rf_cv)

    summary = {
        "label":        label,
        "n_samples":    results.get("n_samples", "N/A"),
        "class_ratio":  results.get("class_ratio", "N/A"),
        # Decision Tree
        "dt_accuracy":  dt.get("accuracy",  0),
        "dt_f1":        dt.get("f1_score",  0),
        "dt_roc_auc":   dt.get("roc_auc",   0),
        "dt_cv_mean":   dt_cv_mean,
        "dt_cv_std":    dt_cv_std,
        # Random Forest
        "rf_accuracy":  rf.get("accuracy",  0),
        "rf_f1":        rf.get("f1_score",  0),
        "rf_roc_auc":   rf.get("roc_auc",   0),
        "rf_cv_mean":   rf_cv_mean,
        "rf_cv_std":    rf_cv_std,
    }

    print(f"    샘플 수       : {summary['n_samples']:,}")
    print(f"    클래스 비율   : {summary['class_ratio']}")
    print(f"    [DT]  Acc={summary['dt_accuracy']:.3f}  F1={summary['dt_f1']:.3f}  AUC={summary['dt_roc_auc']:.3f}  CV={summary['dt_cv_mean']:.3f}±{summary['dt_cv_std']:.3f}")
    print(f"    [RF]  Acc={summary['rf_accuracy']:.3f}  F1={summary['rf_f1']:.3f}  AUC={summary['rf_roc_auc']:.3f}  CV={summary['rf_cv_mean']:.3f}±{summary['rf_cv_std']:.3f}")

    return summary


def generate_pyxidis_data(n_drugs: int = 300) -> Path:
    """PYXIDIS batch_simulator로 새 학습 데이터 생성."""
    print_section(f"새 학습 데이터 생성 (약물 수: {n_drugs})")

    config = SimulationConfig(
        hard_mode=False,
        patients_per_pop=10,      # 10환자 × 5인구 = 50 / drug
    )

    simulator = SimulationMatrix(config)

    print(f"총 시뮬레이션: {n_drugs} × 5 × 10 = {n_drugs * 5 * 10:,}")
    df = simulator.run(n_drugs=n_drugs, verbose=True)

    # PYXIDIS 전용 이름으로 저장
    output_dir = ROOT_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "mpbpk_training_data_pyxidis.csv"
    df.to_csv(out_path, index=False)

    print(f"\n저장 완료: {out_path}")
    print(f"  ├─ 전체 샘플: {len(df):,}")
    print(f"  ├─ 성공률: {df['efficacy_success'].mean()*100:.1f}%")
    print(f"  └─ 독성위험률: {df['exposure_toxicity_risk'].mean()*100:.1f}%")

    return out_path


def print_comparison_table(results: list[dict]):
    """두 결과를 나란히 비교 출력."""
    print_section("📊 성능 비교 결과")

    if len(results) < 2:
        print("비교할 결과가 충분하지 않습니다.")
        return

    a, b = results[0], results[1]
    metrics = [
        ("Decision Tree", [
            ("Accuracy",    "dt_accuracy"),
            ("F1 Score",    "dt_f1"),
            ("ROC-AUC",     "dt_roc_auc"),
            ("CV Score",    "dt_cv_mean"),
        ]),
        ("Random Forest", [
            ("Accuracy",    "rf_accuracy"),
            ("F1 Score",    "rf_f1"),
            ("ROC-AUC",     "rf_roc_auc"),
            ("CV Score",    "rf_cv_mean"),
        ]),
    ]

    print(f"\n{'메트릭':<28} {a['label']:>16} {b['label']:>16}  {'우위':>8}")
    print("-" * 75)

    for model_name, model_metrics in metrics:
        print(f"\n  [{model_name}]")
        for display_name, key in model_metrics:
            va = a.get(key, 0)
            vb = b.get(key, 0)
            winner = a['label'] if va > vb else (b['label'] if vb > va else "동점")
            diff = abs(va - vb)
            flag = f"+{diff:.3f}" if va > vb else (f"-{diff:.3f}" if va < vb else "")
            print(f"  {display_name:<26} {va:>16.3f} {vb:>16.3f}  {winner:>8} {flag}")

    # 샘플 수 비교
    print(f"\n  {'샘플 수':<26} {a.get('n_samples', 'N/A'):>16} {b.get('n_samples', 'N/A'):>16}")


def save_results(results: list[dict]):
    """결과를 CSV로 저장."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = MODELS_DIR / f"comparison_results_{ts}.csv"
    df = pd.DataFrame(results)
    df.to_csv(out, index=False)
    print(f"\n결과 저장: {out}")
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="BigPro vs PYXIDIS 학습 데이터 모델 성능 비교"
    )
    parser.add_argument(
        "--generate-new", action="store_true",
        help="PYXIDIS에서 새 학습 데이터를 직접 생성"
    )
    parser.add_argument(
        "--n-drugs", type=int, default=300,
        help="새 데이터 생성 시 약물 수 (기본: 300)"
    )
    args = parser.parse_args()

    print_section("mPBPK-ML 학습 데이터 성능 비교")
    print(f"시작 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── 1. PYXIDIS 새 데이터 생성 (선택) ─────────────────────────────────────
    if args.generate_new:
        pyxidis_csv = generate_pyxidis_data(n_drugs=args.n_drugs)
    else:
        if PYXIDIS_DATA.exists():
            pyxidis_csv = PYXIDIS_DATA
            print(f"\n기존 PYXIDIS 데이터 사용: {pyxidis_csv}")
        else:
            print("\n[INFO] PYXIDIS 생성 데이터 없음. --generate-new 플래그로 생성하거나")
            print("       이 스크립트를 'python compare_mpbpk_models.py --generate-new' 로 실행하세요.")
            print("       지금은 BigPro 데이터만으로 단독 평가합니다.\n")
            pyxidis_csv = None

    # ── 2. 두 데이터셋 모델 학습/평가 ────────────────────────────────────────
    config = MLConfig(
        test_size=0.2,
        random_state=42,
        use_smote=True,
    )

    results = []

    # BigPro 복사 데이터
    print_section("모델 A: BigPro 복사 데이터")
    clf_bigpro = mPBPKClassifier(config)
    res_bigpro = evaluate_model(clf_bigpro, BIGPRO_DATA, "BigPro_Data")
    if res_bigpro:
        results.append(res_bigpro)
        # save(dir) → auto-named with timestamp
        saved = clf_bigpro.save(MODELS_DIR)
        print(f"    모델 저장: {saved.relative_to(ROOT_DIR)}")

    # PYXIDIS 생성 데이터
    if pyxidis_csv and pyxidis_csv.exists():
        print_section("모델 B: PYXIDIS 생성 데이터")
        clf_pyxidis = mPBPKClassifier(config)
        res_pyxidis = evaluate_model(clf_pyxidis, pyxidis_csv, "PYXIDIS_Data")
        if res_pyxidis:
            results.append(res_pyxidis)
            saved = clf_pyxidis.save(MODELS_DIR)
            print(f"    모델 저장: {saved.relative_to(ROOT_DIR)}")

    # ── 3. 비교표 출력 ────────────────────────────────────────────────────────
    if len(results) >= 2:
        print_comparison_table(results)
        save_results(results)
    elif len(results) == 1:
        print("\n[결과] 단일 데이터셋 평가만 완료.")

    print_section("완료")
    print(f"종료 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
