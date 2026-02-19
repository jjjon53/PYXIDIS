import os
import sys
import types
import pickle
import math
import joblib
import pandas as pd
import numpy as np
from pyxidis.features import generate_features
from pyxidis.models import PKSmartPipeline
from rdkit import Chem
from rdkit.Chem import Descriptors

# New Import for PBPK
from pyxidis.mpbpk_engine import mPBPKEngine, DrugParams, TargetParams, simulate_population_cohort

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# Tox21 Task Names
TOX21_TASKS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]


class PKSmartInference:
    def __init__(self):
        self.pipeline = None
        self.tox_models = None
        self.tox_imputer = None
        self.ld50_model = None
        self.ld50_imputer = None
        self.load_models()

    def load_models(self):
        print("Loading models...")
        # 1. PK Pipeline
        if os.path.exists(MODEL_DIR):
            self.pipeline = PKSmartPipeline(MODEL_DIR)
        else:
            print(f"Warning: Model directory {MODEL_DIR} not found.")

        # 2. Tox21 Models
        tox_dir = os.path.join(MODEL_DIR, "tox")
        self.tox_models = {}
        if os.path.exists(tox_dir):
            for task in TOX21_TASKS:
                path = os.path.join(tox_dir, f"{task}_model.joblib")
                if os.path.exists(path):
                    self.tox_models[task] = joblib.load(path)
            imp_path = os.path.join(tox_dir, "imputer.joblib")
            if os.path.exists(imp_path):
                self.tox_imputer = joblib.load(imp_path)

        # 3. LD50 Model
        ld50_dir = os.path.join(MODEL_DIR, "ld50")
        ld50_path = os.path.join(ld50_dir, "ld50_model.joblib")
        if os.path.exists(ld50_path):
            self.ld50_model = joblib.load(ld50_path)
            imp_path = os.path.join(ld50_dir, "imputer.joblib")
            if os.path.exists(imp_path):
                self.ld50_imputer = joblib.load(imp_path)
        print(
            f"Models loaded. LD50 Model: {'Loaded' if self.ld50_model else 'Not Found'}"
        )

    def predict(self, smiles: str):
        # 1. Generate Features
        try:
            features = generate_features([smiles])
            if features is None or features.empty:
                return {"error": "Invalid SMILES or feature generation failed"}

            # 1.5 Calculate Physicochemical Properties
            mol = Chem.MolFromSmiles(smiles)
            props = {
                "mw": round(Descriptors.MolWt(mol), 2),
                "logp": round(Descriptors.MolLogP(mol), 2),
                "tpsa": round(Descriptors.TPSA(mol), 2),
                "hbd": Descriptors.NumHDonors(mol),
                "hba": Descriptors.NumHAcceptors(mol),
                "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
            }
        except Exception as e:
            return {"error": str(e)}

        result = {
            "smiles": smiles,
            "properties": props,
            "pk": {},
            "tox21": {},
            "ld50": {},
        }

        # 2. PK Prediction
        try:
            if self.pipeline:
                pk_df = self.pipeline.run_pipeline(features)
                for col in pk_df.columns:
                    val = pk_df[col].iloc[0]
                    result["pk"][col] = float(val)
                    if not "fup" in col:
                        result["pk"][f"{col}_linear"] = float(10**val)
        except Exception as e:
            print(f"PK Prediction failed: {e}")

        # 3. Tox21 Prediction
        if self.tox_models:
            feature_cols = [c for c in features.columns if c != "smiles_r"]
            X = features[feature_cols].values
            if self.tox_imputer:
                X = self.tox_imputer.transform(X)

            for task, model in self.tox_models.items():
                prob = float(model.predict_proba(X)[0][1])
                # Risk Classification matching pk_predict.py
                risk = "LOW"
                if prob >= 0.7:
                    risk = "HIGH"
                elif prob >= 0.3:
                    risk = "MEDIUM"

                result["tox21"][task] = {"probability": prob, "risk": risk}

        # 4. LD50 Prediction
        if self.ld50_model:
            feature_cols = [c for c in features.columns if c != "smiles_r"]
            X = features[feature_cols].values
            if self.ld50_imputer:
                X = self.ld50_imputer.transform(X)

            y_pred_log = self.ld50_model.predict(X)[0]
            ld50_val = (
                10 ** float(y_pred_log) - 1
            )  # Use formula from pk_predict.py

            # Classification Logic (GHS) matching pk_predict.py
            tox_class = "VI"
            tox_label = "Non-toxic"
            if ld50_val <= 5:
                tox_class, tox_label = "I", "Fatal"
            elif ld50_val <= 50:
                tox_class, tox_label = "II", "Fatal"
            elif ld50_val <= 300:
                tox_class, tox_label = "III", "Toxic"
            elif ld50_val <= 2000:
                tox_class, tox_label = "IV", "Harmful"
            elif ld50_val <= 5000:
                tox_class, tox_label = "V", "May be harmful"

            result["ld50"]["LD50_mgkg"] = float(ld50_val)
            result["ld50"]["value"] = round(ld50_val, 2)
            result["ld50"]["class"] = tox_class
            result["ld50"]["label"] = tox_label
        else:
            result["ld50"]["value"] = "N/A"
            result["ld50"]["class"] = "N/A"
            result["ld50"]["label"] = "N/A"

        return result


# Global Inference Object
engine = PKSmartInference()


# Sanitize helper (Already added)
def _sanitize_data(data):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(data, dict):
        return {k: _sanitize_data(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_sanitize_data(v) for v in data]
    elif isinstance(data, (np.integer, int)):
        return int(data)
    elif isinstance(data, (np.floating, float)):
        return float(data)
    elif isinstance(data, (np.bool_, bool)):
        return bool(data)
    elif isinstance(data, np.ndarray):
        return _sanitize_data(data.tolist())
    else:
        return data


def run_cohort_simulation(
    cl_ml_min_kg: float,
    vd_l_kg: float,
    mw_g_mol: float,
    fup: float,
    pop: str = "EUR",
    n_subjects: int = 1000,
    age_min: int = 18,
    age_max: int = 80,
    female_ratio: float = 0.5,
    dose_mg: float = 100.0,
):
    """
    Runs the mPBPK virtual cohort simulation.
    Handles unit conversion and calls the engine.
    """
    print(
        f"Running Cohort Sim: Pop={pop}, N={n_subjects}, CL={cl_ml_min_kg}, Vd={vd_l_kg}"
    )

    # ── 인구 코드 정규화 (프론트엔드 → 엔진 코드) ──────────────────────
    # 엔진 지원: EUR, EAS, AFR, AMR, SAS
    _POP_ALIAS = {
        "ASN": "EAS",  # 아시아 → 동아시아
        "ASIAN": "EAS",
        "KOR": "EAS",
        "JPN": "EAS",
        "CHN": "EAS",
        "LAT": "AMR",
        "HIS": "AMR",
    }
    pop_code = _POP_ALIAS.get(pop.upper(), pop.upper())
    valid_pops = {"EUR", "EAS", "AFR", "AMR", "SAS"}
    if pop_code not in valid_pops:
        pop_code = "EUR"
        print(f"  Warning: Unknown population '{pop}', defaulting to EUR")

    # ── 단위 변환 ────────────────────────────────────────────────────
    mw_kda = mw_g_mol / 1000.0

    # ── DrugParams: 엔진이 받는 파라미터만 설정 ──────────────────────
    # KD_nM ≈ 1 / (fup * 10) 으로 근사 (입력 불가 파라미터 보완)
    import math
    kd_nm = max(1.0 / (fup * 10 + 1e-9), 0.01)

    drug = DrugParams(dose_mg=dose_mg, MW_kDa=mw_kda, KD_nM=kd_nm)
    target = TargetParams()

    # ── 시뮬레이션 실행 ──────────────────────────────────────────────
    try:
        results = simulate_population_cohort(
            drug=drug,
            target=target,
            population=pop_code,
            n_subjects=n_subjects,
        )
        return _sanitize_data(results)
    except Exception as e:
        print(f"Simulation Error: {e}")
        return {"error": str(e)}


def run_dose_response_analysis(
    cl_ml_min_kg: float,
    vd_l_kg: float,
    mw_g_mol: float,
    fup: float,
    base_dose_mg: float = 100.0,
    compare_doses: list = None,
):
    """
    Runs a lightweight dose-response analysis for the Heatmap and PK Comparison.
    Simulates dose levels using a small representative cohort.

    Args:
        compare_doses: Optional list of specific doses to simulate (e.g. [50, 100, 150, 200])
                       If None, uses default multipliers of base_dose_mg.
    """
    results = []

    if compare_doses:
        doses = sorted(list(set(compare_doses)))  # Unique and sorted
    else:
        doses = [base_dose_mg * x for x in [0.25, 0.5, 1.0, 2.0, 4.0]]

    # Representative 'Average' parameters
    patient_weight = 70.0
    cl_L_day = cl_ml_min_kg * patient_weight * 1.44
    vd_L = vd_l_kg * patient_weight
    mw_kda = mw_g_mol / 1000.0
    target = TargetParams()

    for dose in doses:
        import math as _math
        kd_nm = max(1.0 / (fup * 10 + 1e-9), 0.01)
        drug = DrugParams(dose_mg=float(dose), MW_kDa=mw_kda, KD_nM=kd_nm)

        # Run small simulation (N=5 is enough for trend)
        sims = simulate_population_cohort(
            drug=drug,
            target=target,
            population="EUR",
            n_subjects=5,
        )

        if hasattr(sims, "__iter__") and len(sims) > 0:
            # Calculate Mean Metrics
            # Unit Conversions for display:
            # Cmax: nM -> ng/mL (using MW)
            # AUC: nM*day -> ng*hr/mL (nM * MW = ng/mL, day->hr = *24)

            cmax_vals = [s.get("C_max", 0) for s in sims]
            auc_vals = [s.get("AUC", 0) for s in sims]

            # Convert units
            # nM = nmol/L. MW = g/mol.
            # 1 nM * MW(g/mol) = 1 nmol/L * g/mol = 1 ng/mL
            cmax_ng_ml = np.mean(cmax_vals) * mw_g_mol
            auc_ng_hr_ml = np.mean(auc_vals) * mw_g_mol * 24.0

            mean_to = np.mean([s.get("mean_to", 0) for s in sims])

            # Tmax estimation (from first subject for simplicity, or average index)
            # Time array is in 'time' key
            tmax_vals = []
            for s in sims:
                if "time" in s and "C_plasma" in s:
                    t_idx = np.argmax(s["C_plasma"])
                    tmax_vals.append(s["time"][t_idx] * 24.0)  # Convert days to hours
            mean_tmax = np.mean(tmax_vals) if tmax_vals else 0.0

            # Theoretical t1/2 (Linear assumption, dose independent)
            # t1/2 = 0.693 * Vd / CL
            # Vd (L), CL (L/day) -> CL (L/hr) = CL/24
            # t1/2 (hr) = 0.693 * Vd / (CL/24) = 16.632 * Vd / CL
            t_half = 16.632 * vd_L / cl_L_day if cl_L_day > 0 else 0.0

            results.append(
                {
                    "dose": round(dose, 1),
                    "mean_to": round(mean_to, 1),
                    "cmax": round(cmax_ng_ml, 1),
                    "auc": round(auc_ng_hr_ml, 1),
                    "tmax": round(mean_tmax, 1),
                    "t_half": round(t_half, 1),
                }
            )

    return results


# ═══════════════════════════════════════════════════════════════════════════
# mPBPK ML 모델 (BigPro 학습 모델) — 서버 시작 시 1회 로드
# ═══════════════════════════════════════════════════════════════════════════

_mpbpk_rf  = None   # Random Forest classifier
_mpbpk_dt  = None   # Decision Tree classifier
_mpbpk_features: list = []  # expected feature names (ordered)

try:
    _pkl_path = os.path.join(MODEL_DIR, "mpbpk", "mpbpk_classifier_20260121_143933.pkl")
    if os.path.exists(_pkl_path):
        # ── namespace 패치: BigPro pkl은 __main__.MLConfig 로 직렬화됨 ──
        _pyxidis_root = os.path.dirname(BASE_DIR)
        if _pyxidis_root not in sys.path:
            sys.path.insert(0, _pyxidis_root)

        import pyxidis.mpbpk_ml as _mpbpk_mod

        # src.* 별칭 등록 (BigPro namespace 호환)
        _src_mod = types.ModuleType("src")
        _src_models_mod = types.ModuleType("src.models")
        sys.modules["src"] = _src_mod
        sys.modules["src.models"] = _src_models_mod
        sys.modules["src.models.mpbpk_ml"] = _mpbpk_mod

        # __main__ 에 mpbpk_ml 의 모든 public 심볼 주입
        import __main__ as _main_mod
        for _k in dir(_mpbpk_mod):
            if not _k.startswith("__"):
                setattr(_main_mod, _k, getattr(_mpbpk_mod, _k))

        with open(_pkl_path, "rb") as _f:
            _mpbpk_data = pickle.load(_f)

        _mpbpk_rf       = _mpbpk_data.get("rf_model")
        _mpbpk_dt       = _mpbpk_data.get("dt_model")
        _mpbpk_features = _mpbpk_data.get("feature_names", [])
        print(f"[mPBPK-ML] BigPro 모델 로드 완료 | 피처 {len(_mpbpk_features)}개: {_mpbpk_features}")
    else:
        print(f"[mPBPK-ML] pkl 파일 없음: {_pkl_path}")
except Exception as _e:
    print(f"[mPBPK-ML] 모델 로드 실패 (기존 기능은 정상 동작): {_e}")


# 인구집단 코드 → 원-핫 컬럼 매핑
_POP_COLS = ["pop_AFR", "pop_AMR", "pop_EAS", "pop_EUR", "pop_SAS"]
_POP_MAP  = {"AFR": "pop_AFR", "AMR": "pop_AMR",
             "EAS": "pop_EAS", "EUR": "pop_EUR", "SAS": "pop_SAS"}

# CYP2D6 표현형 → 인코딩 (BigPro 학습 시 사용한 순서와 동일)
_PHENO_ENC = {"PM": 0, "IM": 1, "EM": 2, "UM": 3}


def predict_efficacy_ml(
    cl_ml_min_kg: float,   # CL (mL/min/kg)
    vd_l_kg: float,        # Vd (L/kg)
    mw_g_mol: float,       # MW (g/mol)
    fup: float,            # fraction unbound
    dose_mg: float = 100.0,
    population: str = "EUR",
    pheno_pm: float = 5.0,
    pheno_im: float = 25.0,
    pheno_em: float = 65.0,
    pheno_um: float = 5.0,
) -> dict | None:
    """
    BigPro 학습 mPBPK RF 분류기로 효능 성공 확률을 예측합니다.
    실패 또는 모델 미로드 시 None 반환 (기존 기능 영향 없음).

    Returns
    -------
    dict with keys: probability, label, confidence, dt_probability
    """
    if _mpbpk_rf is None:
        return None

    try:
    # ── 피처 유도 ───────────────────────────────────────────────────────
        patient_weight = 70.0
        cl_L_day   = cl_ml_min_kg * patient_weight * 1.44   # → L/day
        vd_L       = vd_l_kg * patient_weight               # → L (70 kg 기준)

        # 반감기: t½(day) = 0.693 * Vd / CL
        halflife_day  = (0.693 * vd_L / cl_L_day) if cl_L_day > 0 else 1.0
        log_halflife  = math.log10(max(halflife_day, 1e-6))

        log_dose  = math.log10(max(dose_mg, 1e-6))
        log_mw    = math.log10(max(mw_g_mol, 1.0))

        # KD 추정: fup * MW 기반 (BigPro 학습 시 사용한 스케일 근사)
        # KD(nM) ≈ 1 / (fup * 10)  — 완전한 정보가 없으므로 합리적 기본값 사용
        log_kd   = math.log10(max(1.0 / (fup * 10 + 1e-9), 1e-6))

        # T0 (표적 초기 농도): 일반적인 기본값 1 nM
        log_t0   = 0.0   # log10(1 nM)

        # charge: 추정 불가 → 0 (중성) 기본값
        charge   = 0.0

        # activity_score: 종합 활성 점수 기본값 2.0
        activity_score = 2.0

        # cl_multiplier: CYP2D6 가중 평균
        # EM=1.0, IM=0.6, PM=0.3, UM=1.5 (BigPro MPBPKEngine 기준)
        total = pheno_pm + pheno_im + pheno_em + pheno_um
        if total > 0:
            cl_multiplier = (
                (pheno_pm / total) * 0.3
                + (pheno_im / total) * 0.6
                + (pheno_em / total) * 1.0
                + (pheno_um / total) * 1.5
            )
        else:
            cl_multiplier = 1.0

        # 지배적 표현형 인코딩 (가장 높은 비율)
        dominant_pheno = max(
            [(pheno_pm, "PM"), (pheno_im, "IM"),
             (pheno_em, "EM"), (pheno_um, "UM")],
            key=lambda x: x[0]
        )[1]
        phenotype_encoded = _PHENO_ENC.get(dominant_pheno, 2)

        # 인구 원-핫
        pop_key  = population.upper()
        pop_vals = {c: 0.0 for c in _POP_COLS}
        if _POP_MAP.get(pop_key) in pop_vals:
            pop_vals[_POP_MAP[pop_key]] = 1.0
        else:
            pop_vals["pop_EUR"] = 1.0   # 기본값 EUR

    # ── 피처 벡터 조립 (_mpbpk_features 순서 유지) ──────────────────────
        feat_map = {
            "log_KD":           log_kd,
            "log_dose":         log_dose,
            "charge":           charge,
            "log_MW":           log_mw,
            "log_T0":           log_t0,
            "log_halflife":     log_halflife,
            "activity_score":   activity_score,
            "cl_multiplier":    cl_multiplier,
            **pop_vals,
            "phenotype_encoded": phenotype_encoded,
        }

        X = [[feat_map.get(f, 0.0) for f in _mpbpk_features]]

    # ── 예측 ────────────────────────────────────────────────────────────
        rf_prob = float(_mpbpk_rf.predict_proba(X)[0][1])  # 성공 확률
        rf_label = "GO" if rf_prob >= 0.5 else "NO-GO"

        dt_prob = None
        if _mpbpk_dt is not None:
            dt_prob = float(_mpbpk_dt.predict_proba(X)[0][1])

        # confidence: RF와 DT 평균, DT 없으면 RF만
        if dt_prob is not None:
            ensemble_prob = (rf_prob + dt_prob) / 2
        else:
            ensemble_prob = rf_prob

        return {
            "probability":    round(rf_prob * 100, 1),       # % (RF)
            "dt_probability": round(dt_prob * 100, 1) if dt_prob is not None else None,
            "ensemble_prob":  round(ensemble_prob * 100, 1), # % (앙상블)
            "label":          rf_label,
            "label_ko":       "진행 권장" if rf_label == "GO" else "재검토 필요",
            "confidence":     "높음" if abs(ensemble_prob - 0.5) > 0.2 else "보통",
        }

    except Exception as _ex:
        print(f"[mPBPK-ML] 예측 실패: {_ex}")
        return None
