# 프로토타입 의존성 분석 (PKSmart Scripts & Models)

> HTML 프로토타입 → 라우터(router) → `inference.py` → `pksmart/` 스크립트 → `models/` 모델 파일의 전체 의존성 체인을 추적한 결과입니다.

---

## 1. 프로토타입 앱에서 사용 중인 `pksmart/` 스크립트 ✅

| 스크립트 | 사용하는 곳 | 역할 |
|---|---|---|
| [features.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart/features.py) | `app/inference.py` (직접 import) | SMILES → 분자 descriptor/fingerprint 피처 생성 |
| [models.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart/models.py) | `app/inference.py` (직접 import) | `PKSmartPipeline` 클래스 — PK 모델 로딩 및 예측 수행 |
| [mpbpk_engine.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart/mpbpk_engine.py) | `app/inference.py` (직접 import) | mPBPK 시뮬레이션 엔진 (`DrugParams`, `TargetParams`, `simulate_population_cohort`) |
| [parse_cyp2d6.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart/parse_cyp2d6.py) | `mpbpk_engine.py` (간접 import) | CYP2D6 유전체 데이터 파싱 (PharmVar) |

### 의존성 체인

```mermaid
graph TD
    A["app/inference.py"] -->|"from pksmart.features"| B["pksmart/features.py"]
    A -->|"from pksmart.models"| C["pksmart/models.py"]
    A -->|"from pksmart.mpbpk_engine"| D["pksmart/mpbpk_engine.py"]
    D -->|"from pksmart.parse_cyp2d6"| E["pksmart/parse_cyp2d6.py"]
```

---

## 2. 프로토타입 앱 외부에서 사용되는 `pksmart/` 스크립트 ❌→📦

아래 스크립트들은 현재 프로토타입 앱(`app/`)에서는 직접 사용되지 않지만, **프로젝트 내 다른 곳에서 사용**됩니다.

### batch_simulator.py
- **목적**: mPBPK-ML 분류기 학습용 **시뮬레이션 데이터 생성**
- **내용**: `DrugCandidateGenerator`로 가상 약물 조합 생성 → `mPBPKEngine`으로 다수 인구집단/환자에서 시뮬레이션 → 학습 데이터 DataFrame 반환
- **사용처**: 독립 실행 스크립트 (`if __name__ == "__main__"`)로만 사용
- **내부 의존**: `mpbpk_engine.py` (DrugParams, PatientParams, TargetParams, mPBPKEngine)

### monte_carlo_simulator.py
- **목적**: CYP2D6 유전형 기반 **인구집단 PK 변동성 시뮬레이션**
- **내용**: CYP2D6 표현형별 clearance 배수 적용 → Cmax 분포 → Safety Margin 계산 → Population Risk 평가
- **사용처**: 
  - [run_pbpk_study.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/run_pbpk_study.py) (직접 import)
  - `recommendation_engine.py` (내부 의존)
- **내부 의존**: `parse_cyp2d6.py`, `types.py`

### recommendation_engine.py
- **목적**: 약물 안전성 분석 결과 기반 **임상 개발 Go/No-Go 추천**
- **내용**: `DrugSafetyResult` 입력 → PoS(Probability of Success) 계산 → 타겟 환자군/제외 환자군 결정 → 개발 전략 제안
- **사용처**: 독립 실행 스크립트로만 사용 (외부에서 import하는 곳 없음)
- **내부 의존**: `types.py`, `monte_carlo_simulator.py`

### safety_calculator.py
- **목적**: **hERG Safety Margin 계산** (IC50/Cmax)
- **내용**: `SafetyMarginCalculator` 클래스 — hERG IC50 / Cmax로 SM 계산 → Risk Level 분류 (Safe ≥30, Moderate 10-30, Concern <10)
- **사용처**: 독립 실행 스크립트로만 사용 (타입 정의가 `types.py`에 미러링됨)
- **내부 의존**: 없음 (자체 완결)

### mpbpk_ml.py
- **목적**: mPBPK 시뮬레이션 결과 기반 **효능 예측 ML 분류기** (Placeholder)
- **내용**: `mPBPKClassifier` 클래스 — 현재 `train()` 메소드는 placeholder ("Training placeholder - requires data")
- **사용처**: 어디에서도 import 안됨 (미완성 모듈)
- **내부 의존**: 없음

### types.py
- **목적**: 파이프라인 전체의 **공유 데이터 타입 정의**
- **내용**: `DrugSafetyResult`, `SafetyResult`, `IVIVEResult`, `ToxicophoreResult`, `QSARPrediction`, `MonteCarloResult` 등 — 외부 모듈(IVIVE, QSAR, Toxicophore, Safety)의 타입을 통합
- **사용처**: 
  - `monte_carlo_simulator.py` (MonteCarloResult 타입)
  - `recommendation_engine.py` (DrugSafetyResult, OverallRisk, PoSCategory 등)
- **내부 의존**: 없음 (자체 완결)

### 내부 의존 관계

```mermaid
graph TD
    F["batch_simulator.py"] --> D["mpbpk_engine.py"]
    G["monte_carlo_simulator.py"] --> E["parse_cyp2d6.py"]
    G --> K["types.py"]
    H["recommendation_engine.py"] --> G
    H --> K
    I["safety_calculator.py"]
    J["mpbpk_ml.py"]
    
    L["run_pbpk_study.py<br/>(프로젝트 루트)"] --> G
    L --> D
    
    style I fill:#888,stroke:#555
    style J fill:#888,stroke:#555
```

---

## 3. 사용 중인 `models/` 모델 파일

### PK 모델 (4종 × species)

`inference.py`의 `PKSmartPipeline`이 `models/` 디렉토리에서 로딩합니다.

| Species | CL (mL/min/kg) | VDss (L/kg) | fup | MRT | t½ |
|---|---|---|---|---|---|
| **Human** | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer |
| **Rat** | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer | — | — |
| **Dog** | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer | — | — |
| **Monkey** | ✅ model + imputer | ✅ model + imputer | ✅ model + imputer | — | — |

> 총 **28개** 파일 (14 model + 14 imputer)

### LD50 모델 — `models/ld50/`
| 파일 | 역할 |
|---|---|
| ✅ `ld50_model.joblib` | 급성 경구 독성 (LD50) 예측 |
| ✅ `imputer.joblib` | 피처 결측치 대체 |

### Tox21 모델 — `models/tox/` (12종 + imputer)
| 파일 | 카테고리 |
|---|---|
| ✅ `NR-AR_model.joblib` | Androgen Receptor |
| ✅ `NR-AR-LBD_model.joblib` | AR Ligand Binding Domain |
| ✅ `NR-AhR_model.joblib` | Aryl Hydrocarbon Receptor |
| ✅ `NR-Aromatase_model.joblib` | Aromatase 억제 |
| ✅ `NR-ER_model.joblib` | Estrogen Receptor |
| ✅ `NR-ER-LBD_model.joblib` | ER Ligand Binding Domain |
| ✅ `NR-PPAR-gamma_model.joblib` | PPAR-gamma |
| ✅ `SR-ARE_model.joblib` | Antioxidant Response Element |
| ✅ `SR-ATAD5_model.joblib` | DNA 손상 |
| ✅ `SR-HSE_model.joblib` | Heat Shock Element |
| ✅ `SR-MMP_model.joblib` | 미토콘드리아 막전위 |
| ✅ `SR-p53_model.joblib` | p53 경로 |
| ✅ `imputer.joblib` | 공통 imputer |

---

## 4. HTML 템플릿 → 기능 매핑

| HTML 템플릿 | 라우터 | 관련 모델/스크립트 |
|---|---|---|
| `project_detail.html` | `routers/projects.py` | PK + Tox21 + LD50 모델 전체 |
| `project_results.html` | `routers/projects.py` | PK + Tox21 + LD50 + mPBPK 엔진 |
| `create_cohort.html` | `routers/cohorts.py` | — (폼만 표시) |
| `cohort_detail.html` | `routers/cohorts.py` | mPBPK 엔진 (`mpbpk_engine.py`) |
| `ind_generator.html` | `routers/ind_agent.py` | LLM (GPT-4o mini) — 모델 직접 미사용 |
| `ind_fda1571.html` | `routers/ind_agent.py` | LLM — 모델 직접 미사용 |
| `dashboard.html` 외 기타 | `routers/dashboard.py`, `auth.py` | 모델 직접 미사용 |

---

## 5. 전체 요약

| 구분 | 앱에서 사용 ✅ | 앱 외부에서만 사용 📦 | 미완성/미사용 ❌ |
|---|---|---|---|
| **pksmart 스크립트** | `features.py`, `models.py`, `mpbpk_engine.py`, `parse_cyp2d6.py` (4개) | `batch_simulator.py`, `monte_carlo_simulator.py`, `recommendation_engine.py`, `safety_calculator.py`, `types.py` (5개) | `mpbpk_ml.py` (1개, placeholder) |
| **models 폴더** | 43개 전부 사용 | — | — |
