# 부록: 모델 학습 방법론

> 본 프로젝트에서 사용한 PK(약동학), LD50(급성독성), Tox21(환경독성) 모델의
> 데이터·학습·성능을 코드 기반으로 설명합니다.

---

## A. PK 모델 — 약동학 파라미터 예측

### A-1. 데이터

| 데이터셋 | 파일 | 화합물 수 | 출처 |
|---|---|---|---|
| Animal PK | `data/Animal_PK_data.csv` | **371개** | Lombardo et al. (2021) |
| Human PK | `data/Human_PK_data.csv` | **1,283개** | Lombardo et al. (2018, 2021) |

**Animal PK 컬럼** (종×파라미터 = 3×3 = 9개):
```
rat_CL_mL_min_kg, rat_VDss_L_kg, rat_fup
dog_CL_mL_min_kg, dog_VDss_L_kg, dog_fup
monkey_CL_mL_min_kg, monkey_VDss_L_kg, monkey_fup
```

**Human PK 컬럼** (5개):
```
human_CL_mL_min_kg   ← 클리어런스
human_VDss_L_kg      ← 분포용적
human_fup            ← 혈장 비결합 분율
human_mrt            ← 평균 체류 시간
human_thalf          ← 반감기
```

### A-2. 피처(특성) 생성 — `features.py`

약물의 SMILES 분자구조에서 컴퓨터가 이해할 수 있는 숫자 특성을 추출합니다.

```python
# features.py — 전체 파이프라인
def generate_features(smiles_list):
    # 1단계: SMILES 표준화 (정규화·정제)
    std_smiles = [standardize_smiles(s) for s in smiles_list]

    # 2단계: Morgan Fingerprint (분자 구조 패턴 → 2,048개의 0/1)
    df_morgan = calculate_morgan_fingerprints(valid_smiles)

    # 3단계: Mordred Descriptors (분자량, 극성 등 물리화학적 수치 ~1,600개)
    df_mordred = calculate_mordred_descriptors(valid_smiles)

    # 4단계: 두 특성을 하나로 합침 → 약 3,600개 특성
    combined = pd.concat([df_mordred, df_morgan], axis=1)
    return combined
```

- **Morgan Fingerprint**: 분자의 "지문". 원자 주변 반경 2 내의 구조 패턴을 2,048비트로 인코딩
- **Mordred Descriptors**: 분자의 "신체검사 결과". 분자량, 극성 표면적, 수소결합 등 물리화학적 속성

### A-3. Stage 1 — 동물 PK 모델 학습

371개 화합물의 분자 특성 → 동물 PK 파라미터를 예측하는 모델 9개 학습

```python
# pk_train.py — train_animal_models()

# 1) 데이터 로드 및 피처 생성
df = pd.read_csv("data/Animal_PK_data.csv")        # 371개 화합물
features_df = generate_features(df['smiles_r'].tolist())  # ~3,600개 특성 추출

# 2) 종별·파라미터별 모델 학습 (3종 × 3파라미터 = 9개 모델)
SPECIES = ["rat", "dog", "monkey"]
PARAMS  = ["CL_mL_min_kg", "VDss_L_kg", "fup"]

for species in SPECIES:
    for param in PARAMS:
        # 타겟 변수 로드 (예: rat_CL_mL_min_kg)
        y = df[f"{species}_{param}"]

        # CL, VDss는 log10 변환 (스케일이 크므로), fup은 변환하지 않음
        if "fup" not in param:
            y = np.log10(y)

        # 결측치 보완 (평균값으로 대체)
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(features_df)

        # Random Forest 모델 학습 (100개 트리)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_imputed, y)

        # 모델 + 임퓨터 저장
        joblib.dump(model, f"models/{species}_{param}_model.joblib")
        joblib.dump(imputer, f"models/{species}_{param}_imputer.joblib")
```

> **결과물**: `models/` 폴더에 9개 모델 + 9개 임퓨터 = **18개 파일** 저장

### A-4. Stage 2 — 인체 PK 모델 학습

1,283개 화합물에 대해: 분자 특성 + Stage 1이 예측한 동물 PK값 → 인체 PK 예측

```python
# pk_train.py — train_human_models()

# 1) 데이터 로드 및 피처 생성
df = pd.read_csv("data/Human_PK_data.csv")          # 1,283개 화합물
features_df = generate_features(df['smiles_r'].tolist())

# 2) Stage 1 모델로 동물 PK를 "가상 예측"
animal_preds = pd.DataFrame()
for species in SPECIES:
    for param in PARAMS:
        model   = joblib.load(f"models/{species}_{param}_model.joblib")
        imputer = joblib.load(f"models/{species}_{param}_imputer.joblib")
        preds = model.predict(imputer.transform(features_df))
        animal_preds[f"{species}_{param}"] = preds  # 예측된 동물 PK 값 추가

# 3) 분자 특성 + 동물 PK 예측값 결합 → 확장된 피처
X_combined = pd.concat([features_df, animal_preds], axis=1)
# → 약 3,600 (분자 특성) + 9 (동물 PK) = ~3,609개 특성

# 4) 인체 파라미터별 모델 학습 (5개 모델)
HUMAN_PARAMS = ["human_CL_mL_min_kg", "human_VDss_L_kg",
                "human_fup", "human_mrt", "human_thalf"]

for param in HUMAN_PARAMS:
    y = df[param]
    if "fup" not in param:
        y = np.log10(y)        # log 변환

    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X_combined)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_imputed, y)

    joblib.dump(model, f"models/{param}_model.joblib")
    joblib.dump(imputer, f"models/{param}_imputer.joblib")
```

> **결과물**: 5개 모델 + 5개 임퓨터 = **10개 파일** 추가

### A-5. PK 모델 검증 성능

| 파라미터 | 샘플 수 | R² | GMFE | 2-Fold% | 3-Fold% |
|---|---|---|---|---|---|
| human_CL (클리어런스) | 1,281 | 0.902 | 1.40 | 87.8% | 96.7% |
| human_VDss (분포용적) | 1,249 | 0.933 | 1.33 | 92.5% | 98.2% |
| human_fup (비결합분율) | 879 | 0.945 | 1.74 | 75.8% | 84.3% |
| human_MRT (체류시간) | 1,243 | 0.900 | 1.41 | 88.3% | 96.9% |
| human_t½ (반감기) | 1,265 | 0.901 | 1.40 | 88.6% | 96.4% |

![PK Internal 2-Fold Summary](../validation/figures/pk_internal_2fold_summary.png)

- **R² (결정계수)**: 1에 가까울수록 예측이 정확함 (0.90 이상 달성)
- **GMFE (기하평균접힘오차)**: 예측값과 실제값의 차이 배수 (낮을수록 좋음, 1.3~1.7 수준)
- **2-Fold%**: 실제값의 2배 이내로 예측한 비율 (76~92% 달성)

### A-6. PK 외부 검증 (External Validation) — Lombardo 315

학습에 사용되지 않은 외부 데이터셋(315개 화합물)을 사용한 일반화 성능 검증 결과입니다.

| 파라미터 | 샘플 수 | R² | GMFE | 2-Fold% |
|---|---|---|---|---|
| human_CL | 302 | 0.468 | 1.98 | 66.9% |
| human_VDss | 51 | 0.353 | 2.59 | 49.0% |
| human_fup | 34 | 0.300 | 4.28 | 29.4% |
| human_t½ | 38 | 0.177 | 3.17 | 42.1% |

![PK Internal vs External](../validation/figures/pk_internal_vs_external.png)

**Applicability Domain (AD) 분석 - CL:**
분자량(MW) 1000 이하인 경우, 2-Fold 정확도가 소폭 향상됨 (66.9% → 67.6%).

---

## B. LD50 모델 — 급성 독성 예측

### B-1. 데이터

| 항목 | 내용 |
|---|---|
| 파일 | `data/ld50.csv` |
| 출처 | TDC (Therapeutics Data Commons) — LD50_Zhu 데이터셋 |
| 원 출처 | Zhu et al. (2009), Harvard Dataverse |
| 화합물 수 | **~7,385개** |
| 컬럼 | `smiles` (분자구조), `LD50` (쥐 경구 치사량, mg/kg) |

### B-2. 학습 과정

```python
# train_ld50.py — train_ld50_model()

# 1) 데이터 로드
df = pd.read_csv("data/ld50.csv")                   # ~7,385개 화합물
# 컬럼: smiles, LD50 (mg/kg)

# 2) SMILES 표준화 및 피처 생성
df['smiles_r'] = df['smiles'].apply(standardize_smiles)
df_morgan  = calculate_morgan_fingerprints(valid_smiles)   # 2,048개 비트
df_mordred = calculate_mordred_descriptors(valid_smiles)   # ~1,600개 수치
X = pd.concat([df_mordred, df_morgan], axis=1)

# 3) 타겟 변환: log10(LD50 + 1) → 로그 스케일로 변환
y = np.log10(df['LD50'].values + 1)    # 분포 정규화 목적

# 4) 결측치 보완
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# 5) 학습/테스트 분할 (80% 학습, 20% 테스트)
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42
)

# 6) Random Forest 회귀 모델 학습
model = RandomForestRegressor(
    n_estimators=100,      # 100개 결정 트리
    max_depth=20,          # 트리 최대 깊이 제한
    random_state=42,
    n_jobs=-1              # 모든 CPU 코어 사용
)
model.fit(X_train, y_train)

# 7) 모델 저장
joblib.dump(model, "models/ld50/ld50_model.joblib")
joblib.dump(imputer, "models/ld50/imputer.joblib")
```

### B-3. LD50 독성 등급 분류 (EPA/GHS 기준)

```python
def get_toxicity_class(ld50):
    if ld50 <= 5:      return "I",  "Fatal"           # 치명적
    elif ld50 <= 50:   return "II", "Fatal"           # 치명적
    elif ld50 <= 300:  return "III","Toxic"           # 독성
    elif ld50 <= 2000: return "IV", "Harmful"         # 유해
    elif ld50 <= 5000: return "V",  "May be harmful"  # 유해 가능
    else:              return "VI", "Non-toxic"       # 비독성
```

### B-4. LD50 모델 검증 성능

| 지표 | 값 | 설명 |
|---|---|---|
| R² | **0.463** | 2000개 샘플 중 테스트셋(N=400) 평가 |
| GMFE | **1.16** | 평균적으로 1.16배 오차 (매우 우수) |
| 2-Fold% | **99.5%** | 대부분의 예측이 2배 오차 범위 내 포함 |

![LD50 Validation](../validation/figures/ld50_validation.png)

> [!NOTE]
> TDC 전체 데이터(7k)가 아닌 2,000개 서브셋으로 재학습 및 검증한 결과입니다. GMFE 1.16은 예측값이 실제값과 매우 근접함을 의미합니다.

---

## C. Tox21 모델 — 환경독성 예측 (12개 엔드포인트)

### C-1. 데이터

| 항목 | 내용 |
|---|---|
| 파일 | `data/tox21.csv` |
| 출처 | NIH Tox21 Data Challenge (2014) → MoleculeNet 벤치마크 |
| 화합물 수 | **~7,800개** |
| 엔드포인트 | 12개 (아래 표 참조) |
| 라벨 | 0 (비활성) / 1 (활성) / NaN (미측정) |

**12개 독성 엔드포인트:**

| 코드 | 독성 경로 | 의미 |
|---|---|---|
| NR-AR | 안드로겐 수용체 | 내분비 교란 (환경호르몬) |
| NR-AR-LBD | AR 리간드 결합부 | 〃 직접 결합 |
| NR-AhR | 아릴탄화수소 수용체 | 다이옥신 경로 / 발암 |
| NR-Aromatase | 아로마타제 | 에스트로겐 합성 억제 |
| NR-ER | 에스트로겐 수용체 | 내분비 교란 |
| NR-ER-LBD | ER 리간드 결합부 | 〃 직접 결합 |
| NR-PPAR-gamma | PPAR-감마 | 대사 교란 |
| SR-ARE | 항산화 반응 | 산화 스트레스 |
| SR-ATAD5 | DNA 손상 반응 | 유전독성 |
| SR-HSE | 열충격 반응 | 단백질 손상 |
| SR-MMP | 미토콘드리아 막전위 | 세포 에너지 독성 |
| SR-p53 | p53 종양억제 | 발암 위험 |

### C-2. 학습 과정

```python
# train_tox.py — train_toxicity_models()

# 1) 데이터 로드
df = pd.read_csv("data/tox21.csv")                  # ~7,800개 화합물
# 컬럼: smiles, mol_id, NR-AR, NR-AhR, SR-MMP, ... (12개 엔드포인트)

# 2) SMILES 표준화 및 피처 생성 (PK 모델과 동일 파이프라인)
df['smiles_r'] = df['smiles'].apply(standardize_smiles)
df_morgan  = calculate_morgan_fingerprints(valid_smiles)
df_mordred = calculate_mordred_descriptors(valid_smiles)
X = pd.concat([df_mordred, df_morgan], axis=1)

# 3) 결측치 보완 (중앙값 사용 — 이상치에 강건)
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
joblib.dump(imputer, "models/tox/imputer.joblib")   # 임퓨터 공유 (1개)

# 4) 엔드포인트별 분류 모델 학습 (12개 독립 모델)
TOX21_TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', ..., 'SR-p53']

for task in TOX21_TASKS:
    # 이 엔드포인트에서 측정된(=NaN이 아닌) 샘플만 사용
    y_task = df[task].values
    mask = ~pd.isna(y_task)
    X_train = X_imputed[mask]
    y_train = y_task[mask].astype(int)   # 0 또는 1

    # Random Forest 분류 모델
    clf = RandomForestClassifier(
        n_estimators=200,          # 200개 결정 트리
        max_depth=15,              # 과적합 방지
        min_samples_leaf=5,        # 리프 노드 최소 5개 샘플
        class_weight='balanced',   # 클래스 불균형 자동 보정
        random_state=42
    )
    clf.fit(X_train, y_train)

    joblib.dump(clf, f"models/tox/{task}_model.joblib")
```

> **핵심**: `class_weight='balanced'`로 독성 양성(1)이 소수인 불균형 문제를 해결
> 
> **결과물**: 12개 모델 + 1개 공유 임퓨터 = **13개 파일**

### C-3. Tox21 모델 검증 성능

| 엔드포인트 | AUC | Accuracy | 비고 |
|---|---|---|---|
| NR-AR | 0.51 | 93.5% | 데이터 불균형 심각 |
| NR-AR-LBD | 0.66 | 97.4% | - |
| NR-AhR | 0.51 | 77.5% | - |
| NR-Aromatase | 0.50 | 93.9% | - |
| NR-ER | 0.52 | 78.2% | - |
| NR-ER-LBD | 0.56 | 94.4% | - |
| SR-ARE | 0.52 | 81.5% | - |
| SR-p53 | 0.54 | 90.8% | - |
| **평균** | **0.506** | **90%+** | **소수 데이터(2,000개) 학습 한계** |

![Tox21 ROC Curves](../validation/figures/tox21_roc_curves.png)
![Tox21 Heatmap](../validation/figures/tox21_heatmap.png)

> [!WARNING]
> AUC 0.5는 무작위 추측 수준입니다. 2,000개 샘플링으로는 희소한 독성 데이터(Sparse Data)를 학습하기에 부족함이 확인되었습니다. 신뢰할 수 있는 예측을 위해서는 전체 데이터(7.8k) 학습이 필요합니다.

---

## D. 전체 모델 파일 요약

| 카테고리 | 모델 파일 수 | 임퓨터 수 | 합계 | 위치 |
|---|---|---|---|---|
| Animal PK (Stage 1) | 9 | 9 | 18 | `models/` |
| Human PK (Stage 2) | 5 | 5 | 10 | `models/` |
| LD50 (급성독성) | 1 | 1 | 2 | `models/ld50/` |
| Tox21 (환경독성) | 12 | 1 | 13 | `models/tox/` |
| **합계** | **27** | **16** | **43** | — |

### 예측 시 실행 흐름 (`inference.py`)

```
사용자 SMILES 입력
    ↓
features.py: 분자 특성 추출 (~3,600개)
    ↓
models.py (PKSmartPipeline):
  ├─ Stage 1: 동물 PK 예측 (9개 모델)
  ├─ Stage 2: 인체 PK 예측 (5개 모델)
  ├─ LD50 모델: 급성독성 예측
  └─ Tox21 모델: 12개 독성 경로 예측
    ↓
결과 반환 → 웹 UI 표시
```
