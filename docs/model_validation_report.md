# 🔬 PKSmart 모델 검증 분석 리포트

> `features.py`, `models.py` 및 관련 모델들의 **데이터 출처**, **학습 방법론**, **성능 검증** 분석 결과입니다.

---

## 1. PK 모델 (약동학 파라미터 예측)

### 📚 참고 논문

**PKSmart: an open-source computational model to predict intravenous pharmacokinetics of small molecules**
- 저자: Srijit Seal et al. (Broad Institute / AstraZeneca)
- 학술지: Journal of Cheminformatics, 2025
- 링크: [논문](https://link.springer.com/article/10.1186/s13321-025-01066-5)
- GitHub: [srijitseal/PKSmart](https://github.com/srijitseal/PKSmart)

### 📊 데이터 출처

| 데이터셋 | 파일 | 출처 | 화합물 수 |
|---|---|---|---|
| Human PK | [Human_PK_data.csv](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/data/Human_PK_data.csv) | Lombardo et al. (2018, 2021) — IV PK data | **1,283개** |
| Animal PK | [Animal_PK_data.csv](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/data/Animal_PK_data.csv) | Lombardo et al. (2021) — Rat/Dog/Monkey PK | **371개** |
| External Test | [External_test_315.csv](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/data/External_test_315.csv) | FDA novel drug approvals 2021-2022 + Yap et al. | **315개** |

### 🔧 학습 방법론

#### 논문의 방법론
```
1. SMILES 표준화 (RDKit + DimorphiteDL pH 7.4 양성자화)
2. 피처 생성: Morgan FP (2048bit) + Mordred descriptors
3. 피처 선택: Variance threshold(0.05) + pairwise correlation(>0.95) 제거
   → Human: 352 Mordred + 152 Morgan = 504 features
4. 학습: Random Forest (5×5 nested CV, grid search hyperparameter tuning)
5. 2-Stage Pipeline:
   Stage 1: Animal PK 예측 (구조 → rat/dog/monkey CL, VDss, fup)
   Stage 2: Human PK 예측 (구조 + animal PK predictions → human CL, VDss, fup, MRT, t½)
```

#### 우리 프로젝트의 구현 ([pksmart_train.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart_train.py))
```
1. SMILES 표준화 (RDKit, pH 양성자화는 주석 처리됨 ⚠️)
2. 피처 생성: Morgan FP (2048bit) + Mordred descriptors (전체)
3. 피처 선택: 없음 ⚠️ (variance threshold, correlation 제거 미적용)
   → ~2,048 Morgan + ~1,600 Mordred ≈ 3,648 features
4. 학습: RandomForestRegressor(n_estimators=100, random_state=42)
   → 하이퍼파라미터 튜닝 없음 ⚠️, nested CV 없음 ⚠️
5. 2-Stage Pipeline: ✅ 동일 구조
```

### ⚠️ 논문 vs 우리 구현 차이점

| 항목 | 논문 | 우리 구현 | 영향도 |
|---|---|---|---|
| pH 7.4 양성자화 | DimorphiteDL 적용 | 주석 처리 (미적용) | 🟡 중간 |
| 피처 선택 | Variance + Correlation 제거 | 없음 (전체 피처 사용) | 🔴 높음 |
| 최종 피처 수 | ~504 (Human) | ~3,648 | 🔴 과적합 위험 |
| Hyperparameter 튜닝 | Grid search (nested CV) | 기본값 사용 | 🟡 중간 |
| Cross-validation | 5×5 nested CV (25 folds) | 없음 (전체 데이터 학습) | 🔴 높음 |
| 평가 방식 | 25 fold 평가 + 외부 테스트셋 | 별도 평가 스크립트 (N=100 샘플) | 🔴 불충분 |
| 라이브러리 버전 | scikit-learn 1.1.1 | 프로젝트 venv 버전 (미확인) | 🟢 낮음 |

### 📈 성능 비교

#### 논문 보고 성능 (External Test Set, 315 compounds)

| 파라미터 | R² | GMFE | 2-Fold% | 3-Fold% |
|---|---|---|---|---|
| VDss | 0.39 | 2.46 | ~45% | ~62% |
| CL | 0.46 | 1.95 | ~50% | ~65% |
| fu | 0.26 | 4.12 | — | — |
| t½ | — | 3.31 | — | — |

#### 우리 기존 검증 결과 (validation/results, N=100, random split)

| 파라미터 | R² | RMSE | MAE |
|---|---|---|---|
| human_CL_mL_min_kg | **0.9123** ⚠️ | 0.2013 | 0.1538 |

> [!CAUTION]
> R² = 0.91은 **의심스럽게 높습니다**. 논문의 nested CV에서도 R² = 0.31 (CL)인데, 외부 테스트에서 0.46입니다. 우리 결과가 0.91이라는 것은 **학습 데이터에서 샘플링하여 평가**했을 가능성이 높습니다 (data leakage / overfitting).

---

## 2. LD50 모델 (급성 독성 예측)

### 📚 참고 논문/데이터

| 항목 | 상세 |
|---|---|
| **데이터셋** | LD50_Zhu — Therapeutics Data Commons (TDC) |
| **출처** | Harvard Dataverse (ID: 4267146) |
| **원논문** | Zhu et al. (2009) — *"Quantitative Structure Activity Relationship Modeling of Rat Acute Toxicity by Oral Exposure"* |
| **파일** | [ld50.csv](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/data/ld50.csv) |
| **화합물 수** | **~7,385개** |
| **타겟** | Rat oral LD50 (mg/kg) → log10(LD50+1) 회귀 |

> [!NOTE]
> LD50 모델은 PKSmart 논문과는 **별개**입니다. 이 모델은 TDC에서 공개한 벤치마크 데이터셋을 사용하며, Zhu et al. (2009)가 원 데이터를 처음 편찬했습니다.
> - 원논문: [DOI: 10.1021/tx800265h](https://doi.org/10.1021/tx800265h)

### 🔧 학습 방법론 ([pksmart_train_ld50.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart_train_ld50.py))

```
1. SMILES 표준화 (standardize_smiles)
2. 피처: Morgan FP (2048bit) + Mordred descriptors
3. 타겟 변환: y = log10(LD50 + 1)
4. Train/Test: 80/20 split (random_state=42)
5. 모델: RandomForestRegressor(n_estimators=100, max_depth=20)
6. GHS 독성 분류: Class I(≤5) ~ Class VI(>5000 mg/kg)
```

### 📈 기존 검증 결과

| 모델 | N | R² | RMSE | GMFE |
|---|---|---|---|---|
| LD50 | 100 | **0.7553** | 0.054 | 1.0978 |

> [!WARNING]
> N=100으로 검증 — 전체 테스트셋 (~1,477개)이 아닌 랜덤 서브셋만 사용. 80/20 split이므로 외부 검증 없음.

---

## 3. Tox21 모델 (환경 독성 예측)

### 📚 참고 논문/데이터

| 항목 | 상세 |
|---|---|
| **데이터셋** | Tox21 Challenge Dataset |
| **출처** | NIH Tox21 Data Challenge (2014), MoleculeNet 벤치마크 |
| **원논문** | Huang et al. (2016) — *"Tox21 Challenge to Build Predictive Models of Nuclear Receptor and Stress Response Pathways"* (Frontiers in Environmental Science) |
| **추가 참고** | Wu et al. (2018) — *"MoleculeNet: A Benchmark for Molecular Machine Learning"* (Chemical Science, RSC) |
| **파일** | [tox21.csv](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/data/tox21.csv) |
| **화합물 수** | **~7,800개** (다중 라벨, sparse) |
| **엔드포인트** | 12개 (NR-AR, NR-AhR, NR-ER, SR-ARE, SR-MMP, SR-p53 등) |

> [!NOTE]
> Tox21은 미국 NIH, EPA, FDA가 공동으로 진행한 독성 스크리닝 프로젝트입니다. 이 데이터는 qHTS (quantitative high-throughput screening) 기반이며, MoleculeNet을 통해 ML 벤치마크로 널리 사용됩니다.
> - 원논문: [DOI: 10.3389/fenvs.2015.00085](https://doi.org/10.3389/fenvs.2015.00085)
> - MoleculeNet: [DOI: 10.1039/C7SC02664A](https://doi.org/10.1039/C7SC02664A)

### 🔧 학습 방법론 ([pksmart_train_tox.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart_train_tox.py))

```
1. SMILES 표준화
2. 피처: Morgan FP (2048bit) + Mordred descriptors
3. Imputer: SimpleImputer(strategy='median')
4. 모델: RandomForestClassifier per endpoint
   - n_estimators=200, max_depth=15, min_samples_leaf=5
   - class_weight='balanced' (클래스 불균형 대응)
5. Train/Test split: 없음 (전체 데이터로 학습) ⚠️
```

### 📈 기존 검증 결과 (N=73~93, from random subset)

| 엔드포인트 | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|
| NR-AR | 0.9364 | 0.968 | 0.727 | 0.667 | 0.800 |
| NR-AR-LBD | 0.9639 | 0.988 | 0.800 | 1.000 | 0.667 |
| NR-AhR | 0.9710 | 0.938 | 0.828 | 0.706 | 1.000 |
| NR-Aromatase | **1.0000** | 0.986 | 0.857 | 0.750 | 1.000 |
| NR-ER | 0.9882 | 0.962 | 0.857 | 0.818 | 0.900 |
| NR-ER-LBD | 0.9715 | 0.989 | 0.909 | 1.000 | 0.833 |
| SR-p53 | **1.0000** | 0.989 | 0.933 | 0.875 | 1.000 |

> [!CAUTION]
> AUC = 1.0이 나온 엔드포인트가 있습니다. 이는 **학습 데이터에서 검증한 결과**로 보이며, 실제 일반화 성능과는 차이가 클 수 있습니다. MoleculeNet 벤치마크에서 Tox21 Random Forest의 일반적인 AUC는 **0.70–0.80** 수준입니다.

---

## 4. features.py 분석

### 파이프라인 비교

| 단계 | 논문 | [features.py](file:///c:/Users/User/Desktop/aivle/project/bigproject/PKSmart/pksmart/features.py) 구현 |
|---|---|---|
| 1. SMILES 표준화 | Cleanup → FragmentParent → Uncharge → **DimorphiteDL pH 7.4** | Cleanup → FragmentParent → Uncharge → ~~DimorphiteDL~~ (주석 처리) |
| 2. Morgan FP | Radius 2, 2048 bits | ✅ 동일 |
| 3. Mordred descriptors | 전체 생성 후 **피처 선택** 적용 | 전체 생성, 피처 선택 **없음** |
| 4. 결합 | 선택된 피처만 결합 (~504개) | 전체 결합 (~3,648개) |

> [!IMPORTANT]
> `features.py`의 핵심 이슈는 **피처 선택 미적용**입니다. 논문에서는 variance threshold + pairwise correlation 제거로 약 504개 피처만 사용하지만, 현재 구현은 ~3,648개 전체 피처를 사용하여 **과적합(overfitting)** 위험이 높습니다.

---

## 5. 종합 진단 및 권장사항

### 🔴 심각 이슈

1. **피처 선택 미적용** — `features.py`에서 논문의 variance threshold + correlation filter가 구현되지 않음
2. **학습 데이터 검증** — 기존 validation이 학습 데이터 서브셋에서 수행되어 실제 일반화 성능 미확인
3. **Tox21 train/test split 없음** — `pksmart_train_tox.py`에서 전체 데이터로 학습, 별도 테스트 없음

### 🟡 중요 이슈

4. **pH 7.4 양성자화 미적용** — `dimorphite_dl` 호출이 주석 처리됨
5. **Hyperparameter 튜닝 없음** — 논문은 grid search + nested CV, 우리는 기본값
6. **External test set 미활용** — `data/External_test_315.csv` 파일이 있지만 검증에 사용되지 않음

### ✅ 올바르게 구현된 부분

- 2-Stage Pipeline 구조 (Animal → Human)
- Morgan FP + Mordred descriptor 조합
- Random Forest 알고리즘 선택
- Log10 변환 (fup 제외)
- GHS 독성 분류 체계 (LD50)
- Tox21 클래스 불균형 대응 (`class_weight='balanced'`)
