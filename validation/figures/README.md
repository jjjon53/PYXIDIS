# 모델 검증 결과 그래프 (Validation Figures)

이 디렉토리는 `custom_model_validation_retry.py` 스크립트 실행 결과로 생성된 모델 검증 시각화 파일들을 포함합니다.

## 1. PK 내부 검증 (Internal Validation, N=1,283)
학습 데이터(Human PK) 전체를 대상으로 한 모델 성능 분석 결과입니다.
- `pk_internal_scatter_*.png`: **예측값 vs 실제값 산점도** (각 파라미터별)
- `pk_internal_fold_error_*.png`: **오차 배수(Fold Error)** 분포 히스토그램
- `pk_internal_cum_fold_*.png`: **누적 오차 곡선** (x배 오차 내 포함 비율)
- `pk_internal_residual_*.png`: **잔차(Residual) 분석** 그래프
- `pk_internal_feature_importance_CL.png`: **피처 중요도** (CL 모델 상위 15개 중요 변수)
- `pk_internal_2fold_summary.png`: 모든 파라미터별 **2-Fold 정확도 요약** 막대 그래프
- `pk_internal_vs_external.png`: **내부 검증 vs 외부 검증** 성능 비교 그래프

## 2. PK 외부 검증 (External Validation, N=315)
학습에 사용되지 않은 외부 데이터셋(Lombardo 315)을 사용한 일반화 성능 검증 결과입니다.
- `pk_external_scatter_*.png`: 외부 테스트셋에 대한 **예측값 vs 실제값 산점도**
- `pk_external_fold_error_*.png`: 외부 테스트셋 **오차 분포**
- `pk_external_ad_residuals.png`: **적용 영역(AD) 분석** (분자량/LogP에 따른 잔차 분포)

## 3. LD50 급성독성 검증
LD50 모델의 예측 성능과 독성 등급 분류 정확도를 분석한 결과입니다.
- `ld50_validation.png`: 3패널 요약 차트
  - (1) **예측값 vs 실제값** 산점도 (R², RMSE 포함)
  - (2) **잔차(Residual)** 그래프
  - (3) **GHS 독성 등급** 분류 혼동 행렬 (Confusion Matrix)

## 4. Tox21 환경독성 검증 (12개 엔드포인트)
Tox21 데이터셋의 12가지 독성 경로에 대한 분류 모델 성능입니다.
- `tox21_roc_curves.png`: 모든 엔드포인트의 **ROC 곡선**
- `tox21_heatmap.png`: 모델별 **성능 지표(AUC, Accuracy, F1) 히트맵**
- `tox21_confusion_matrices.png`: 모든 엔드포인트별 **혼동 행렬** (정오분류표)
