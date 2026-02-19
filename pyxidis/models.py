"""
pyxidis/models.py — PKSmart 머신러닝 파이프라인 래퍼
=====================================================
학습된 PKSmart Random Forest 모델(joblib)을 로드하고,
분자 기술자(features_df)를 입력받아 동물 및 인간 PK 파라미터를 예측합니다.

2단계(Two-Stage) 예측 파이프라인:
  1단계: 분자 기술자 → 동물(rat/dog/monkey) PK 예측
         - 예측 파라미터: CL (청소율), VDss (분포 용적), fup (비결합형 단백 비율)
  2단계: 분자 기술자 + 동물 PK 예측값 → 인간 PK 예측
         - 예측 파라미터: CL, VDss, fup, MRT, t½

모델 파일 위치: models/ 디렉터리
  - {species}_{param}_model.joblib   : Random Forest 모델
  - {species}_{param}_imputer.joblib : KNN Imputer (결측치 처리)
"""

import os
import joblib
import pandas as pd
import numpy as np


class PKSmartPipeline:
    """
    PKSmart 2단계 PK 예측 파이프라인

    동물 PK → 인간 PK 순서로 예측을 수행합니다.
    각 파라미터별로 독립된 RandomForest 모델 + KNN Imputer를 사용합니다.
    """

    def __init__(self, model_dir: str):
        """
        파이프라인 초기화 및 모델 로드

        Args:
            model_dir: joblib 모델 파일들이 저장된 디렉터리 경로
        """
        self.model_dir = model_dir

        self.models = {}    # {모델명: sklearn 모델 객체}
        self.imputers = {}  # {모델명: KNN Imputer 객체}

        # 지원하는 동물 종 목록
        self.species = ['rat', 'dog', 'monkey']

        # 동물 예측 대상 PK 파라미터
        self.params = ['CL_mL_min_kg', 'VDss_L_kg', 'fup']

        # 인간 예측 대상 PK 파라미터
        self.human_params = [
            'human_CL_mL_min_kg',   # 청소율 (mL/min/kg)
            'human_VDss_L_kg',       # 분포 용적 (L/kg)
            'human_fup',             # 혈장 비결합형 약물 비율
            'human_mrt',             # 평균 체류 시간 (hr)
            'human_thalf',           # 반감기 (hr)
        ]

        # 모델 파일 로드
        self._load_assets()

    def _load_assets(self):
        """
        동물 및 인간 모델과 Imputer를 순서대로 로드합니다.
        파일이 없는 경우 경고 메시지를 출력하고 계속 진행합니다.
        """
        # 동물 모델 로드
        for species in self.species:
            for param in self.params:
                name = f"{species}_{param}"
                self._load_single_asset(name)

        # 인간 모델 로드
        for param in self.human_params:
            self._load_single_asset(param)

    def _load_single_asset(self, name: str):
        """
        단일 모델 + Imputer 쌍을 로드합니다.

        Args:
            name: 모델 파일 이름 접두사 (예: "rat_CL_mL_min_kg")
        """
        model_path = os.path.join(self.model_dir, f"{name}_model.joblib")
        imputer_path = os.path.join(self.model_dir, f"{name}_imputer.joblib")

        if os.path.exists(model_path):
            self.models[name] = joblib.load(model_path)
        else:
            print(f"[경고] 모델 파일 없음: {model_path}")

        if os.path.exists(imputer_path):
            self.imputers[name] = joblib.load(imputer_path)
        else:
            print(f"[경고] Imputer 파일 없음: {imputer_path}")

    def predict_animal_pk(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        분자 기술자로부터 동물 3종(rat/dog/monkey)의 PK 파라미터를 예측합니다.

        Args:
            features_df: 분자 기술자 DataFrame (행: 화합물, 열: 기술자)

        Returns:
            pd.DataFrame: 동물 PK 예측값 DataFrame
                          열 이름 형식: "{species}_{param}" (예: "rat_CL_mL_min_kg")
        """
        # sklearn 열 이름 오류 방지: 열 이름을 문자열로 강제 변환
        features_df.columns = features_df.columns.astype(str)
        predictions = {}

        for species in self.species:
            for param in self.params:
                name = f"{species}_{param}"

                if name in self.models and name in self.imputers:
                    model = self.models[name]
                    imputer = self.imputers[name]

                    try:
                        # 수치형 컬럼만 선택 (문자열/범주형 기술자 제외)
                        X = features_df.select_dtypes(include=[np.number])

                        # KNN Imputer로 결측치 처리 후 예측
                        X_imputed = imputer.transform(X)
                        preds = model.predict(X_imputed)
                        predictions[name] = preds

                    except Exception as e:
                        print(f"[오류] {name} 예측 실패: {e}")
                        predictions[name] = np.zeros(len(features_df))  # 실패 시 0으로 채움
                else:
                    # 모델 또는 Imputer가 없는 경우 0으로 채움
                    predictions[name] = np.zeros(len(features_df))

        return pd.DataFrame(predictions)

    def predict_human_pk(
        self,
        features_df: pd.DataFrame,
        animal_preds_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        분자 기술자 + 동물 PK 예측값을 결합하여 인간 PK 파라미터를 예측합니다.

        Args:
            features_df: 분자 기술자 DataFrame
            animal_preds_df: predict_animal_pk()의 출력 DataFrame

        Returns:
            pd.DataFrame: 인간 PK 예측값 DataFrame
                          열 이름 형식: "human_{param}" (예: "human_CL_mL_min_kg")

        Note:
            동물 PK 예측값을 인간 예측 모델의 피처로 사용합니다 (Two-Stage 방식).
            이는 동물→인간 스케일링(PK scaling) 대신 데이터 기반 학습을 활용합니다.
        """
        # 수치형 분자 기술자 + 동물 PK 예측값을 수평 결합
        combined_df = pd.concat([
            features_df.select_dtypes(include=[np.number]).reset_index(drop=True),
            animal_preds_df.reset_index(drop=True)
        ], axis=1)

        # 열 이름 문자열 변환 (sklearn 하위 버전 호환)
        combined_df.columns = combined_df.columns.astype(str)

        results = {}
        for param in self.human_params:
            if param in self.models and param in self.imputers:
                model = self.models[param]
                imputer = self.imputers[param]

                try:
                    X_imputed = imputer.transform(combined_df)
                    preds = model.predict(X_imputed)
                    results[param] = preds
                except Exception as e:
                    import traceback
                    print(f"[오류] {param} 예측 실패: {e}")
                    traceback.print_exc()
                    results[param] = np.zeros(len(features_df))
            else:
                results[param] = np.zeros(len(features_df))

        return pd.DataFrame(results)

    def run_pipeline(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        분자 기술자 입력 → 동물 + 인간 PK 예측 전체 파이프라인 실행

        Args:
            features_df: 분자 기술자 DataFrame

        Returns:
            pd.DataFrame: 동물 PK + 인간 PK 예측값이 합쳐진 DataFrame
        """
        # 1단계: 동물 PK 예측
        animal_preds = self.predict_animal_pk(features_df)

        # 2단계: 동물 예측값을 피처로 활용하여 인간 PK 예측
        human_preds = self.predict_human_pk(features_df, animal_preds)

        # 결과 통합 (행: 화합물, 열: 전체 PK 파라미터)
        return pd.concat([animal_preds, human_preds], axis=1)
