"""
pyxidis/types.py — 공유 데이터 타입 정의
==========================================
IVIVE, QSAR, Toxicophore, Safety 등 여러 분석 모듈에서 공통으로 사용하는
데이터 클래스(dataclass)와 열거형(Enum)을 한 곳에 모아 관리합니다.

이 파일을 분리한 이유:
- 순환 참조(circular import) 방지
- 모듈 간 느슨한 결합(loose coupling) 유지
- recommendation_engine.py 등이 무거운 모듈을 import하지 않고 타입만 참조 가능
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from enum import Enum


# =============================================================================
# 열거형(Enum) 정의
# =============================================================================

class DrugType(Enum):
    """약물의 분류 유형"""
    SMALL_MOLECULE = "Small Molecule"  # 저분자 화합물 (합성의약품)
    ANTIBODY = "Antibody"              # 항체 의약품 (바이오의약품)
    UNKNOWN = "Unknown"                # 분류 불명


class OverallRisk(Enum):
    """약물의 전체 위험도 등급"""
    LOW = "Low Risk"           # 낮은 위험
    MODERATE = "Moderate Risk" # 중등도 위험
    HIGH = "High Risk"         # 높은 위험
    CRITICAL = "Critical Risk" # 심각한 위험 (개발 중단 고려)
    UNKNOWN = "Unknown"        # 평가 불가


class RiskLevel(Enum):
    """개별 분석 항목의 위험 수준"""
    SAFE = "Safe"                # 안전 범위
    MODERATE = "Moderate Risk"   # 주의 필요
    CONCERN = "High Concern"     # 심각한 우려
    UNKNOWN = "Unknown"          # 평가 불가


class ToxicityType(Enum):
    """독성 유형 분류 (독성 경고 패턴 분류에 사용)"""
    HEPATOTOXICITY = "Hepatotoxicity"          # 간독성
    CARDIOTOXICITY = "Cardiotoxicity"          # 심장독성
    GENOTOXICITY = "Genotoxicity"              # 유전독성
    SKIN_SENSITIZATION = "Skin Sensitization"  # 피부 감작성
    THYROID_TOXICITY = "Thyroid Toxicity"      # 갑상선 독성
    REACTIVE_METABOLITE = "Reactive Metabolite" # 반응성 대사체 형성
    GENERAL = "General Toxicity"               # 일반 독성


# =============================================================================
# 데이터 클래스(Dataclass) 정의
# =============================================================================

@dataclass
class SafetyResult:
    """
    안전성 마진 계산 결과 (safety_calculator.py 출력)

    약물의 치료 농도(Cmax)와 독성 농도(IC50) 간의 안전 범위를 나타냅니다.
    안전성 마진이 클수록 치료 안전성이 높습니다.
    """
    safety_margin: float        # 안전성 마진 (IC50 / Cmax, 클수록 안전)
    risk_level: RiskLevel       # 위험 수준 (Safe / Moderate / High Concern)
    risk_color: str             # UI 표시용 색상 코드 (예: "#28a745")
    IC50_uM: float              # 세포 독성 농도 (μM)
    Cmax_uM: float              # 최고 혈중 농도 (μM)
    margin_to_safe: float       # 안전 기준까지 남은 마진
    therapeutic_index: float    # 치료 지수 (LD50 / ED50)
    recommendation: str         # 개발 진행에 대한 권고 문자열

    def to_dict(self) -> Dict:
        """딕셔너리로 변환 (JSON 직렬화 및 API 응답에 사용)"""
        return {
            "safety_margin": self.safety_margin,
            "risk_level": self.risk_level.value,
            "risk_color": self.risk_color,
            "IC50_uM": self.IC50_uM,
            "Cmax_uM": self.Cmax_uM,
            "margin_to_safe": self.margin_to_safe,
            "therapeutic_index": self.therapeutic_index,
            "recommendation": self.recommendation,
        }


@dataclass
class IVIVEResult:
    """
    In Vitro to In Vivo Extrapolation 계산 결과 (ivive_calculator.py 출력)

    세포 실험(in vitro) 내인성 청소율(CLint)을 체내(in vivo) PK 파라미터로 변환합니다.
    Well-Stirred 모델 기반으로 간 초회통과효과를 반영합니다.
    """
    CLint_uL_min_mg: float  # 입력된 내인성 청소율 (μL/min/mg protein)
    CLint_scaled: float     # 전신 스케일로 환산된 CLint (mL/min)
    CLh: float              # 간 청소율 (mL/min)
    CLh_per_kg: float       # 체중 보정 간 청소율 (mL/min/kg)
    extraction_ratio: float # 간 추출률 (0~1, 높을수록 초회통과 많음)
    half_life_hr: float     # 반감기 추정값 (시간)
    Cmax_uM: float          # 최고 혈중 농도 추정값 (μM)
    AUC: float              # 곡선하면적 (μM·hr, 총 약물 노출량)
    model_used: str = "well_stirred"  # 사용된 PK 모델 이름

    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            "CLint_input": self.CLint_uL_min_mg,
            "CLint_scaled": self.CLint_scaled,
            "CLh": self.CLh,
            "CLh_per_kg": self.CLh_per_kg,
            "extraction_ratio": self.extraction_ratio,
            "half_life_hr": self.half_life_hr,
            "Cmax_uM": self.Cmax_uM,
            "AUC": self.AUC,
            "model": self.model_used,
        }


@dataclass
class ToxicophorePattern:
    """
    독성단(Toxicophore) 구조 정의 (toxicophore_analyzer.py 사용)

    SMARTS 패턴으로 정의된 화학 구조 단위로, 특정 독성을 유발할 가능성이 있는
    작용기 또는 부분 구조를 나타냅니다.
    """
    name: str                        # 패턴 이름 (예: "Michael Acceptor")
    smarts: str                      # SMARTS 구조 패턴 문자열
    toxicity_types: List[ToxicityType]  # 유발 가능한 독성 유형 목록
    severity: int                    # 위험도 점수 (1~10)
    description: str                 # 패턴 설명
    reference: str = ""              # 참고문헌 (빈 문자열 가능)


@dataclass
class ToxicophoreMatch:
    """
    분자에서 발견된 독성단 매칭 결과 (toxicophore_analyzer.py 사용)

    특정 ToxicophorePattern이 입력 분자의 어느 원자에 매칭됐는지 기록합니다.
    """
    pattern: ToxicophorePattern          # 매칭된 패턴 정의
    atom_indices: List[Tuple[int, ...]]  # 매칭된 원자 인덱스 목록
    count: int                           # 해당 패턴의 출현 횟수


@dataclass
class ToxicophoreResult:
    """
    독성단 분석 종합 결과

    SMILES 입력에 대해 알려진 독성단 패턴을 스캔한 결과를 담습니다.
    """
    smiles: str                                          # 입력 SMILES 문자열
    is_valid: bool = True                                # SMILES 유효성
    matches: List[ToxicophoreMatch] = field(default_factory=list)  # 발견된 패턴 목록
    total_alerts: int = 0                                # 총 경고 수
    toxicity_risk: str = "Low"                           # 위험 등급 문자열
    risk_score: float = 0.0                              # 위험 점수 (0~10)
    found_patterns: List[str] = field(default_factory=list)  # 발견된 패턴 이름 목록
    toxicity_types_found: List[str] = field(default_factory=list)  # 독성 유형 목록
    recommendations: List[str] = field(default_factory=list)  # 구조 개선 권고사항

    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            "smiles": self.smiles,
            "is_valid": self.is_valid,
            "total_alerts": self.total_alerts,
            "toxicity_risk": self.toxicity_risk,
            "risk_score": self.risk_score,
            "found_patterns": self.found_patterns,
            "toxicity_types": self.toxicity_types_found,
            "recommendations": self.recommendations,
        }


@dataclass
class QSARPrediction:
    """
    QSAR 모델 예측 결과 (qsar_predictor.py 사용)

    구조-활성 관계(QSAR) 모델로 예측한 특정 독성 엔드포인트의 결과입니다.
    Applicability Domain(AD) 평가를 통해 예측 신뢰도도 함께 제공합니다.
    """
    smiles: str                              # 입력 SMILES
    is_valid: bool = True                    # 분자 유효성
    prediction: int = 0                      # 예측 라벨 (0: 음성, 1: 양성)
    probability: float = 0.0                 # 양성 예측 확률 (0~1)
    in_ad: bool = True                       # Applicability Domain 내 여부
    leverage: float = 0.0                    # Williams plot 레버리지 값
    molecular_weight: float = 0.0            # 분자량 (Da)
    descriptors: Dict[str, float] = field(default_factory=dict)  # 사용된 분자 기술자
    model_endpoint: str = "general"          # 예측 엔드포인트 이름
    confidence: str = "High"                 # 예측 신뢰도 (High/Medium/Low)

    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            "smiles": self.smiles,
            "is_valid": self.is_valid,
            "prediction": self.prediction,
            "probability": self.probability,
            "in_ad": self.in_ad,
            "leverage": self.leverage,
            "molecular_weight": self.molecular_weight,
            "model_endpoint": self.model_endpoint,
            "confidence": self.confidence,
        }


@dataclass
class MonteCarloResult:
    """
    몬테카를로 인구 시뮬레이션 결과 (monte_carlo_simulator.py 출력)

    가상 환자 집단에서 약동학적 변동성을 시뮬레이션한 통계 요약입니다.
    CYP2D6 유전형 분포를 반영하여 인종별 대사 차이를 포착합니다.
    """
    cmax_mean: float          # 평균 최고 혈중 농도 (ng/mL)
    cmax_std: float           # Cmax 표준편차
    cmax_p95: float           # Cmax 95번째 백분위수 (고노출 환자 기준)
    sm_mean: float            # 평균 안전성 마진
    sm_p5: float              # 안전성 마진 5번째 백분위수 (최악 케이스)
    pct_high_exposure: float  # 고노출 위험군 비율 (%)
    phenotypes: Dict[str, float]  # 대사형 표현형 분포 {PM/IM/NM/UM: 비율}
    # 개별 시뮬레이션 배열은 경량성 유지를 위해 생략

    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            "cmax_mean": self.cmax_mean,
            "cmax_p95": self.cmax_p95,
            "sm_mean": self.sm_mean,
            "sm_p5": self.sm_p5,
            "pct_high_exposure": self.pct_high_exposure,
            "phenotypes": self.phenotypes
        }


@dataclass
class DrugSafetyResult:
    """
    약물 안전성 종합 평가 결과 (drug_safety_service.py 출력)

    단일 약물에 대해 IVIVE, 안전성 마진, 독성단, QSAR, 몬테카를로 시뮬레이션
    결과를 취합하여 전체적인 위험 수준을 평가한 통합 결과입니다.
    """
    drug_name: str                     # 약물 이름
    smiles: str                        # 입력 SMILES 문자열
    drug_type: DrugType                # 약물 유형 (소분자/항체)
    molecular_weight: float            # 분자량 (Da)
    overall_risk: OverallRisk          # 종합 위험 등급
    overall_score: float               # 종합 위험 점수 (0~100)
    overall_recommendation: str        # 종합 권고사항

    # 개별 분석 모듈 결과 (미실행 시 None)
    ivive_result: Optional[IVIVEResult] = None
    safety_result: Optional[SafetyResult] = None
    toxicophore_result: Optional[ToxicophoreResult] = None
    qsar_predictions: Dict[str, QSARPrediction] = field(default_factory=dict)
    monte_carlo_result: Optional[MonteCarloResult] = None

    # 경고 메시지 목록
    critical_alerts: List[str] = field(default_factory=list)  # 즉시 개발 중단 고려
    warnings: List[str] = field(default_factory=list)          # 주의 필요
    notes: List[str] = field(default_factory=list)             # 참고 정보

    analysis_components: List[str] = field(default_factory=list)  # 실행된 분석 이름 목록

    def to_dict(self) -> Dict:
        """모든 하위 결과를 포함한 딕셔너리로 변환"""
        return {
            "drug_name": self.drug_name,
            "smiles": self.smiles,
            "drug_type": self.drug_type.value,
            "molecular_weight": self.molecular_weight,
            "overall_assessment": {
                "risk_level": self.overall_risk.value,
                "score": self.overall_score,
                "recommendation": self.overall_recommendation,
            },
            "ivive": self.ivive_result.to_dict() if self.ivive_result else None,
            "safety_margin": self.safety_result.to_dict() if self.safety_result else None,
            "toxicophore": self.toxicophore_result.to_dict() if self.toxicophore_result else None,
            "qsar_predictions": {k: v.to_dict() for k, v in self.qsar_predictions.items()} if self.qsar_predictions else None,
            "monte_carlo": self.monte_carlo_result.to_dict() if self.monte_carlo_result else None,
            "alerts": {
                "critical": self.critical_alerts,
                "warnings": self.warnings,
                "notes": self.notes,
            },
            "analysis_components": self.analysis_components,
        }
