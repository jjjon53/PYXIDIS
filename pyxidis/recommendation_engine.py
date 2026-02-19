"""
pyxidis/recommendation_engine.py — 임상 성공 확률(PoS) 추천 엔진
=================================================================
SafetyMarginCalculator의 안전성 평가 결과를 기반으로 임상 개발 전략을 추천합니다.

핵심 기능:
  1. PoS(Probability of Success) 계산 → 안전성 점수 + 위험 등급 패널티 기반
  2. 인구 집단별 위험 분석 → Monte Carlo 시뮬레이션 (MonteCarloSimulator)
  3. 최적 환자군 추천 → CYP2D6 표현형(PM/IM/EM/UM) 위험 기반
  4. 임상 개발 전략 도출 → 위험 수준에 따른 단계별 권고

PoS 등급:
  80% 이상: High PoS  → Phase 1 진행 권장 (Fast-track 가능)
  50~80%:  Medium PoS → 주의하여 진행 (강화된 심혈관/간 모니터링)
  50% 미만: Low PoS   → 개발 중단 권고 (구조 최적화 필요)

BigPro vs PYXIDIS 차이:
  - BigPro: QSAR Toxicophore + QSAR Consensus + Safety Margin 종합
  - PYXIDIS: SafetyMarginCalculator의 Safety Score만으로 계산 (경량화)

의존성:
  pyxidis.monte_carlo_simulator → 인구 집단 Monte Carlo 리스크 분석
  pyxidis.safety_calculator     → ComprehensiveSafetyResult, RiskLevel
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import warnings

# Import PYXIDIS dependencies (no QSAR)
from pyxidis.monte_carlo_simulator import MonteCarloSimulator, PopulationRisk
from pyxidis.safety_calculator import (
    SafetyMarginCalculator,
    ComprehensiveSafetyResult,
    RiskLevel,
)

warnings.filterwarnings("ignore")


class PoSCategory(Enum):
    HIGH = "High PoS (>80%)"
    MEDIUM = "Medium PoS (50-80%)"
    LOW = "Low PoS (<50%)"


@dataclass
class RecommendationResult:
    """추천 엔진 결과"""

    drug_name: str

    # 1. PoS (성공 확률)
    pos_probability: float  # 0.0 - 1.0
    pos_category: PoSCategory

    # 2. 인구 집단 분석
    population_risks: Dict[str, PopulationRisk]

    # 3. 최적 환자군 전략
    target_patient_group: str
    excluded_groups: List[str]

    # 4. 개발 전략 권고
    development_strategy: str

    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"  Clinical Recommendation: {self.drug_name}",
            "=" * 60,
            f"  PoS (Probability of Success): {self.pos_probability * 100:.1f}%",
            f"  Category: {self.pos_category.value}",
            "",
            f"  >>> Target Patient Group: {self.target_patient_group}",
        ]

        if self.excluded_groups:
            lines.append(f"  >>> Excluded Groups: {', '.join(self.excluded_groups)}")

        lines.append("")
        lines.append("  Development Strategy:")
        lines.append(f"    {self.development_strategy}")

        lines.append("")
        lines.append("  Population Risk Analysis:")
        for pop, risk in self.population_risks.items():
            lines.append(
                f"    - {pop}: {risk.recommendation} "
                f"(High Risk Ratio: {risk.high_risk_ratio * 100:.1f}%)"
            )

        lines.append("=" * 60)
        return "\n".join(lines)


class RecommendationEngine:
    """
    임상 성공 확률 예측 및 환자군 추천 엔진

    PYXIDIS 버전: QSAR/DrugSafetyService 의존성 없이
    SafetyMarginCalculator의 ComprehensiveSafetyResult만으로 분석
    """

    def __init__(self):
        self.mc_simulator = MonteCarloSimulator()

    def analyze(
        self,
        safety_result: ComprehensiveSafetyResult,
        drug_name: str = "Unknown",
        base_cmax_uM: float = 0.0,
        ic50_uM: float = 0.0,
    ) -> RecommendationResult:
        """
        ComprehensiveSafetyResult를 분석하여 추천 결과 생성

        Args:
            safety_result: SafetyMarginCalculator의 종합 평가 결과
            drug_name: 약물 이름
            base_cmax_uM: 기준 Cmax (Monte Carlo용)
            ic50_uM: IC50 (Monte Carlo용)

        Returns:
            RecommendationResult: 임상 개발 추천
        """
        # 1. PoS 계산 (Safety Margins 기반)
        pos = self._calculate_pos(safety_result)

        # 2. 인구 집단 분석 (Monte Carlo)
        # Cmax/IC50은 herg_safety에서 추출하거나 직접 전달
        if base_cmax_uM <= 0 and safety_result.herg_safety:
            base_cmax_uM = safety_result.herg_safety.Cmax_uM
        if ic50_uM <= 0 and safety_result.herg_safety:
            ic50_uM = safety_result.herg_safety.IC50_uM

        population_risks = {}
        if base_cmax_uM > 0 and ic50_uM > 0:
            population_risks = self.mc_simulator.analyze_population_risk(
                base_cmax=base_cmax_uM,
                ic50_uM=ic50_uM,
                n=2000,
            )

        # 3. 최적 환자군 및 전략 도출
        target_group, excluded, strategy = self._derive_strategy(
            pos, population_risks, safety_result
        )

        return RecommendationResult(
            drug_name=drug_name,
            pos_probability=pos,
            pos_category=self._get_pos_category(pos),
            population_risks=population_risks,
            target_patient_group=target_group,
            excluded_groups=excluded,
            development_strategy=strategy,
        )

    def _calculate_pos(self, result: ComprehensiveSafetyResult) -> float:
        """
        Probability of Success 계산 (Safety Margins 기반)

        Factors (QSAR 없이 Safety Margin만 사용):
        1. Overall Safety Score (0-100): 직접 사용
        2. Risk Level에 따른 패널티

        Note: BigPro 버전은 QSAR Toxicophore + QSAR Consensus를 추가로 사용했으나,
              PYXIDIS에서는 SafetyMarginCalculator의 Safety Score만 사용.
        """
        # Base: Overall Safety Score (already 0-100)
        base_score = result.overall_score

        # Risk Level Penalty (using RiskLevel Enum)
        risk_penalty = 0.0
        if result.overall_risk == RiskLevel.CONCERN:
            risk_penalty = 50.0
        elif result.overall_risk == RiskLevel.MODERATE:
            risk_penalty = 10.0
        # SAFE and UNKNOWN: no penalty

        final_score = max(0.0, base_score - risk_penalty)

        return max(0.0, min(1.0, final_score / 100.0))

    def _get_pos_category(self, pos: float) -> PoSCategory:
        if pos >= 0.8:
            return PoSCategory.HIGH
        elif pos >= 0.5:
            return PoSCategory.MEDIUM
        else:
            return PoSCategory.LOW

    def _derive_strategy(
        self,
        pos: float,
        pop_risks: Dict[str, PopulationRisk],
        result: ComprehensiveSafetyResult,
    ) -> tuple:
        """전략 도출 로직"""
        target_group = "All Comers"
        excluded = []
        strategy = ""

        # 1. Check Population Risks
        high_risk_pops = []
        for pop, risk in pop_risks.items():
            if risk.high_risk_ratio > 0.1:
                high_risk_pops.append(pop)

        # PM Risk Check: overall risk가 CONCERN이면 PM 위험
        pm_risky = result.overall_risk == RiskLevel.CONCERN

        if pm_risky and high_risk_pops:
            target_group = "Genotype Screened Population"
            excluded.append("CYP2D6 Poor Metabolizers (PM)")
            strategy += "Mandatory CYP2D6 genotyping required. Exclude PMs. "
        elif high_risk_pops:
            target_group = (
                f"Exclude High Risk Populations ({', '.join(high_risk_pops)})"
            )
            strategy += "Geographic/Ethnic restrictions recommended. "

        # 2. PoS based strategy
        if pos >= 0.8:
            strategy += "Proceed to Phase 1. Fast-track eligible."
        elif pos >= 0.5:
            strategy += (
                "Proceed with caution. Enhanced monitoring for cardiac/hepatic events."
            )
        else:
            strategy = (
                "STOP DEVELOPMENT. Structural optimization required "
                "to improve Safety Margin."
            )
            target_group = "None"

        return target_group, excluded, strategy


# =============================================================================
# Main (Test)
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Recommendation Engine Test (PYXIDIS - No QSAR)")
    print("=" * 60)

    # Create a ComprehensiveSafetyResult using SafetyMarginCalculator
    calc = SafetyMarginCalculator()

    # Test 1: Safe Drug
    print("\n>>> Case 1: Safe Drug (IC50=100, Cmax=1)")
    comp_result = calc.comprehensive_assessment(
        Cmax_uM=1.0, herg_IC50_uM=100.0, hepato_IC50_uM=200.0
    )
    print(f"  Safety Score: {comp_result.overall_score:.1f}")
    print(f"  Risk Level: {comp_result.overall_risk.value}")

    engine = RecommendationEngine()
    rec = engine.analyze(comp_result, drug_name="Safe-Drug-A")
    print(rec.summary())

    # Test 2: Risky Drug
    print("\n>>> Case 2: Risky Drug (IC50=5, Cmax=2)")
    comp_result2 = calc.comprehensive_assessment(
        Cmax_uM=2.0, herg_IC50_uM=5.0, hepato_IC50_uM=10.0
    )
    print(f"  Safety Score: {comp_result2.overall_score:.1f}")
    print(f"  Risk Level: {comp_result2.overall_risk.value}")

    rec2 = engine.analyze(comp_result2, drug_name="Risk-Drug-B")
    print(rec2.summary())
