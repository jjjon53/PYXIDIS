"""
app/models.py — SQLAlchemy ORM 데이터베이스 모델 정의
=====================================================
애플리케이션의 모든 테이블 구조를 정의합니다.

테이블 구성:
  - users        : 사용자 계정 (이메일/비밀번호)
  - projects     : 프로젝트 (약물 개발 프로젝트 단위)
  - predictions  : SMILES 기반 PK/독성 예측 결과
  - cohorts      : 코호트 시뮬레이션 설정 & 결과
  - ind_reports  : 생성된 IND 신청서 메타데이터

관계:
  User 1:N Project 1:N Prediction
                       Cohort
                       INDReport
"""

from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Integer,
    String,
    Float,
    DateTime,
    Text,
    JSON,
)
from sqlalchemy.orm import relationship, deferred
from datetime import datetime
from .database import Base


class User(Base):
    """
    사용자 계정 테이블

    회원가입 시 생성되며, 이메일과 해시된 비밀번호를 저장합니다.
    소프트 삭제(soft delete) 대신 is_active 플래그로 비활성화합니다.
    """
    __tablename__ = "users"

    id             = Column(Integer, primary_key=True, index=True)
    email          = Column(String, unique=True, index=True)   # 로그인 ID (중복 불가)
    hashed_password = Column(String)                            # bcrypt 해시된 비밀번호
    is_active      = Column(Boolean, default=True)             # 계정 활성 여부
    created_at     = Column(DateTime, default=datetime.utcnow) # 가입 일시 (UTC)

    # 이 사용자가 소유한 프로젝트 목록 (back_populates로 양방향 관계)
    projects = relationship("Project", back_populates="owner")


class Project(Base):
    """
    프로젝트 테이블

    약물 개발 프로젝트 단위로, 여러 예측(Prediction)과 코호트(Cohort)를 포함합니다.
    삭제된 프로젝트는 실제 삭제하지 않고 is_deleted=True로 숨깁니다(소프트 삭제).
    """
    __tablename__ = "projects"

    id          = Column(Integer, primary_key=True, index=True)
    title       = Column(String, index=True)                  # 프로젝트 이름
    description = Column(String, nullable=True)               # 프로젝트 설명 (선택)
    owner_id    = Column(Integer, ForeignKey("users.id"))     # 소유자 사용자 ID
    is_deleted  = Column(Boolean, default=False)              # 소프트 삭제 플래그
    created_at  = Column(DateTime, default=datetime.utcnow)   # 생성 일시 (UTC)

    owner       = relationship("User", back_populates="projects")
    predictions = relationship("Prediction", back_populates="project")


class Prediction(Base):
    """
    SMILES 기반 PK/독성 예측 결과 테이블

    사용자가 입력한 SMILES 구조에 대해 PKSmart + 독성 모델이 예측한
    모든 결과(PK 파라미터, 독성 점수, 시뮬레이션 등)를 JSON으로 저장합니다.
    """
    __tablename__ = "predictions"

    id         = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))   # 소속 프로젝트 ID
    smiles     = Column(String, index=True)                   # 입력 SMILES 문자열

    # 예측 결과 전체를 JSON으로 저장
    # 구조 예시: {"pk": {...}, "tox": {...}, "simulation": [...], "ml_prediction": {...}}
    result_json = Column(JSON)

    created_at = Column(DateTime, default=datetime.utcnow)    # 예측 수행 일시

    project = relationship("Project", back_populates="predictions")


class Cohort(Base):
    """
    코호트 인구 시뮬레이션 설정 및 결과 테이블

    특정 프로젝트의 예측 결과를 바탕으로, 가상 환자 집단(코호트)에 대한
    mPBPK + CYP2D6 시뮬레이션 설정과 그 결과를 저장합니다.

    주요 JSON 필드:
      demographics: 인구 통계 설정
        예) {"pop": "EUR", "gender": "BOTH", "female_ratio": 0.5,
             "age_min": 20, "age_max": 50, "n_subjects": 100}

      drug_params: 약물 PK 파라미터
        예) {"mw": 151.16, "cl": 2.0, "vd": 1.5, "fu": 0.8,
             "source": "prediction|manual", "pred_id": 123}

      results_json: 시뮬레이션 결과 (대용량이므로 deferred 로딩)
        예) {"mean_cmax": 80.3, "success_rate": 0.72, "phenotypes": {...}}
    """
    __tablename__ = "cohorts"

    id          = Column(Integer, primary_key=True, index=True)
    project_id  = Column(Integer, ForeignKey("projects.id"))   # 소속 프로젝트 ID
    name        = Column(String, index=True)                   # 코호트 이름
    description = Column(String, nullable=True)                # 코호트 설명 (선택)

    demographics = Column(JSON)   # 인구 통계 설정 JSON
    drug_params  = Column(JSON)   # 약물 PK 파라미터 JSON

    # deferred: 명시적으로 접근할 때만 로드 (대용량 결과 JSON의 불필요한 읽기 방지)
    results_json = deferred(Column(JSON, nullable=True))

    created_at = Column(DateTime, default=datetime.utcnow)

    project = relationship("Project", back_populates="cohorts")


# Project → Cohort 역방향 관계 추가 (Project 클래스 정의 이후에 설정)
Project.cohorts = relationship("Cohort", back_populates="project")


class INDReport(Base):
    """
    IND(임상시험계획) 신청서 문서 메타데이터 테이블

    LLM이 생성한 IND Section 8 문서(.docx)의 경로와 메타데이터를 저장합니다.
    실제 파일은 data/generated_ind/ 디렉터리에 저장됩니다.
    """
    __tablename__ = "ind_reports"

    id         = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=True)  # 연결 프로젝트 (선택)
    title      = Column(String, index=True)                    # 보고서 제목
    file_path  = Column(String)                                # 생성된 .docx 파일 경로
    status     = Column(String, default="Completed")           # 상태 (Completed / Draft 등)
    meta_data  = Column(JSON, nullable=True)                   # 생성 시 입력 파라미터 저장
    is_deleted = Column(Boolean, default=False)                # 소프트 삭제 플래그
    created_at = Column(DateTime, default=datetime.utcnow)     # 생성 일시

    project = relationship("Project", back_populates="ind_reports")


# Project → INDReport 역방향 관계 추가
Project.ind_reports = relationship("INDReport", back_populates="project")
