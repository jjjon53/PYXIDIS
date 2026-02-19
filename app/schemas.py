"""
app/schemas.py — Pydantic 요청/응답 스키마 정의
=================================================
FastAPI 엔드포인트의 요청(Request body)과 응답(Response) 형식을 정의합니다.
SQLAlchemy ORM 모델(app/models.py)과 1:1 대응하지만,
API 레이어에서 필드 노출 범위와 유효성 검사를 따로 관리합니다.

패턴: Base → Create → Read(id, timestamps 추가)
"""

from typing import List, Optional, Any, Dict
from pydantic import BaseModel
from datetime import datetime


# ─────────────────────────────────────────────
# 사용자 (User) 스키마
# ─────────────────────────────────────────────

class UserBase(BaseModel):
    """사용자 공통 필드 (이메일)"""
    email: str


class UserCreate(UserBase):
    """회원가입 요청 스키마 (비밀번호 포함)"""
    password: str  # 평문 비밀번호 — auth.py 에서 bcrypt 해시로 변환됨


class User(UserBase):
    """사용자 응답 스키마 (id, 활성 여부, 생성 일시 포함)"""
    id: int
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True  # SQLAlchemy ORM 객체에서 자동 변환 허용


# ─────────────────────────────────────────────
# 예측 (Prediction) 스키마
# ─────────────────────────────────────────────

class PredictionBase(BaseModel):
    """예측 공통 필드 (SMILES, 결과 JSON)"""
    smiles: str                                  # 입력 SMILES 문자열
    result_json: Optional[Dict[str, Any]] = None # PKSmart 예측 결과 전체 (선택)


class PredictionCreate(PredictionBase):
    """예측 생성 요청 스키마 (추가 필드 없음)"""
    pass


class Prediction(PredictionBase):
    """예측 응답 스키마 (id, 프로젝트 ID, 생성 일시 포함)"""
    id: int
    project_id: int
    created_at: datetime

    class Config:
        from_attributes = True


# ─────────────────────────────────────────────
# 프로젝트 (Project) 스키마
# ─────────────────────────────────────────────

class ProjectBase(BaseModel):
    """프로젝트 공통 필드 (제목, 설명)"""
    title: str
    description: Optional[str] = None  # 프로젝트 설명 (선택)


class ProjectCreate(ProjectBase):
    """프로젝트 생성 요청 스키마 (추가 필드 없음)"""
    pass


class Project(ProjectBase):
    """프로젝트 응답 스키마 (id, 소유자, 예측 목록 포함)"""
    id: int
    owner_id: int
    created_at: datetime
    predictions: List[Prediction] = []  # 이 프로젝트에 속한 예측 목록

    class Config:
        from_attributes = True
