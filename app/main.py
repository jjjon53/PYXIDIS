"""
app/main.py — FastAPI 애플리케이션 진입점
==========================================
FastAPI 앱 인스턴스를 생성하고 라우터, 미들웨어, 정적 파일, DB 초기화를 수행합니다.

서버 실행 방법:
  uvicorn app.main:app --reload

등록된 라우터:
  - auth.router     : /login, /signup, /logout, /token
  - projects.router : /projects, /project/{id}
  - analysis.router : /predict
  - cohorts.router  : /cohorts
  - dashboard.router: /dashboard
  - ind_agent.router: /ind-generator, /ind-reports
"""

import os
from dotenv import load_dotenv

# .env 파일 로드 (OPENAI_API_KEY 등 환경 변수)
# __file__ 기준으로 프로젝트 루트의 .env 파일을 참조
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from . import models, database
from app.routers import ind_agent
from .routers import auth, projects, analysis, cohorts

# ─────────────────────────────────────────────
# 데이터베이스 초기화
# ─────────────────────────────────────────────
# pksmart.db가 없으면 자동 생성, 있으면 기존 스키마 유지
models.Base.metadata.create_all(bind=database.engine)

# ─────────────────────────────────────────────
# FastAPI 앱 생성
# ─────────────────────────────────────────────
app = FastAPI(title="PKSmart Platform")

# 세션 미들웨어: 서버 사이드 세션을 통한 전역 컨텍스트(PK 파라미터 등) 관리
# ⚠️ 프로덕션 배포 시 SECRET_KEY를 환경 변수로 교체할 것
app.add_middleware(SessionMiddleware, secret_key="YOUR_SUPER_SECRET_KEY")

# ─────────────────────────────────────────────
# 정적 파일 & 템플릿
# ─────────────────────────────────────────────
# /static URL 경로로 CSS, JS, 이미지 파일 제공
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Jinja2 템플릿 엔진 (Jinja2 HTML 파일 렌더링)
templates = Jinja2Templates(directory="app/templates")

# ─────────────────────────────────────────────
# 라우터 등록
# ─────────────────────────────────────────────
app.include_router(ind_agent.router)  # IND 신청서 생성/조회
app.include_router(auth.router)       # 인증 (로그인/회원가입/로그아웃)
app.include_router(projects.router)   # 프로젝트 CRUD
app.include_router(analysis.router)   # SMILES 예측 분석
app.include_router(cohorts.router)    # 코호트 시뮬레이션

from .routers import dashboard
app.include_router(dashboard.router)  # 대시보드


@app.get("/")
def read_root(request: Request):
    """
    메인 페이지 (랜딩 페이지)를 렌더링합니다.

    로그인 여부와 무관하게 접근 가능한 공개 페이지입니다.
    """
    return templates.TemplateResponse("index.html", {"request": request})
