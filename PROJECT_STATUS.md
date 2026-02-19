# PYXIDIS 프로젝트 진행 현황 보고서

> **작성 목적**: 다른 로컬 환경의 Conversation 에이전트가 이 문서를 읽고 작업을 바로 이어갈 수 있도록 프로젝트 전반의 현황을 기록합니다.
> **작성일**: 2026-02-20

---

## 1. 프로젝트 개요

**PYXIDIS** — AI 기반 신약 개발 디지털 트윈 플랫폼
- **경로**: `d:\KTaivle\PYXIDIS-main\PYXIDIS\`
- **기술 스택**: Python + FastAPI + Jinja2 SSR + SQLite + RDKit + Mordred + Sklearn + Gemini API
- **실행 방법**: `uvicorn app.main:app --reload` (포트 8000)

---

## 2. 완료된 작업 목록

### ✅ 2-1. 한국어 주석 리팩토링 (100% 완료)

아래 모든 핵심 Python 파일에 **한국어 docstring + 인라인 주석**을 추가했습니다.

| 카테고리 | 파일 | 상태 |
|---|---|---|
| **App 핵심** | `app/database.py` | ✅ |
| | `app/models.py` | ✅ |
| | `app/schemas.py` | ✅ |
| | `app/auth.py` | ✅ |
| | `app/main.py` | ✅ |
| | `app/inference.py` | ✅ (한국어 주석 추가 완료) |
| **App Routers** | `app/routers/auth.py` | ✅ |
| | `app/routers/dashboard.py` | ✅ |
| | `app/routers/analysis.py` | ✅ |
| | `app/routers/projects.py` | ✅ |
| | `app/routers/cohorts.py` | ✅ |
| **App Services** | `app/services/llm_client.py` | ✅ |
| | `app/services/prompts.py` | ✅ |
| | `app/services/ind_generator.py` | ✅ |
| | `app/services/docx_template.py` | ✅ |
| **PyXIDIS 코어** | `pyxidis/types.py` | ✅ |
| | `pyxidis/models.py` | ✅ |
| | `pyxidis/features.py` | ✅ |
| | `pyxidis/safety_calculator.py` | ✅ |
| | `pyxidis/recommendation_engine.py` | ✅ |
| | `pyxidis/mpbpk_engine.py` | ✅ |
| | `pyxidis/mpbpk_ml.py` | ✅ |
| **Training** | `training/pk_train.py` | ✅ |
| | `training/train_tox.py` | ✅ |
| | `training/train_ld50.py` | ✅ |

### ✅ 2-2. README.md 수정

- `README.md`의 잘못된 모델 설명 수정
  - **수정 전**: "LightGBM, XGBoost, SVR 앙상블 모델"
  - **수정 후**: 실제 구현인 **Random Forest Regressor** + 2단계 학습 파이프라인으로 정확히 기술
  - mPBPK 구획 설명을 실제 5-구획 모델 (Plasma, Tight, Leaky, Liver, Lymph)로 수정

### ✅ 2-3. 파일 감사 (file_audit.md 작성)

삭제 권장/선택/필수 유지 목록을 작성했습니다.
→ **삭제 작업은 user가 직접 진행** (명령어 실행 승인 거부)

---

## 3. 미완료 / 사용자가 직접 해야 할 작업

### 🔴 즉시 처리 필요

#### A. 불필요 파일 삭제 (약 2.07GB 절감 가능)

```powershell
# 1. DrugBank 원본 XML (1.8GB) — 코드에서 미사용
Remove-Item "data\full database.xml"

# 2. PharmVar HTML 원본 파일 110MB (파싱 완료됨)
Remove-Item -Recurse "data\raw\genes\"

# 3. SQLite DB (앱 실행 시 자동 재생성됨)
Remove-Item "pksmart.db"

# 4. 전처리 캐시 (재생성 가능)
Remove-Item -Recurse "validation\cache\"

# 5. mPBPK 중복 모델 (최신 2개 삭제, 최초 버전 유지)
Remove-Item "models\mpbpk\mpbpk_classifier_20260219_140105.pkl"
Remove-Item "models\mpbpk\mpbpk_classifier_20260219_140449.pkl"

# 6. 기타 소량 파일들
Remove-Item "data\ld50_zhu.tab", "inspect_db_output.txt", "server_debug.log"
Remove-Item "single_prediction_output.csv", "test_inference.py", "test_target_smiles.py"
Remove-Item "restart_server.ps1", "implementation_plan.md", "uv.lock"
Remove-Item "app\main.py.bak"
Remove-Item "models\mpbpk\comparison_*.csv"
```

#### B. 코드 수정 (선택, 권장)

`app/main.py` 47번째 줄에 하드코딩된 SECRET_KEY가 있습니다:
```python
# 현재 (보안 취약)
app.add_middleware(SessionMiddleware, secret_key="YOUR_SUPER_SECRET_KEY")

# 권장 (.env에 SECRET_KEY=pyxidis_secret_2026 추가 후)
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY", "pyxidis_dev_key"))
```

---

## 4. 프로젝트 구조 (현재 상태)

```
PYXIDIS/
├── app/                          # 🌐 FastAPI 웹 애플리케이션
│   ├── main.py                   # 앱 진입점, 라우터/미들웨어 등록
│   ├── inference.py              # ML 추론 엔진 (PKSmartInference 클래스)
│   ├── database.py               # SQLite 연결 (SessionLocal, get_db)
│   ├── models.py                 # ORM 모델 (User, Project, Prediction, Cohort, INDReport)
│   ├── schemas.py                # Pydantic 스키마 (API 요청/응답 검증)
│   ├── auth.py                   # JWT 인증 + bcrypt 해싱
│   ├── routers/                  # API 라우터
│   │   ├── auth.py               # /login, /signup, /logout, /token
│   │   ├── projects.py           # /projects, /project/{id} (PK/Tox 결과 시각화)
│   │   ├── analysis.py           # /predict (SMILES → ML 예측 → DB 저장)
│   │   ├── cohorts.py            # /cohorts (mPBPK 코호트 시뮬레이션)
│   │   ├── dashboard.py          # /dashboard (프로젝트/리포트 목록, 소프트 삭제)
│   │   └── ind_agent.py          # /ind-generator (LLM 기반 IND 문서 생성)
│   ├── services/
│   │   ├── llm_client.py         # LLM 추상 클래스 (Gemini/OpenAI/Ollama 전환)
│   │   ├── prompts.py            # IND 문서 생성용 프롬프트 템플릿
│   │   ├── ind_generator.py      # IND 생성 서비스 (LLM 호출 + DOCX 변환)
│   │   └── docx_template.py      # Markdown → DOCX 변환
│   ├── templates/                # Jinja2 HTML 템플릿 (20개)
│   └── static/                   # CSS, JS, 이미지
│
├── pyxidis/                      # 🧠 AI 코어 엔진
│   ├── features.py               # SMILES → Morgan(2048bit) + Mordred(1800+) 특성 생성
│   ├── models.py                 # PKSmartPipeline (2단계 RF 예측 래퍼)
│   ├── types.py                  # 공유 데이터 클래스 (순환 임포트 방지)
│   ├── mpbpk_engine.py           # 5구획 mPBPK-TMDD ODE 솔버 + CYP2D6 모듈
│   ├── mpbpk_ml.py               # mPBPK 시뮬레이션 기반 효능 분류기 (DT/RF)
│   ├── safety_calculator.py      # 안전역(SM = IC50/Cmax) 계산기
│   ├── recommendation_engine.py  # PoS(임상 성공 확률) 추천 엔진
│   ├── monte_carlo_simulator.py  # Monte Carlo 인구 위험 분석
│   ├── batch_simulator.py        # 배치 시뮬레이션
│   ├── parse_cyp2d6.py           # CYP2D6 PharmVar 파서
│   ├── parse_drugbank.py         # DrugBank XML 파서
│   ├── fetch_chembl.py           # ChEMBL 데이터 수집
│   └── fetch_pubchem.py          # PubChem 데이터 수집
│
├── training/                     # 🏋️ ML 모델 학습 스크립트
│   ├── pk_train.py               # RF → 동물/인체 PK 예측 모델 (14개 모델)
│   ├── train_tox.py              # RF → Tox21 12종 독성 분류 모델
│   └── train_ld50.py             # RF → LD50 급성 독성 회귀 모델
│
├── models/                       # 💾 학습된 모델 파일
│   ├── *.joblib                  # PK 모델 28개 (동물 9 + 인체 10 + imputer)
│   ├── tox/*.joblib              # Tox21 13개 (모델 12 + imputer 1)
│   ├── ld50/*.joblib             # LD50 2개 (모델 + imputer)
│   └── mpbpk/                   # mPBPK 분류기 (20260121 버전 유지)
│
├── data/                         # 학습 데이터 (삭제 권장 파일 포함)
├── inference/                    # CLI 추론 스크립트
├── scripts/                      # 비교/평가 스크립트
├── validation/                   # PKSmart 모델 검증 노트북
│
├── .env                          # LLM_PROVIDER, GEMINI_API_KEY (값 비어있음 - 직접 입력 필요)
├── requirements.txt              # 의존성 패키지 목록
├── README.md                     # 프로젝트 설명 (이번 세션에서 수정 완료)
└── Dockerfile                    # Docker 배포 설정
```

---

## 5. 핵심 설계 결정 사항

| 항목 | 결정 | 이유 |
|---|---|---|
| ML 모델 | Random Forest | sklearn 단일 의존성, 설명 가능성 우선 |
| ML 파이프라인 | 2단계 (동물 → 인체) | Allometric Scaling 없이 ML이 직접 학습 |
| 웹 프레임워크 | FastAPI + Jinja2 SSR | API + UI 일체형, SPA 불필요 |
| 인증 | JWT (API) + httponly 쿠키 (웹) | XSS 방어 |
| DB | SQLite (`pksmart.db`) | 로컬 개발용, 실행 시 자동 생성 |
| LLM | Gemini (기본) / OpenAI / Ollama 전환 가능 | `LLM_PROVIDER` 환경변수로 선택 |
| Soft Delete | `is_deleted` 플래그 | 데이터 복구 가능성 확보 |
| mPBPK | 5구획 + TMDD + CYP2D6 | 항체 약물 특성 반영 |

---

## 6. 환경 변수 설정 (.env)

```env
# LLM 설정 (기본: Gemini)
LLM_PROVIDER=gemini

# Gemini API Key (필수 — IND 문서 생성 기능 사용 시)
GEMINI_API_KEY=<본인의 Gemini API 키 입력>
GEMINI_MODEL=gemini-2.5-flash

# OpenAI (선택)
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o

# Ollama (로컬 LLM, 선택)
# LLM_PROVIDER=ollama
# OLLAMA_MODEL=llama3.1
# OLLAMA_BASE_URL=http://localhost:11434
```

---

## 7. 알려진 이슈 / 주의 사항

| 번호 | 내용 | 심각도 |
|---|---|---|
| 1 | `app/main.py` SECRET_KEY가 하드코딩 ("YOUR_SUPER_SECRET_KEY") | 🟡 중간 |
| 2 | `.env`의 `GEMINI_API_KEY`가 비어 있음 → IND 생성 기능 비동작 | 🔴 높음 |
| 3 | `pksmart.db` git에 포함될 경우 사용자 데이터 노출 (.gitignore에 `*.db` 포함됨) | 🟡 중간 |
| 4 | `data/full database.xml` 1.8GB 대용량 파일이 아직 미삭제 | 🟡 중간 |
| 5 | `features.py` L2에 `print("DEBUG: LOADING LOCAL FEATURES.PY")` 디버그 출력 잔존 | 🟢 낮음 |

---

## 8. 즉시 실행 가능한 다음 작업 아이디어

- [ ] `features.py` L2 디버그 print 문 제거
- [ ] `app/main.py` SECRET_KEY 환경변수화
- [ ] `.env.example` 파일 생성 (API 키 안내용 샘플)
- [ ] 불필요 파일 삭제 (섹션 3-A 참조)
- [ ] `inference.py` 한국어 주석 추가 (아직 미처리)
