"""
app/routers/cohorts.py — 코호트(가상 환자 집단) 시뮬레이션 라우터
=================================================================
mPBPK(생리 기반 약동학) 시뮬레이션을 이용한 가상 환자 집단 코호트를 생성하고
개별 코호트 결과를 조회합니다.

처리 흐름:
  1. GET  /projects/{project_id}/cohorts/new
     → 코호트 생성 폼 렌더링 (예측 결과로 PK 파라미터 자동 채움)
  2. POST /projects/{project_id}/cohorts
     → 코호트 시뮬레이션 실행 → ML 효능 예측 → DB 저장
  3. GET  /projects/{project_id}/cohorts/{cohort_id}
     → 코호트 상세 결과 (PK 통계, Dose-Response 차트, ML 예측)
  4. DELETE /projects/{project_id}/cohorts/{cohort_id}
     → 코호트 영구 삭제

PK 파라미터 단위:
  - CL: mL/min/kg  (→ L/hr/kg 변환: × 0.06)
  - Vd: L/kg
  - MW: g/mol
  - Cmax: nM → µg/mL (nM × MW / 1,000,000)
  - AUC: nM·day → µg·hr/mL (× 24 × MW / 1,000,000)
  - t½: 0.693 × Vd(L/hr/kg) / CL(L/hr/kg) [hr]
"""

from fastapi import APIRouter, Depends, HTTPException, Request, Form
from sqlalchemy.orm import Session, defer
from fastapi.templating import Jinja2Templates
from fastapi.responses import RedirectResponse
import json

from .. import models, database, auth
from .. import inference

router = APIRouter(
    prefix="/projects/{project_id}/cohorts",
    tags=["cohorts"],
    responses={404: {"description": "Not found"}},
)

templates = Jinja2Templates(directory="app/templates")


def get_db():
    """로컬 DB 세션 제공 함수 (라우터 내부용)"""
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/new")
async def create_cohort_form(
    request: Request,
    project_id: int,
    pred_id: int = None,
    db: Session = Depends(database.get_db),
):
    """
    코호트 생성 폼 페이지를 렌더링합니다.

    pred_id가 제공되면 해당 예측 결과에서 PK 파라미터(CL, Vd, MW, fup)를
    자동으로 추출하여 폼을 미리 채웁니다.

    PK 값 추출 우선순위:
      - CL: linear 예측값 우선, 없으면 log 예측값을 역변환(10^x)
      - Vd: linear 예측값 우선, 없으면 log 예측값을 역변환(10^x)
      - MW: properties.mw
      - fup: pk.human_fup
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    project = db.query(models.Project).filter(models.Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # 예측 결과 조회 (pred_id 제공 시)
    prediction = None
    if pred_id:
        prediction = db.query(models.Prediction).filter(models.Prediction.id == pred_id).first()

    # 폼 자동 채움 데이터 초기화
    prefill_data = {"cl": None, "vd": None, "mw": None, "fu": None}
    if prediction and prediction.result_json and isinstance(prediction.result_json, dict):
        pk    = prediction.result_json.get("pk") or {}
        props = prediction.result_json.get("properties") or {}

        # CL 추출: linear 예측값 우선 → 없으면 log 역변환
        cl_val = pk.get("human_CL_mL_min_kg_linear")
        if cl_val is None:
            cl_log = pk.get("human_CL_mL_min_kg")
            if cl_log is not None:
                try:
                    cl_val = 10 ** float(cl_log)
                except (ValueError, TypeError):
                    cl_val = None
        if cl_val is not None:
            try:
                prefill_data["cl"] = float(cl_val)
            except (ValueError, TypeError):
                pass

        # Vd 추출: linear 예측값 우선 → 없으면 log 역변환
        vd_val = pk.get("human_VDss_L_kg_linear")
        if vd_val is None:
            vd_log = pk.get("human_VDss_L_kg")
            if vd_log is not None:
                try:
                    vd_val = 10 ** float(vd_log)
                except (ValueError, TypeError):
                    vd_val = None
        if vd_val is not None:
            try:
                prefill_data["vd"] = float(vd_val)
            except (ValueError, TypeError):
                pass

        # MW, fup 추출
        if props.get("mw"):
            try:
                prefill_data["mw"] = float(props.get("mw"))
            except (ValueError, TypeError):
                pass
        if pk.get("human_fup"):
            try:
                prefill_data["fu"] = float(pk.get("human_fup"))
            except (ValueError, TypeError):
                pass

    # 기존 코호트 목록 로드 (results_json은 무거우므로 defer로 지연 로딩)
    cohorts = (
        db.query(models.Cohort)
        .filter(models.Cohort.project_id == project_id)
        .options(defer(models.Cohort.results_json))
        .order_by(models.Cohort.created_at.desc())
        .limit(20)
        .all()
    )

    return templates.TemplateResponse(
        "create_cohort.html",
        {
            "request": request,
            "project": project,
            "user": current_user,
            "prediction": prediction,
            "prefill_data": prefill_data,
            "cohorts": cohorts,
            "sidebar_mode": "compact",
            "is_compact": True,
        },
    )


@router.post("")
async def create_cohort(
    request: Request,
    project_id: int,
    # 기본 인구 통계 파라미터
    pop: str = Form(...),              # 인종 코드 (EUR/EAS/AFR 등)
    n_subjects: int = Form(...),       # 가상 환자 수
    age_min: int = Form(...),          # 최소 나이
    age_max: int = Form(...),          # 최대 나이
    female_ratio: float = Form(...),   # 여성 비율 (0~1)
    # 약물 PK 파라미터
    cl: float = Form(2.0),            # 청소율 (mL/min/kg)
    vd: float = Form(1.5),            # 분포 용적 (L/kg)
    mw: float = Form(350.0),          # 분자량 (g/mol)
    fu: float = Form(0.9),            # 비결합형 혈장 단백 비율
    dose_mg: float = Form(100.0),     # 투여 용량 (mg)
    phase: int = Form(1),             # 임상 단계 (1/2/3)
    # 고급 설정: 약물 유전체
    enzyme: str = Form("CYP2D6"),         # 대사 효소
    pheno_pm: float = Form(5.0),          # PM(불량 대사자) 비율 (%)
    pheno_im: float = Form(25.0),         # IM(중간 대사자) 비율 (%)
    pheno_em: float = Form(65.0),         # EM(정상 대사자) 비율 (%)
    pheno_um: float = Form(5.0),          # UM(초고속 대사자) 비율 (%)
    # 고급 설정: 체질량
    bmi_min: float = Form(18.5),          # BMI 최솟값
    bmi_max: float = Form(30.0),          # BMI 최댓값
    bmi_dist: str = Form("normal"),       # BMI 분포 형태
    # 고급 설정: 장기 기능
    renal_normal: float = Form(100.0),    # 정상 신기능 비율 (%)
    renal_mild: float = Form(0.0),        # 경증 신기능 저하 비율 (%)
    renal_mod: float = Form(0.0),         # 중등도 신기능 저하 비율 (%)
    renal_sev: float = Form(0.0),         # 중증 신기능 저하 비율 (%)
    hepatic_grade: str = Form("normal"),  # 간기능 등급
    concomitant_meds: str = Form(""),     # 병용 약물 (쉼표 구분)
    db: Session = Depends(database.get_db),
):
    """
    코호트 시뮬레이션을 실행하고 결과를 DB에 저장합니다.

    처리 흐름:
    1. mPBPK 시뮬레이션 실행 (inference.run_cohort_simulation)
    2. ML 효능 예측 실행 (inference.predict_efficacy_ml)
    3. 결과 통합: {"simulation": [...], "ml_prediction": {...}}
    4. DB 저장 후 코호트 생성 폼으로 리다이렉트

    Note:
        프로덕션에서는 Celery/Redis 큐를 사용한 비동기 실행을 권장합니다.
        현재는 동기 실행으로 요청당 5~10초 처리 시간이 소요될 수 있습니다.
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    project = db.query(models.Project).filter(models.Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    print(f"[Cohort] 파라미터 수신: cl={cl}, vd={vd}, mw={mw}, fu={fu}, pop={pop}, n={n_subjects}, dose={dose_mg}")

    # 1. mPBPK 시뮬레이션 실행
    print(f"[Cohort] 프로젝트 {project_id} 시뮬레이션 시작...")
    results = inference.run_cohort_simulation(
        cl_ml_min_kg=cl,
        vd_l_kg=vd,
        mw_g_mol=mw,
        fup=fu,
        pop=pop,
        n_subjects=n_subjects,
        age_min=age_min,
        age_max=age_max,
        female_ratio=female_ratio,
        dose_mg=dose_mg,
    )

    if isinstance(results, dict) and "error" in results:
        print(f"[Cohort] 시뮬레이션 실패: {results['error']}")
        return RedirectResponse(
            url=f"/projects/{project_id}/cohorts/new?error=sim_failed", status_code=303
        )

    # 2. ML 효능 예측 (BigPro mPBPK 분류기)
    try:
        ml_pred = inference.predict_efficacy_ml(
            cl_ml_min_kg=cl, vd_l_kg=vd, mw_g_mol=mw, fup=fu, dose_mg=dose_mg,
            population=pop,
            pheno_pm=pheno_pm, pheno_im=pheno_im, pheno_em=pheno_em, pheno_um=pheno_um,
        )
        # 시뮬레이션 결과와 ML 예측 결과를 통합 저장
        if ml_pred is not None and isinstance(results, list):
            results = {"simulation": results, "ml_prediction": ml_pred}
        elif ml_pred is not None and isinstance(results, dict):
            results["ml_prediction"] = ml_pred
    except Exception as _ml_err:
        print(f"[Cohort] ML 예측 오류 (시뮬레이션 결과는 정상 저장됩니다): {_ml_err}")

    # 3. DB 저장
    count = db.query(models.Cohort).filter(models.Cohort.project_id == project_id).count()
    name = f"Cohort #{count + 1} ({pop}, n={n_subjects})"

    # 고급 설정 구조화
    advanced_settings = {
        "genetic": {
            "enzyme": enzyme,
            "distribution": {"PM": pheno_pm, "IM": pheno_im, "EM": pheno_em, "UM": pheno_um},
        },
        "body": {"bmi_range": [bmi_min, bmi_max], "distribution": bmi_dist},
        "organ": {
            "renal": {"normal": renal_normal, "mild": renal_mild, "mod": renal_mod, "sev": renal_sev},
            "hepatic": hepatic_grade,
        },
        "ddi": {
            # 쉼표 구분 병용 약물 문자열 → 리스트 변환
            "meds": [m.strip() for m in concomitant_meds.split(",") if m.strip()]
        },
    }

    demographics = {
        "pop": pop, "n": n_subjects, "age": [age_min, age_max],
        "female_ratio": female_ratio, "phase": phase, "advanced": advanced_settings,
    }
    drug_params = {"cl": cl, "vd": vd, "mw": mw, "fu": fu, "dose_mg": dose_mg}

    new_cohort = models.Cohort(
        project_id=project_id,
        name=name,
        description=f"Virtual cohort simulation for {pop}",
        demographics=demographics,
        drug_params=drug_params,
        results_json=results,
    )
    db.add(new_cohort)
    db.commit()
    db.refresh(new_cohort)

    # 코호트 생성 화면으로 리다이렉트 (새로 생성된 코호트가 목록에 표시됨)
    return RedirectResponse(url=f"/projects/{project_id}/cohorts/new", status_code=303)


from ..inference import run_cohort_simulation, run_dose_response_analysis


@router.get("/{cohort_id}")
async def get_cohort_detail(
    request: Request,
    project_id: int,
    cohort_id: int,
    db: Session = Depends(database.get_db),
):
    """
    코호트 상세 결과 페이지를 렌더링합니다.

    제공 데이터:
    - avg_cmax: 완료된 시뮬레이션 피험자들의 평균 Cmax (µg/mL)
    - avg_auc: 평균 AUC (µg·hr/mL)
    - avg_t12: 반감기 추정값 (hr, PK 파라미터 기반)
    - dose_response_data: 여러 용량 조건에서의 노출량 비교 데이터
    - ml_prediction: BigPro ML 분류기의 효능 예측 결과
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    project = db.query(models.Project).filter(models.Project.id == project_id).first()
    cohort  = db.query(models.Cohort).filter(models.Cohort.id == cohort_id).first()
    if not cohort:
        raise HTTPException(status_code=404, detail="Cohort not found")

    # results_json 형식 파싱 (신형: 딕셔너리 / 구형: 리스트)
    results_raw = cohort.results_json or []
    ml_prediction = None
    if isinstance(results_raw, dict):
        ml_prediction = results_raw.get("ml_prediction")
        results = results_raw.get("simulation", [])
    else:
        results = results_raw

    # 완료된 시뮬레이션 결과만 필터링 후 Cmax/AUC 통계 산출
    avg_cmax = 0.0
    avg_auc  = 0.0
    pk_results = []
    drug_params = cohort.drug_params or {}
    mw = float(drug_params.get("mw", 150.0))

    if results and isinstance(results, list):
        completed_results = [r for r in results if isinstance(r, dict) and r.get("status") == "completed"]
        if completed_results:
            # Cmax: nM → µg/mL
            cmax_values = [r.get("C_max", 0) * mw / 1000000.0 for r in completed_results]
            # AUC: nM·day → µg·hr/mL (× 24)
            auc_values = [r.get("AUC", 0) * 24 * mw / 1000000.0 for r in completed_results]
            avg_cmax = sum(cmax_values) / len(cmax_values) if cmax_values else 0
            avg_auc  = sum(auc_values) / len(auc_values) if auc_values else 0
            pk_results = completed_results

    # Dose-Response 분석 실행
    dose_response_data = []
    if cohort.drug_params:
        try:
            cl = float(cohort.drug_params.get("cl", 2.0))
            vd = float(cohort.drug_params.get("vd", 1.5))
            mw_dr = float(cohort.drug_params.get("mw", 150.0))
            fu     = float(cohort.drug_params.get("fu", 0.8))
            dose_mg = float(cohort.drug_params.get("dose_mg", 100.0))
            dose_response_data = run_dose_response_analysis(
                cl_ml_min_kg=cl, vd_l_kg=vd, mw_g_mol=mw_dr, fup=fu, base_dose_mg=dose_mg
            )
        except Exception as e:
            print(f"[Cohort] Dose-Response 분석 실패: {e}")

    # 인구 통계에서 피험자 수 추출
    demographics = cohort.demographics or {}
    n_subjects = demographics.get("n", demographics.get("n_subjects", 6))

    # t½ 계산: 0.693 × Vd / CL (L/hr/kg)
    avg_t12 = 0.0
    if cohort.drug_params:
        cl_ml = cohort.drug_params.get("cl", 2.0)
        vd_lkg = cohort.drug_params.get("vd", 1.5)
        cl_l_hr_kg = cl_ml * 0.06  # mL/min/kg → L/hr/kg
        if cl_l_hr_kg > 0:
            avg_t12 = 0.693 * vd_lkg / cl_l_hr_kg

    return templates.TemplateResponse(
        "cohort_detail.html",
        {
            "request": request,
            "project": project,
            "cohort": cohort,
            "user": current_user,
            "dose_response_data": dose_response_data,
            "avg_cmax": round(avg_cmax, 1),
            "avg_auc": round(avg_auc, 1),
            "avg_t12": round(avg_t12, 1),
            "pk_results": pk_results,
            "n_subjects": n_subjects,
            "ml_prediction": ml_prediction,
            "sidebar_mode": "compact",
            "is_compact": True,
        },
    )


@router.delete("/{cohort_id}")
async def delete_cohort(
    request: Request,
    project_id: int,
    cohort_id: int,
    db: Session = Depends(database.get_db),
):
    """
    코호트를 영구 삭제합니다.

    ⚠️ 코호트는 소프트 삭제 없이 실제로 삭제됩니다. 복구가 불가능합니다.

    Raises:
        HTTPException(401): 미인증
        HTTPException(403): 소유권 없음
        HTTPException(404): 코호트 없음
    """
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        raise HTTPException(status_code=401, detail="Not authenticated")

    cohort = (
        db.query(models.Cohort)
        .filter(models.Cohort.id == cohort_id, models.Cohort.project_id == project_id)
        .first()
    )
    if not cohort:
        raise HTTPException(status_code=404, detail="Cohort not found")

    # 프로젝트 소유권 확인
    if cohort.project.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")

    db.delete(cohort)  # 영구 삭제 (복구 불가)
    db.commit()
    return {"status": "success"}
