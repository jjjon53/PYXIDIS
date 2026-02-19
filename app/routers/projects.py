"""
app/routers/projects.py — 프로젝트 및 결과 관련 라우터
=======================================================
프로젝트 CRUD와 임상 단계별(Phase 1/2/3) PK 결과 시각화 데이터 처리를 담당합니다.

엔드포인트:
  GET    /projects/{id}         → 프로젝트 상세 페이지
  GET    /projects/{id}/results → Phase별 PK 결과 페이지 (PK Time Profile, Dose Comparison)
  POST   /projects              → 프로젝트 생성
  DELETE /projects/{id}         → 프로젝트 소프트 삭제

핵심 로직:
- mPBPK 시뮬레이션 결과(results_json)에서 Cmax, AUC, t½를 계산하여 템플릿에 전달
- Dose-Response 분석(여러 용량 비교)을 동적으로 실행하여 차트 데이터 생성
- PK 농도-시간 프로파일(스파게티 그래프)을 50포인트로 다운샘플링하여 전달
"""

from fastapi import APIRouter, Depends, HTTPException, status, Request, Form
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from typing import Optional

from .. import schemas, models, database, auth

router = APIRouter(tags=["Projects"])
templates = Jinja2Templates(directory="app/templates")


@router.get("/projects/{project_id}/results")
async def view_project_results(
    request: Request, project_id: int, db: Session = Depends(database.get_db)
):
    """
    프로젝트의 임상 단계별(Phase 1/2/3) PK 결과 페이지를 렌더링합니다.

    Phase 1 최신 코호트를 기준으로:
    - p1_stats: 평균 Cmax, AUC, t½, 복용량, 피험자 수
    - pk_time_profile: 주체별 농도-시간 프로파일 (최대 10 subjects, 50포인트 다운샘플)
    - dose_comparison_data: 여러 용량 조건에서의 Cmax/AUC 비교

    단위 변환:
    - Cmax: nM → µg/mL (nM × MW / 1,000,000)
    - AUC:  nM·day → µg·hr/mL (nM·day × 24 × MW / 1,000,000)
    - CL:   mL/min/kg → L/hr/kg (× 0.06)
    - t½:   0.693 × Vd(L/kg) / CL(L/hr/kg) [hr]
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    # 프로젝트 소유권 확인
    project = (
        db.query(models.Project)
        .filter(models.Project.id == project_id, models.Project.owner_id == current_user.id)
        .first()
    )
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # 이 프로젝트의 전체 코호트 로드
    cohorts = db.query(models.Cohort).filter(models.Cohort.project_id == project_id).all()

    # Phase 1 기본 통계 딕셔너리 초기화
    p1_stats = {"dose": 0, "cmax": 0, "tmax": 0, "t12": 0, "auc": 0, "dlt_rate": 0, "n_subjects": 0}
    pk_time_profile = []     # 스파게티 플롯 데이터 (subject별 농도-시간 곡선)
    dose_comparison_data = []  # 용량 비교 차트 데이터

    def get_phase(c):
        """코호트 demographics에서 임상 단계(1/2/3) 추출"""
        demo = c.demographics or {}
        return str(demo.get("phase", "1"))

    # 임상 단계별 코호트 분류
    p1_cohorts = [c for c in cohorts if get_phase(c) == "1"]
    p2_cohorts = [c for c in cohorts if get_phase(c) == "2"]
    p3_cohorts = [c for c in cohorts if get_phase(c) == "3"]
    has_phase2 = len(p2_cohorts) > 0
    has_phase3 = len(p3_cohorts) > 0

    if p1_cohorts:
        # 가장 최근 Phase 1 코호트 선택
        latest_p1 = sorted(p1_cohorts, key=lambda x: x.id, reverse=True)[0]

        # 약물 파라미터 안전 추출
        drug_params = latest_p1.drug_params or {}
        demographics = latest_p1.demographics or {}
        dose = float(drug_params.get("dose_mg") or 100.0)  # mg
        mw   = float(drug_params.get("mw") or 150.0)        # g/mol
        cl   = float(drug_params.get("cl") or 2.0)          # mL/min/kg
        vd   = float(drug_params.get("vd") or 1.5)          # L/kg
        fu   = float(drug_params.get("fu") or 0.8)          # 비결합형 분율
        n_subjects = demographics.get("n", 6)

        p1_stats["dose"] = dose
        p1_stats["n_subjects"] = n_subjects

        # t½ 계산: 0.693 × Vd(L/hr/kg) / CL(L/hr/kg)
        cl_l_hr_kg = cl * 0.06  # mL/min/kg → L/hr/kg
        if cl_l_hr_kg > 0:
            t12 = 0.693 * vd / cl_l_hr_kg
            p1_stats["t12"] = round(t12, 1)

        # mPBPK 시뮬레이션 결과 파싱
        results_raw = latest_p1.results_json
        # 결과 형식: 신형 {"simulation": [...], "ml_prediction": {...}} 또는 구형 [...]
        if isinstance(results_raw, dict):
            results = results_raw.get("simulation", [])
        else:
            results = results_raw or []

        if results and isinstance(results, list):
            valid_res = [r for r in results if isinstance(r, dict) and r.get("status") == "completed"]
            if valid_res:
                # Cmax/AUC 단위 변환 후 평균 계산
                cmax_vals = [(r.get("C_max") or 0) * mw / 1000000.0 for r in valid_res]  # µg/mL
                auc_vals  = [(r.get("AUC") or 0) * 24 * mw / 1000000.0 for r in valid_res]  # µg·hr/mL
                if cmax_vals:
                    p1_stats["cmax"] = round(sum(cmax_vals) / len(cmax_vals), 1)
                if auc_vals:
                    p1_stats["auc"] = round(sum(auc_vals) / len(auc_vals), 1)

                # PK 농도-시간 프로파일 추출 (최대 10 subject, 50포인트 다운샘플)
                import numpy as np
                for i, r in enumerate(valid_res[:10]):
                    if "time" in r and "C_plasma" in r:
                        times = np.array(r["time"]) * 24.0    # day → hour
                        concs = np.array(r["C_plasma"]) * mw  # nM → ng/mL
                        # 50포인트로 균등 다운샘플링
                        indices = np.linspace(0, len(times) - 1, 50, dtype=int)
                        pk_time_profile.append({
                            "id": i + 1,
                            "time": times[indices].tolist(),
                            "conc": concs[indices].tolist(),
                        })

        # 용량 비교 분석 실행 (50, 100, 150 mg + 실제 용량)
        from ..inference import run_dose_response_analysis
        sample_doses = [50.0, 100.0, 150.0]
        if dose not in sample_doses:
            sample_doses.append(dose)
        sample_doses.sort()
        dose_comparison_data = run_dose_response_analysis(
            cl_ml_min_kg=cl, vd_l_kg=vd, mw_g_mol=mw, fup=fu, compare_doses=sample_doses
        )

    # Phase 2 통계
    p2_stats = {"n_subjects": 0, "dose": 0}
    if p2_cohorts:
        latest_p2 = sorted(p2_cohorts, key=lambda x: x.id, reverse=True)[0]
        p2_stats["n_subjects"] = (latest_p2.demographics or {}).get("n", 0)
        p2_stats["dose"] = float((latest_p2.drug_params or {}).get("dose_mg") or 150.0)

    # Phase 3 통계
    p3_stats = {"n_subjects": 0}
    if p3_cohorts:
        latest_p3 = sorted(p3_cohorts, key=lambda x: x.id, reverse=True)[0]
        p3_stats["n_subjects"] = (latest_p3.demographics or {}).get("n", 0)

    return templates.TemplateResponse(
        "project_results.html",
        {
            "request": request,
            "user": current_user,
            "project": project,
            "cohorts": cohorts,
            "p1_stats": p1_stats,
            "p2_stats": p2_stats,
            "p3_stats": p3_stats,
            "has_phase2": has_phase2,
            "has_phase3": has_phase3,
            "pk_time_profile": pk_time_profile,
            "dose_comparison_data": dose_comparison_data,
            "sidebar_mode": "compact",
            "is_compact": True,
        },
    )


@router.post("/projects")
async def create_project(
    request: Request,
    title: str = Form(...),
    description: str = Form(None),
    db: Session = Depends(database.get_db),
):
    """
    새 프로젝트를 생성하고 대시보드로 리다이렉트합니다.

    Args:
        title: 프로젝트 제목 (필수)
        description: 프로젝트 설명 (선택)
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    new_project = models.Project(
        title=title,
        description=description,
        owner_id=current_user.id
    )
    db.add(new_project)
    db.commit()

    return RedirectResponse(url="/dashboard", status_code=303)


@router.get("/projects/{project_id}")
async def view_project(
    request: Request, project_id: int, db: Session = Depends(database.get_db)
):
    """
    프로젝트 상세 페이지를 렌더링합니다.

    SMILES 예측 히스토리와 코호트 시뮬레이션 입력 폼을 포함합니다.
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    project = (
        db.query(models.Project)
        .filter(models.Project.id == project_id, models.Project.owner_id == current_user.id)
        .first()
    )
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return templates.TemplateResponse(
        "project_detail.html",
        {
            "request": request,
            "user": current_user,
            "project": project,
            "sidebar_mode": "compact",
            "is_compact": True,
        },
    )


@router.delete("/projects/{project_id}")
async def delete_project(
    request: Request, project_id: int, db: Session = Depends(database.get_db)
):
    """
    프로젝트를 소프트 삭제합니다 (is_deleted=True).

    실제 DB 행을 삭제하지 않아 /dashboard/deleted 에서 복구 가능합니다.

    Raises:
        HTTPException(401): 미인증
        HTTPException(404): 프로젝트 없음 또는 소유권 없음
    """
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        raise HTTPException(status_code=401, detail="Not authenticated")

    # 소유권 포함 조회 (다른 사람 프로젝트는 404 반환)
    project = (
        db.query(models.Project)
        .filter(models.Project.id == project_id, models.Project.owner_id == current_user.id)
        .first()
    )
    if not project:
        raise HTTPException(status_code=404, detail="Project not found or permission denied")

    # 소프트 삭제 적용
    project.is_deleted = True
    db.commit()
    return {"message": "Project moved to deleted items"}
