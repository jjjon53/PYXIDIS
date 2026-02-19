"""
app/routers/dashboard.py — 대시보드 관련 라우터
=================================================
로그인한 사용자의 대시보드, 프로젝트 목록, 시뮬레이션 결과,
IND 보고서 목록, 삭제함 등 메인 UI 페이지를 제공합니다.

모든 엔드포인트는 쿠키 기반 JWT 인증을 거칩니다.
미인증 요청은 /login 페이지로 리다이렉트합니다.

엔드포인트 목록:
  GET    /dashboard                          → 메인 대시보드
  GET    /dashboard/projects                 → 전체 프로젝트 목록
  GET    /dashboard/results                  → 전체 시뮬레이션 결과 목록
  GET    /dashboard/ind-reports              → IND 보고서 목록
  GET    /dashboard/reports/{id}             → IND 보고서 상세
  GET    /dashboard/share                    → 공유 요약
  GET    /dashboard/users                    → 사용자 관리
  DELETE /dashboard/reports/{id}             → IND 보고서 소프트 삭제
  GET    /dashboard/deleted                  → 삭제함 보기
  POST   /dashboard/restore/{type}/{id}      → 삭제된 항목 복구
  DELETE /dashboard/permanent/{type}/{id}    → 영구 삭제
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from datetime import datetime

from .. import models, database, auth

router = APIRouter(tags=["Dashboard"])
templates = Jinja2Templates(directory="app/templates")


def _get_auth_user(token: str | None, db: Session):
    """
    쿠키 토큰 유효성 검사 헬퍼 (내부용).

    쿠키 토큰 문자열("Bearer <jwt>")에서 JWT를 추출합니다.
    사용처: 각 라우터에서 인증 체크 시 공통 패턴으로 사용.
    """
    if not token:
        return None, token
    _, _, param = token.partition(" ")
    return param, None


@router.get("/dashboard")
async def dashboard(request: Request, db: Session = Depends(database.get_db)):
    """
    메인 대시보드를 렌더링합니다.

    사용자의 프로젝트, 시뮬레이션 결과(코호트가 있는 프로젝트),
    IND 보고서를 한 화면에 모아 보여줍니다.
    """
    # 쿠키에서 인증 토큰 추출 후 사용자 확인
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    # 1. 내 프로젝트 목록 (소프트 삭제되지 않은 것만)
    projects = (
        db.query(models.Project)
        .filter(
            models.Project.owner_id == current_user.id,
            models.Project.is_deleted == False,
        )
        .all()
    )

    # 2. 코호트(시뮬레이션 결과)가 있는 프로젝트만 Results 섹션에 노출
    # distinct()로 여러 코호트를 가진 프로젝트가 중복 출력되지 않도록 처리
    results = (
        db.query(models.Project)
        .join(models.Cohort)
        .filter(
            models.Project.owner_id == current_user.id,
            models.Project.is_deleted == False,
        )
        .distinct()
        .all()
    )

    # 3. IND 보고서 (생성일 역순, 소프트 삭제 제외)
    ind_reports = (
        db.query(models.INDReport)
        .filter(models.INDReport.is_deleted == False)
        .order_by(models.INDReport.created_at.desc())
        .all()
    )

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "user": current_user,
            "projects": projects,
            "results": results,
            "ind_reports": ind_reports,
            "sidebar_mode": "default",
        },
    )


@router.get("/dashboard/projects")
async def view_all_projects(request: Request, db: Session = Depends(database.get_db)):
    """전체 프로젝트 목록 페이지를 렌더링합니다."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    projects = (
        db.query(models.Project)
        .filter(
            models.Project.owner_id == current_user.id,
            models.Project.is_deleted == False,
        )
        .all()
    )

    return templates.TemplateResponse(
        "projects_list.html",
        {"request": request, "user": current_user, "projects": projects, "sidebar_mode": "default"},
    )


@router.get("/dashboard/results")
async def view_all_results(request: Request, db: Session = Depends(database.get_db)):
    """시뮬레이션 결과(코호트가 있는 프로젝트) 전체 목록 페이지를 렌더링합니다."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    results = (
        db.query(models.Project)
        .join(models.Cohort)
        .filter(
            models.Project.owner_id == current_user.id,
            models.Project.is_deleted == False,
        )
        .distinct()
        .all()
    )

    return templates.TemplateResponse(
        "results_list.html",
        {"request": request, "user": current_user, "results": results, "sidebar_mode": "default"},
    )


@router.get("/dashboard/ind-reports")
async def view_all_ind_reports(request: Request, db: Session = Depends(database.get_db)):
    """IND 보고서 전체 목록 페이지를 렌더링합니다."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    ind_reports = (
        db.query(models.INDReport)
        .filter(models.INDReport.is_deleted == False)
        .order_by(models.INDReport.created_at.desc())
        .all()
    )

    # 보고서 목록 내 모달에서 사용할 시뮬레이션 결과 프로젝트 목록
    results = (
        db.query(models.Project)
        .join(models.Cohort)
        .filter(models.Project.owner_id == current_user.id)
        .distinct()
        .all()
    )

    return templates.TemplateResponse(
        "ind_reports_list.html",
        {
            "request": request,
            "user": current_user,
            "ind_reports": ind_reports,
            "results": results,
            "sidebar_mode": "default",
        },
    )


@router.get("/dashboard/reports/{report_id}")
async def view_report_detail(
    request: Request, report_id: int, db: Session = Depends(database.get_db)
):
    """
    IND 보고서 상세 페이지를 렌더링합니다.

    완료된(Completed) 보고서는 스토어된 메타데이터를 쿼리 파라미터로 변환하여
    /ind-generator/export-fda1571 미리보기 페이지로 자동 리다이렉트합니다.
    """
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    # 보고서 조회
    report = db.query(models.INDReport).filter(models.INDReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    # 메타데이터에서 폼 데이터 추출 (없으면 빈 딕셔너리 사용)
    form_data = report.meta_data if report.meta_data else {}

    # 완료 상태 보고서는 FDA-1571 PDF 미리보기로 리다이렉트
    if report.status == "Completed" and form_data:
        from urllib.parse import urlencode
        params = {
            "project_id": report.project_id or "",
            "applicant_name": form_data.get("applicant_name", ""),
            "applicant_address": form_data.get("applicant_address", ""),
            "applicant_phone": form_data.get("applicant_phone", ""),
            "pi_name": form_data.get("pi_name", ""),
            "drug_name": form_data.get("drug_name", ""),
            "smiles": form_data.get("smiles", ""),
            "indication": form_data.get("indication", ""),
            "dose_mg": form_data.get("dose_mg", ""),
            "cmax": form_data.get("cmax", ""),
            "auc": form_data.get("auc", ""),
            "t_half": form_data.get("t_half", ""),
            "vss": form_data.get("vss", ""),
            "herg_margin": form_data.get("herg_margin", ""),
            "hepato_risk": form_data.get("hepato_risk", ""),
            "risk_category": form_data.get("risk_category", ""),
        }
        # 빈 값 제외 후 쿼리 문자열 생성
        query_string = urlencode({k: v for k, v in params.items() if v})
        return RedirectResponse(url=f"/ind-generator/export-fda1571?{query_string}")

    return templates.TemplateResponse(
        "ind_report_detail.html",
        {
            "request": request,
            "user": current_user,
            "report": report,
            "form_data": form_data,
            "sidebar_mode": "compact",
        },
    )


@router.get("/dashboard/share")
async def share_summary(request: Request, db: Session = Depends(database.get_db)):
    """공유 요약 페이지를 렌더링합니다 (데모: 전체 프로젝트 표시)."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    # 데모용: 모든 프로젝트를 공유된 항목으로 표시
    shared_items = db.query(models.Project).all()

    return templates.TemplateResponse(
        "share_summary.html",
        {"request": request, "user": current_user, "shared_items": shared_items, "sidebar_mode": "default"},
    )


@router.get("/dashboard/users")
async def user_management(request: Request, db: Session = Depends(database.get_db)):
    """사용자 관리 페이지를 렌더링합니다 (전체 사용자 목록 표시)."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    users = db.query(models.User).all()

    return templates.TemplateResponse(
        "user_management.html",
        {"request": request, "user": current_user, "users": users, "sidebar_mode": "default"},
    )


@router.delete("/dashboard/reports/{report_id}")
async def delete_ind_report(
    request: Request, report_id: int, db: Session = Depends(database.get_db)
):
    """
    IND 보고서를 소프트 삭제합니다 (is_deleted=True).

    실제 DB 행을 삭제하지 않고 플래그만 설정합니다.
    삭제된 항목은 /dashboard/deleted 에서 조회 및 복구 가능합니다.

    Raises:
        HTTPException(401): 미인증 요청
        HTTPException(403): 타인 보고서 삭제 시도
        HTTPException(404): 보고서 없음
    """
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        raise HTTPException(status_code=401, detail="Not authenticated")

    report = db.query(models.INDReport).filter(models.INDReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    # 프로젝트 소유권 확인 (타인 보고서는 삭제 불가)
    if report.project and report.project.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")

    # 소프트 삭제 처리
    report.is_deleted = True
    db.commit()
    return {"message": "Report moved to deleted items"}


@router.get("/dashboard/deleted")
async def view_deleted_objects(request: Request, db: Session = Depends(database.get_db)):
    """삭제된 프로젝트와 IND 보고서 목록 페이지를 렌더링합니다."""
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        return RedirectResponse(url="/login")

    # 삭제된 프로젝트 조회
    deleted_projects = (
        db.query(models.Project)
        .filter(
            models.Project.owner_id == current_user.id,
            models.Project.is_deleted == True,
        )
        .all()
    )

    # 삭제된 IND 보고서 조회 (내 프로젝트에 속한 것만)
    deleted_reports = (
        db.query(models.INDReport)
        .join(models.Project)
        .filter(
            models.Project.owner_id == current_user.id,
            models.INDReport.is_deleted == True,
        )
        .all()
    )

    return templates.TemplateResponse(
        "deleted_objects.html",
        {
            "request": request,
            "user": current_user,
            "deleted_projects": deleted_projects,
            "deleted_reports": deleted_reports,
            "sidebar_mode": "default",
        },
    )


@router.post("/dashboard/restore/{type}/{id}")
async def restore_object(
    request: Request, type: str, id: int, db: Session = Depends(database.get_db)
):
    """
    소프트 삭제된 항목(프로젝트 또는 IND 보고서)을 복구합니다.

    Args:
        type: 복구 대상 유형 ("project" | "report")
        id: 복구할 항목의 DB ID
    """
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401)
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        raise HTTPException(status_code=401)

    obj = None
    if type == "project":
        obj = (
            db.query(models.Project)
            .filter(models.Project.id == id, models.Project.owner_id == current_user.id)
            .first()
        )
    elif type == "report":
        obj = (
            db.query(models.INDReport)
            .join(models.Project)
            .filter(models.INDReport.id == id, models.Project.owner_id == current_user.id)
            .first()
        )

    if not obj:
        raise HTTPException(status_code=404, detail="Not found")

    # is_deleted 플래그 해제로 복구
    obj.is_deleted = False
    db.commit()
    return {"status": "success"}


@router.delete("/dashboard/permanent/{type}/{id}")
async def permanent_delete_object(
    request: Request, type: str, id: int, db: Session = Depends(database.get_db)
):
    """
    항목을 DB에서 영구 삭제합니다.

    ⚠️ 복구 불가능한 작업입니다. 삭제 확인 다이얼로그 후 호출하세요.

    Args:
        type: 삭제 대상 유형 ("project" | "report")
        id: 삭제할 항목의 DB ID
    """
    token = request.cookies.get("access_token")
    if not token:
        raise HTTPException(status_code=401)
    try:
        _, _, param = token.partition(" ")
        current_user = await auth.get_current_user(token=param, db=db)
    except Exception:
        raise HTTPException(status_code=401)

    obj = None
    if type == "project":
        obj = (
            db.query(models.Project)
            .filter(models.Project.id == id, models.Project.owner_id == current_user.id)
            .first()
        )
    elif type == "report":
        obj = (
            db.query(models.INDReport)
            .join(models.Project)
            .filter(models.INDReport.id == id, models.Project.owner_id == current_user.id)
            .first()
        )

    if not obj:
        raise HTTPException(status_code=404, detail="Not found")

    db.delete(obj)  # 실제 DB 행 삭제 (복구 불가)
    db.commit()
    return {"status": "success"}
