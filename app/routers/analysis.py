"""
app/routers/analysis.py — SMILES 예측 분석 라우터
===================================================
사용자가 프로젝트 내에서 SMILES 문자열을 입력하면
AI 추론 엔진(inference.py)을 호출하여 PK/독성 예측을 수행하고
결과를 DB에 저장합니다.

엔드포인트:
  POST /projects/{project_id}/predict
    → SMILES 입력 → inference 엔진 실행 → DB 저장 → 프로젝트 상세 페이지로 리다이렉트
"""

from fastapi import APIRouter, Depends, HTTPException, status, Request, Form
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session
from typing import Optional

from .. import schemas, models, database, auth
from ..inference import engine as ai_engine

router = APIRouter(tags=["Analysis"])


@router.post("/projects/{project_id}/predict")
async def run_analysis(
    request: Request,
    project_id: int,
    smiles: str = Form(...),
    db: Session = Depends(database.get_db)
):
    """
    SMILES 구조에 대한 PK/독성 예측을 실행하고 DB에 저장합니다.

    처리 흐름:
      1. 쿠키 인증 → 사용자 확인
      2. 프로젝트 소유권 검증
      3. inference 엔진(PKSmart + 독성 모델)으로 예측 실행
      4. 예측 결과를 JSON 형태로 predictions 테이블에 저장
      5. 프로젝트 상세 페이지로 리다이렉트

    Args:
        project_id: 예측 결과를 저장할 프로젝트 ID
        smiles: 입력 SMILES 문자열 (HTML 폼에서 전달)

    Returns:
        303 리다이렉트 → /projects/{project_id}

    Raises:
        404: 프로젝트가 없거나 소유권이 없을 때
    """
    # 쿠키 기반 인증 확인
    token = request.cookies.get("access_token")
    if not token:
        return RedirectResponse(url="/login")

    _, _, param = token.partition(" ")
    current_user = await auth.get_current_user(token=param, db=db)

    # 프로젝트 소유권 확인
    project = db.query(models.Project).filter(
        models.Project.id == project_id,
        models.Project.owner_id == current_user.id
    ).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # 추론 엔진 실행
    try:
        prediction_result = ai_engine.predict(smiles)

        if "error" in prediction_result:
            # 예측 오류 발생 시 프로젝트 페이지로 되돌아감
            print(f"[예측 오류] {prediction_result['error']}")
            return RedirectResponse(url=f"/projects/{project_id}", status_code=303)

        # 예측 결과를 DB에 저장
        # SQLAlchemy JSON 컬럼이 직렬화를 자동 처리
        new_prediction = models.Prediction(
            project_id=project_id,
            smiles=smiles,
            result_json=prediction_result
        )
        db.add(new_prediction)
        db.commit()

    except Exception as e:
        print(f"[분석 실패] {e}")

    # 예측 완료 후 프로젝트 상세 페이지로 리다이렉트
    return RedirectResponse(url=f"/projects/{project_id}", status_code=303)
