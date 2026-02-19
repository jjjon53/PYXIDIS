"""
app/routers/auth.py — 인증 관련 HTTP 라우터
=============================================
회원가입, 로그인, 로그아웃, JWT 토큰 발급 엔드포인트를 제공합니다.

엔드포인트 목록:
  GET  /login    → 로그인 페이지 렌더링
  GET  /signup   → 회원가입 페이지 렌더링
  POST /signup   → 회원가입 처리 (이메일 중복 확인 후 저장)
  POST /token    → JWT 액세스 토큰 발급 (API 클라이언트용)
  POST /login    → 웹 폼 로그인 처리 (쿠키에 토큰 저장)
  GET  /logout   → 로그아웃 (쿠키 삭제 후 로그인 페이지로 리다이렉트)

인증 방식:
  - API 클라이언트: Authorization 헤더의 Bearer 토큰
  - 웹 브라우저: httponly 쿠키 (access_token)
"""

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status, Request, Form
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from .. import schemas, models, database, auth

router = APIRouter(tags=["Authentication"])
templates = Jinja2Templates(directory="app/templates")


@router.get("/login")
def login_page(request: Request):
    """로그인 HTML 페이지를 렌더링합니다."""
    return templates.TemplateResponse("login.html", {"request": request})


@router.get("/signup")
def signup_page(request: Request):
    """회원가입 HTML 페이지를 렌더링합니다."""
    return templates.TemplateResponse("signup.html", {"request": request})


@router.post("/signup")
async def signup(
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(database.get_db)
):
    """
    회원가입을 처리합니다.

    이메일 중복 확인 → 비밀번호 해싱 → DB 저장 → 로그인 페이지 리다이렉트 순으로 진행합니다.
    이미 가입된 이메일이면 에러 메시지와 함께 회원가입 페이지를 다시 렌더링합니다.
    """
    # 이미 등록된 이메일인지 확인
    db_user = db.query(models.User).filter(models.User.email == email).first()
    if db_user:
        return templates.TemplateResponse(
            "signup.html",
            {"request": request, "error": "Email already registered"}
        )

    # 비밀번호 해싱 후 새 사용자 저장
    hashed_password = auth.get_password_hash(password)
    new_user = models.User(email=email, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    # 가입 성공 → 로그인 페이지로 리다이렉트
    return RedirectResponse(url="/login?msg=Registered successfully", status_code=303)


@router.post("/token")
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(database.get_db)
):
    """
    JWT 액세스 토큰을 발급합니다 (API 클라이언트용).

    OAuth2 Password Flow를 따르며, username 필드에 이메일을 입력합니다.
    인증에 성공하면 {"access_token": "...", "token_type": "bearer"} 형태로 반환합니다.

    Raises:
        HTTPException(401): 이메일 또는 비밀번호가 올바르지 않을 때
    """
    # 이메일로 사용자 조회 후 비밀번호 검증
    user = db.query(models.User).filter(models.User.email == form_data.username).first()
    if not user or not auth.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 유효 기간 설정 후 토큰 생성
    access_token_expires = timedelta(minutes=auth.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = auth.create_access_token(
        data={"sub": user.email},
        expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/login")
async def login_web(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(database.get_db)
):
    """
    웹 폼 로그인을 처리합니다.

    인증 성공 시 JWT 토큰을 httponly 쿠키에 저장하고 대시보드로 리다이렉트합니다.
    httponly 쿠키는 JavaScript에서 접근할 수 없어 XSS 공격으로부터 토큰을 보호합니다.
    """
    user = db.query(models.User).filter(models.User.email == email).first()
    if not user or not auth.verify_password(password, user.hashed_password):
        # 인증 실패: 에러 메시지와 함께 로그인 페이지 재렌더링
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Invalid credentials"}
        )

    # 토큰 생성
    access_token = auth.create_access_token(data={"sub": user.email})

    # 대시보드 리다이렉트 + 쿠키 설정
    response = RedirectResponse(url="/dashboard", status_code=303)
    response.set_cookie(
        key="access_token",
        value=f"Bearer {access_token}",
        httponly=True  # JavaScript 접근 차단 (XSS 방어)
    )
    return response


@router.get("/logout")
def logout():
    """
    로그아웃을 처리합니다.

    access_token 쿠키를 삭제하고 로그인 페이지로 리다이렉트합니다.
    """
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("access_token")
    return response
