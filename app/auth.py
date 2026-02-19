"""
app/auth.py — JWT 기반 인증/인가 모듈
=======================================
회원가입, 로그인, 토큰 발급, 현재 사용자 식별 기능을 제공합니다.

구현 방식:
- 비밀번호 해싱: bcrypt (passlib)
- 토큰 형식: JWT (python-jose)
- 토큰 전달: Bearer 토큰 (Authorization 헤더)
- 토큰 유효 기간: 기본 30분 (ACCESS_TOKEN_EXPIRE_MINUTES)
"""

from datetime import datetime, timedelta
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from . import schemas, models, database

# ─────────────────────────────────────────────
# JWT 설정값
# ─────────────────────────────────────────────

# ⚠️ 프로덕션 배포 시 반드시 환경 변수(.env)로 교체할 것
SECRET_KEY = "pksmart_secret_key_change_me_in_prod"
ALGORITHM = "HS256"                    # JWT 서명 알고리즘
ACCESS_TOKEN_EXPIRE_MINUTES = 30       # 액세스 토큰 유효 시간 (분)

# bcrypt 비밀번호 해싱 컨텍스트
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# OAuth2 Bearer 토큰 스키마 (tokenUrl: 로그인 엔드포인트 경로)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    평문 비밀번호와 저장된 해시 비밀번호를 비교합니다.

    Args:
        plain_password: 사용자가 로그인 시 입력한 평문 비밀번호
        hashed_password: DB에 저장된 bcrypt 해시 비밀번호

    Returns:
        bool: 일치하면 True, 불일치하면 False
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    평문 비밀번호를 bcrypt 해시로 변환합니다.

    Args:
        password: 회원가입 시 입력한 평문 비밀번호

    Returns:
        str: bcrypt 해시 문자열 (DB에 저장)
    """
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    JWT 액세스 토큰을 생성합니다.

    Args:
        data: 토큰에 담을 클레임 딕셔너리 (보통 {"sub": email})
        expires_delta: 유효 기간 (지정하지 않으면 15분 기본값 적용)

    Returns:
        str: 인코딩된 JWT 문자열
    """
    to_encode = data.copy()

    # 만료 시각 계산
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)  # 기본 15분

    to_encode.update({"exp": expire})  # 만료 클레임 추가
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(database.get_db)
) -> models.User:
    """
    요청 헤더의 Bearer 토큰을 검증하고 현재 사용자 객체를 반환합니다.

    FastAPI 라우터에서 `Depends(get_current_user)`로 사용합니다.
    토큰이 유효하지 않거나 사용자가 없으면 401 Unauthorized를 반환합니다.

    Args:
        token: Authorization 헤더의 Bearer 토큰 (FastAPI가 자동 추출)
        db: SQLAlchemy DB 세션

    Returns:
        models.User: 인증된 사용자 ORM 객체

    Raises:
        HTTPException(401): 토큰 유효성 검사 실패 또는 사용자 없을 때
    """
    # 인증 실패 시 반환할 예외 미리 정의
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        # JWT 디코딩 및 이메일(sub 클레임) 추출
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
        token_data = schemas.UserBase(email=email)
    except JWTError:
        # 서명 불일치, 만료 등 JWT 오류
        raise credentials_exception

    # DB에서 이메일로 사용자 조회
    user = db.query(models.User).filter(models.User.email == token_data.email).first()
    if user is None:
        raise credentials_exception

    return user
