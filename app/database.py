"""
app/database.py — SQLAlchemy 데이터베이스 연결 설정
=====================================================
SQLite 기반의 로컬 데이터베이스 엔진과 세션을 설정합니다.
FastAPI 라우터에서 `Depends(get_db)` 패턴으로 세션을 주입받아 사용합니다.

데이터베이스 파일: pksmart.db (프로젝트 루트에 자동 생성)
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# SQLite 데이터베이스 파일 경로 (애플리케이션 실행 위치 기준 상대 경로)
SQLALCHEMY_DATABASE_URL = "sqlite:///./pksmart.db"

# 데이터베이스 엔진 생성
# check_same_thread=False: FastAPI의 비동기 환경에서 여러 스레드가 동일 연결을 사용할 수 있도록 설정
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

# 세션 팩토리: DB 트랜잭션 단위로 사용
# autocommit=False: 명시적 commit()이 필요 (안전한 트랜잭션 관리)
# autoflush=False: 명시적 flush() 전까지 INSERT/UPDATE를 보류
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ORM 모델의 Base 클래스 (models.py에서 상속받아 테이블 정의)
Base = declarative_base()


def get_db():
    """
    FastAPI 의존성 주입용 DB 세션 제공 함수

    라우터에서 `db: Session = Depends(get_db)` 형태로 사용합니다.
    요청 처리가 끝나면(성공 또는 예외 발생 시) 세션을 자동으로 종료합니다.

    Yields:
        Session: SQLAlchemy DB 세션 객체
    """
    db = SessionLocal()
    try:
        yield db  # 라우터에 세션 전달
    finally:
        db.close()  # 요청 완료 후 세션 반환 (연결 풀로 돌아감)
