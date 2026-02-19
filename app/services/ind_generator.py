"""
app/services/ind_generator.py — IND 문서 생성 서비스
=====================================================
LLM을 사용하여 FDA IND(임상시험계획) 신청서 초안을 생성하고
Markdown → DOCX 변환까지 수행하는 서비스 레이어입니다.

처리 흐름:
  1. 입력 데이터(약물 정보, PK, 안전성 데이터)로 프롬프트 구성
  2. LLM 클라이언트 (Gemini/OpenAI/Ollama)에 프롬프트 전송
  3. LLM 출력 후처리: 비정형 Markdown 테이블 정리
  4. DOCX 파일 생성 (data/generated_ind/ 저장)
  5. 생성된 텍스트, 파일 경로, 파일명 반환

출력 파일 위치:
  {project_root}/data/generated_ind/IND_Section8_{drug_name}_{uuid}.docx
"""

from app.services.llm_client import get_llm_client
from app.services.prompts import get_system_prompt, get_user_prompt
from app.services.docx_template import generate_docx
import os
import uuid
import re


def clean_markdown_tables(text: str) -> str:
    """
    LLM 출력에서 비정형 Markdown 테이블 구분 행을 정규화합니다.

    LLM이 종종 구분 행에 과도하게 긴 대시(---)를 사용하는 경우가 있습니다.
    예: |:--------------------------------------|:------|
    이를 |:---|:---| 형태로 정규화하여 DOCX 변환 시 오류를 방지합니다.

    Args:
        text: LLM이 생성한 원본 Markdown 텍스트

    Returns:
        str: 테이블 구분 행이 정규화된 텍스트
    """
    def fix_separator_row(match):
        """정규식으로 매칭된 구분 행 한 줄을 정상화"""
        row = match.group(0)
        cells = row.split('|')
        fixed_cells = []
        for cell in cells:
            cell = cell.strip()
            if not cell:
                fixed_cells.append('')
                continue
            # 구분 셀 감지: 대시와 콜론만으로 구성된 셀
            if re.match(r'^:?-+:?$', cell):
                # 정렬 방향 유지 (왼쪽/가운데/오른쪽)
                if cell.startswith(':') and cell.endswith(':'):
                    fixed_cells.append(':---:')  # 가운데 정렬
                elif cell.startswith(':'):
                    fixed_cells.append(':---')   # 왼쪽 정렬
                elif cell.endswith(':'):
                    fixed_cells.append('---:')   # 오른쪽 정렬
                else:
                    fixed_cells.append('---')    # 기본 정렬
            else:
                fixed_cells.append(cell)
        return '|'.join(fixed_cells)

    # 구분 행 패턴 정규화 (|---|---| 형태, 과도한 대시 포함)
    separator_pattern = r'\|[\s:]*-{3,}[\s:]*(?:\|[\s:]*-{3,}[\s:]*)+\|?'
    text = re.sub(separator_pattern, fix_separator_row, text)

    # 그 외 10개 이상의 연속 대시를 3개로 축약
    text = re.sub(r'-{10,}', '---', text)

    return text


class INDGeneratorService:
    """
    IND 문서 생성 서비스

    LLM 클라이언트를 초기화하고, 입력 데이터를 프롬프트로 변환한 뒤
    LLM 응답을 DOCX 파일로 저장합니다.

    사용 예:
        service = INDGeneratorService()
        result = service.generate_ind_draft(data)
        # result = {"text": "...", "file_path": "/path/to/file.docx", "filename": "IND_...docx"}
    """

    def __init__(self):
        # 환경 변수(LLM_PROVIDER)에 따라 적절한 LLM 클라이언트 자동 선택
        self.llm_client = get_llm_client()

    def generate_ind_draft(self, data: dict) -> dict:
        """
        IND 신청서 초안을 생성하고 DOCX 파일로 저장합니다.

        Args:
            data: IND 생성에 필요한 입력 데이터 딕셔너리
                  필수 키: drug_name, smiles, dose_mg, cmax, auc, t_half 등
                  선택 키: applicant_name, pi_name, indication, mechanism 등

        Returns:
            dict: 다음 키를 포함하는 딕셔너리
                  - "text": LLM이 생성한 Markdown 텍스트
                  - "file_path": 저장된 DOCX 파일의 절대 경로
                  - "filename": DOCX 파일명 (IND_Section8_{약물명}_{uuid}.docx)

        Raises:
            RuntimeError: LLM API 호출 실패 시
        """
        # 1. 프롬프트 구성
        system_prompt = get_system_prompt()
        user_prompt = get_user_prompt(data)

        # 2. LLM 호출
        try:
            generated_text = self.llm_client.generate(system_prompt, user_prompt)
        except Exception as e:
            raise RuntimeError(f"LLM 생성 실패: {str(e)}")

        # 3. 후처리: 비정형 Markdown 테이블 구분 행 정규화
        generated_text = clean_markdown_tables(generated_text)

        # 4. 출력 디렉터리 결정 (services → app → root → data/generated_ind)
        services_dir = os.path.dirname(os.path.abspath(__file__))
        app_dir      = os.path.dirname(services_dir)   # app/
        root_dir     = os.path.dirname(app_dir)         # 프로젝트 루트

        output_dir = os.path.join(root_dir, "data", "generated_ind")
        os.makedirs(output_dir, exist_ok=True)  # 디렉터리 없으면 자동 생성

        # 5. 안전한 파일명 생성 (특수문자 제거, 중복 방지를 위해 UUID 8자 첨부)
        drug_name = "".join(
            [c for c in data.get("drug_name", "Draft") if c.isalnum() or c in (" ", "_", "-")]
        ).strip()
        filename  = f"IND_Section8_{drug_name}_{uuid.uuid4().hex[:8]}.docx"
        file_path = os.path.join(output_dir, filename)

        # 6. DOCX 변환 및 저장
        generate_docx(generated_text, file_path)

        return {"text": generated_text, "file_path": file_path, "filename": filename}
