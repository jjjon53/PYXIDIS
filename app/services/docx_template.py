"""
app/services/docx_template.py — Markdown → DOCX 변환 모듈
===========================================================
LLM이 생성한 Markdown 형식의 IND 문서를 Microsoft Word(.docx) 파일로 변환합니다.

변환 규칙:
  ## 제목   → Word 1단계 헤딩 (Heading 1)
  ### 제목  → Word 2단계 헤딩 (Heading 2)
  #### 제목 → Word 3단계 헤딩 (Heading 3)
  일반 텍스트 → Normal 스타일 문단

폰트 설정:
  - 기본 폰트: Times New Roman 12pt (FDA 규제 문서 표준)

면책 고지:
  마지막 페이지에 AI 생성 문서임을 명시하는 면책 고지를 자동 추가합니다.
"""

from docx import Document
from docx.shared import Pt
import os


class INDDocxGenerator:
    """
    IND 문서 DOCX 생성기

    python-docx 라이브러리를 사용하여 Markdown 텍스트를
    구조화된 Word 문서로 변환합니다.
    """

    def __init__(self):
        """기본 Word 문서 초기화 및 스타일 설정"""
        self.doc = Document()
        self._set_styles()

    def _set_styles(self):
        """
        문서 기본 스타일을 FDA 규제 문서 표준으로 설정합니다.

        Times New Roman 12pt로 Normal 스타일을 지정합니다.
        """
        style = self.doc.styles["Normal"]
        font = style.font
        font.name = "Times New Roman"  # FDA 문서 표준 폰트
        font.size = Pt(12)             # FDA 문서 표준 크기

    def add_content(self, text: str):
        """
        Markdown 텍스트를 파싱하여 Word 문서 요소로 추가합니다.

        Args:
            text: LLM이 생성한 (정규화된) Markdown 텍스트
        """
        lines = text.split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## "):
                # ## 헤딩 → Heading 1
                self.doc.add_heading(stripped[3:], level=1)
            elif stripped.startswith("### "):
                # ### 헤딩 → Heading 2
                self.doc.add_heading(stripped[4:], level=2)
            elif stripped.startswith("#### "):
                # #### 헤딩 → Heading 3
                self.doc.add_heading(stripped[5:], level=3)
            elif stripped:
                # 그 외 비어있지 않은 텍스트 → 일반 문단
                self.doc.add_paragraph(stripped)

    def add_disclaimer(self):
        """
        문서 마지막에 AI 생성 문서 면책 고지를 추가합니다.

        실제 임상시험 제출용이 아닌 프로토타입 시연 목적임을 명시합니다.
        실험 데이터나 전문 규제 검토를 대체하지 않습니다.
        """
        self.doc.add_page_break()
        p = self.doc.add_paragraph()
        run = p.add_run(
            "DISCLAIMER: This document is an AI-generated draft for prototype demonstration "
            "purposes only. It does NOT replace experimental data or professional regulatory "
            "review. Verify all values against original study reports."
        )
        run.bold = True  # 면책 고지를 굵은 글씨로 강조

    def save(self, output_path: str):
        """
        Word 문서를 파일로 저장합니다.

        Args:
            output_path: 저장할 .docx 파일의 절대 경로
        """
        self.doc.save(output_path)


def generate_docx(content: str, output_path: str):
    """
    Markdown 텍스트를 DOCX 파일로 변환하는 편의 함수입니다.

    INDDocxGenerator를 초기화하고 내용 추가, 면책 고지 추가, 저장을 순서대로 실행합니다.

    Args:
        content: LLM이 생성한 Markdown 형식의 IND 문서 텍스트
        output_path: 저장할 .docx 파일 경로
    """
    generator = INDDocxGenerator()
    generator.add_content(content)   # Markdown → Word 구조 변환
    generator.add_disclaimer()        # 면책 고지 추가
    generator.save(output_path)       # 파일 저장
