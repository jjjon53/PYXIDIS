"""
app/services/llm_client.py — LLM 클라이언트 추상화 레이어
============================================================
IND 문서 생성에 사용되는 LLM(Large Language Model) API를 추상화합니다.
환경 변수(LLM_PROVIDER)를 통해 세 가지 제공자 중 하나를 선택할 수 있도록 합니다.

지원 제공자:
  - gemini (기본값): Google Gemini API - 복잡한 문서 생성에 권장
  - openai: OpenAI GPT API
  - ollama: 로컬 Ollama 서버 (인터넷 연결 불필요, 프라이버시 우선)

환경 변수:
  LLM_PROVIDER        = "gemini" | "openai" | "ollama"
  GEMINI_API_KEY      = Gemini API 키 (gemini 사용 시 필수)
  GEMINI_MODEL        = 모델명 (기본값: "gemini-2.5-flash")
  OPENAI_API_KEY      = OpenAI API 키 (openai 사용 시 필수)
  OPENAI_MODEL        = 모델명 (기본값: "gpt-4o-mini")
  OLLAMA_MODEL        = 모델명 (기본값: "gemma3:12b")
  OLLAMA_BASE_URL     = Ollama 서버 주소 (기본값: "http://localhost:11434")
"""

from abc import ABC, abstractmethod
import os


class LLMClient(ABC):
    """
    LLM 클라이언트 추상 베이스 클래스

    모든 LLM 클라이언트는 이 클래스를 상속받아 generate()를 구현해야 합니다.
    덕 타이핑(duck typing)을 통해 서비스 코드는 구체 클래스를 알 필요 없이
    같은 인터페이스로 다양한 LLM을 사용할 수 있습니다.
    """

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        LLM에 프롬프트를 전송하고 생성된 텍스트를 반환합니다.

        Args:
            system_prompt: 모델의 역할/행동 지침 (예: "당신은 규제 문서 작성자입니다")
            user_prompt: 실제 작성 요청 (데이터 포함 IND 문서 작성 요청)

        Returns:
            str: LLM이 생성한 텍스트 응답
        """
        pass


class OpenAIClient(LLMClient):
    """
    OpenAI GPT API 클라이언트

    ChatCompletion API를 사용하며, temperature=0.3으로 일관된 출력을 유지합니다.
    max_tokens=8192로 긴 IND 문서도 생성 가능합니다.
    """

    def __init__(self):
        from openai import OpenAI
        # 환경 변수에서 API 키와 모델명 로드
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """OpenAI ChatCompletion API로 텍스트 생성"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=8192,    # IND 문서의 긴 출력에 대응
            temperature=0.3,    # 낮은 temperature → 일관되고 사실적인 출력
        )
        return response.choices[0].message.content


class GeminiClient(LLMClient):
    """
    Google Gemini API 클라이언트 (IND 문서 생성에 권장)

    Gemini의 경우 OpenAI/Ollama와 달리 system/user 역할 분리가 없습니다.
    따라서 system_prompt와 user_prompt를 하나의 프롬프트로 결합하여 전송합니다.
    max_output_tokens=65536으로 전체 IND 문서 생성이 가능합니다.
    """

    def __init__(self):
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")

        genai.configure(api_key=api_key)
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.model = genai.GenerativeModel(self.model_name)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Gemini API로 텍스트 생성 (system + user 프롬프트 결합)"""
        # Gemini는 단일 프롬프트 방식 → system/user 구분을 명시적 태그로 구현
        full_prompt = f"""[SYSTEM INSTRUCTIONS]
{system_prompt}

[USER REQUEST]
{user_prompt}"""

        response = self.model.generate_content(
            full_prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 65536,  # 전체 IND 문서 생성을 위한 넉넉한 한도
            }
        )
        return response.text


class OllamaClient(LLMClient):
    """
    로컬 Ollama 서버 클라이언트 (인터넷 없이 사용 가능)

    Ollama를 통해 Gemma, LLaMA 등 오픈소스 LLM을 로컬에서 실행합니다.
    외부 API 비용 없이 사용할 수 있지만, GPU가 없으면 속도가 느릴 수 있습니다.
    """

    def __init__(self):
        self.model = os.getenv("OLLAMA_MODEL", "gemma3:12b")  # 기본: Gemma3 12B
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Ollama API로 텍스트 생성"""
        try:
            import ollama
        except ImportError:
            raise ImportError(
                "ollama 패키지가 설치되지 않았습니다. 설치 명령어: pip install ollama"
            )

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"]


def get_llm_client() -> LLMClient:
    """
    환경 변수 LLM_PROVIDER에 따라 적절한 LLM 클라이언트를 반환합니다.

    선택 기준:
    - 기본값(gemini): 복잡한 IND 문서 생성에 가장 적합 (긴 출력 지원)
    - openai: 일반적인 GPT 사용 환경에 적합
    - ollama: 보안/프라이버시가 중요하거나, 인터넷이 없는 환경에 적합

    Returns:
        LLMClient: 설정된 제공자의 클라이언트 인스턴스
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "openai":
        return OpenAIClient()
    elif provider == "gemini":
        return GeminiClient()
    else:
        return OllamaClient()
