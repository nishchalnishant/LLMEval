import httpx
from models.base import BaseModel
from models._prompts import CLINICAL_SYSTEM_PROMPT


class MistralVLLMModel(BaseModel):
    name = "mistral-7b-clinical"

    def __init__(self, endpoint: str = "http://localhost:8000"):
        self._endpoint = endpoint
        self._available = self._check_availability()

    def _check_availability(self) -> bool:
        try:
            httpx.get(f"{self._endpoint}/health", timeout=2.0)
            return True
        except Exception:
            print(f"Warning: vLLM endpoint {self._endpoint} is unreachable. Skipping Mistral-7B.")
            return False

    @property
    def available(self) -> bool:
        return self._available

    def generate(self, question: str, context: str) -> str:
        if not self._available:
            raise RuntimeError("ClinicalQA endpoint is not available")
        response = httpx.post(
            f"{self._endpoint}/answer",
            json={"context": context, "question": question},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()["answer"].strip()
