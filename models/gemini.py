import os
from google import genai
from google.genai import types
from models.base import BaseModel
from models._prompts import CLINICAL_SYSTEM_PROMPT


class GeminiModel(BaseModel):
    name = "gemini-1.5-flash"

    def __init__(self):
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def generate(self, question: str, context: str) -> str:
        response = self._client.models.generate_content(
            model="gemini-1.5-flash",
            contents=f"Context: {context}\n\nQuestion: {question}",
            config=types.GenerateContentConfig(system_instruction=CLINICAL_SYSTEM_PROMPT),
        )
        return response.text.strip()
