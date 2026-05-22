import os
from groq import Groq
from models.base import BaseModel
from models._prompts import CLINICAL_SYSTEM_PROMPT


class GroqLlamaModel(BaseModel):
    name = "llama-3.3-70b"

    def __init__(self):
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"])

    def generate(self, question: str, context: str) -> str:
        response = self._client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": CLINICAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
            ],
        )
        return response.choices[0].message.content.strip()
