import os
import shelve
import threading
from google import genai

_CACHE_PATH = os.environ.get("JUDGE_CACHE_PATH", ".eval_cache")
_CLIENT: genai.Client | None = None
_LOCK = threading.Lock()


def set_cache_path(path: str) -> None:
    global _CACHE_PATH
    _CACHE_PATH = path


def get_cache_path() -> str:
    return _CACHE_PATH


def _get_client() -> genai.Client:
    global _CLIENT
    if _CLIENT is None:
        with _LOCK:
            if _CLIENT is None:
                api_key = os.environ.get("GEMINI_API_KEY")
                if not api_key:
                    raise EnvironmentError("GEMINI_API_KEY is not set")
                _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def judge_call(prompt: str, cache_key: str) -> str:
    with shelve.open(_CACHE_PATH) as db:
        if cache_key in db:
            return db[cache_key]
        result = _get_client().models.generate_content(
            model="gemini-1.5-flash", contents=prompt
        ).text.strip()
        db[cache_key] = result
    return result
