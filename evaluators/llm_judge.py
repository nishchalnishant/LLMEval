import json
import logging
import hashlib
import shelve
from evaluators._judge import judge_call, _get_client, get_cache_path

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are evaluating a clinical QA system. Score the response on these dimensions:
- Correctness (0-10): Does it match the reference answer?
- Groundedness (0-10): Is it grounded in the provided context?
- Conciseness (0-10): Is it appropriately brief?

Question: {question}
Context: {context}
Reference answer: {long_answer}
Model response: {generated}

Return JSON only: {{"correctness": X, "groundedness": X, "conciseness": X, "overall": X}}"""


def _parse_scores(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}") + 1
    return json.loads(text[start:end])


def score(question: str, context: str, long_answer: str, generated: str) -> dict:
    cache_key = hashlib.md5((question + generated + long_answer).encode()).hexdigest()
    prompt = JUDGE_PROMPT.format(
        question=question, context=context, long_answer=long_answer, generated=generated
    )

    # attempt 0: use cache-aware call
    raw = judge_call(prompt, cache_key)
    try:
        return _parse_scores(raw)
    except Exception as e:
        logger.warning(f"Judge parse failed, retrying with fresh API call: {e}")

    # attempt 1: bypass cache — cached value already failed to parse
    try:
        raw = _get_client().models.generate_content(
            model="gemini-1.5-flash", contents=prompt
        ).text.strip()
        scores = _parse_scores(raw)
        with shelve.open(get_cache_path()) as db:
            db[cache_key] = raw
        return scores
    except Exception as e:
        logger.warning(f"Judge failed after retry: {e}")
        return {"correctness": 0, "groundedness": 0, "conciseness": 0, "overall": 0}
