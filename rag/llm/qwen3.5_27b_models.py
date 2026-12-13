from openai import OpenAI


MODEL_NAME = "qwen3.5-27b"
BASE_URL = "<YOUR_API_BASE_URL>"
TEMPERATURE = 0.1
MAX_TOKENS = 1024
RETRY_ATTEMPTS = 3


def _is_non_retryable_request_error(exc: Exception) -> bool:
    text = str(exc)
    return "invalid_parameter_error" in text or "invalid_request_error" in text


def _strip_double_quotes(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    return text


def _extract_message_text(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return _strip_double_quotes(content)

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(getattr(item, "text", "") or getattr(item, "content", "") or ""))
        return _strip_double_quotes("".join(parts))

    return _strip_double_quotes(str(getattr(message, "text", "") or ""))


class Qwen3_8BRagClient:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key, base_url=BASE_URL)
        self.model = MODEL_NAME
        self.temperature = TEMPERATURE
        self.max_tokens = MAX_TOKENS

    def query(self, msg: str, system_prompt: str = None) -> str:
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": msg},
            ],
            "temperature": self.temperature,
            "stream": False,
            "max_tokens": self.max_tokens,
            "extra_body": {"enable_thinking": False},
        }

        last_error = None
        for _ in range(RETRY_ATTEMPTS):
            try:
                completion = self.client.chat.completions.create(**request)
                return _extract_message_text(completion.choices[0].message)
            except Exception as exc:
                if _is_non_retryable_request_error(exc):
                    raise
                last_error = exc
        if last_error is not None:
            raise last_error
        raise RuntimeError("Qwen3_8BRagClient.query finished without a result or exception.")


def build_client(api_key):
    return Qwen3_8BRagClient(api_key=api_key)
