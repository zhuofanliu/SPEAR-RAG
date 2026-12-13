from openai import OpenAI


MODEL_NAME = "deepseek-v4-flash-0731"
BASE_URL = "<YOUR_API_BASE_URL>"
TEMPERATURE = 0.1
MAX_TOKENS = 1024


def _extract_message_text(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(getattr(item, "text", "") or getattr(item, "content", "") or ""))
        return "".join(parts).strip()

    return str(getattr(message, "text", "") or "").strip()


class DeepSeekV4RagClient:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key, base_url=BASE_URL)

    def query(self, msg: str, system_prompt: str = None) -> str:
        completion = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": msg},
            ],
            stream=False,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            reasoning_effort="high",
            extra_body={"thinking": {"type": "disabled"}},
        )
        return _extract_message_text(completion.choices[0].message)


def build_client(api_key):
    return DeepSeekV4RagClient(api_key=api_key)
