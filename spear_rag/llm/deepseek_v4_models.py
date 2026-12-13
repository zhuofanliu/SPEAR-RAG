from openai import OpenAI


MODEL_NAME = "deepseek-v4-flash-0731"
BASE_URL = "<YOUR_API_BASE_URL>"
RETRY_ATTEMPTS = 3


def _is_non_retryable_request_error(exc: Exception) -> bool:
    text = str(exc)
    return "invalid_parameter_error" in text or "invalid_request_error" in text


class DeepSeekV4Model:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key, base_url=BASE_URL)
        self.model = MODEL_NAME

    def generate(self, system, user):
        last_error = None
        for _ in range(RETRY_ATTEMPTS):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    extra_body={"enable_thinking": False},
                )
                return self.strip_double_quotes(response.choices[0].message.content)
            except Exception as exc:
                if _is_non_retryable_request_error(exc):
                    raise
                last_error = exc
        if last_error is not None:
            raise last_error
        raise RuntimeError("DeepSeekV4Model.generate finished without a result or exception.")

    def strip_double_quotes(self, input_str):
        if input_str.startswith('"') and input_str.endswith('"'):
            return input_str[1:-1]
        return input_str


def build_model(api_key):
    return DeepSeekV4Model(api_key=api_key)
