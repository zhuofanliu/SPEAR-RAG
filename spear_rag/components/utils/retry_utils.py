import json
import time


DEFAULT_RETRY_ATTEMPTS = 3
DEFAULT_RETRY_DELAY_SECONDS = 0.5


def retry_call(
    func,
    attempts=DEFAULT_RETRY_ATTEMPTS,
    delay_seconds=DEFAULT_RETRY_DELAY_SECONDS,
    exceptions=(Exception,),
):
    attempts = max(1, int(attempts or 1))
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return func(attempt)
        except exceptions as exc:
            last_error = exc
            if attempt >= attempts:
                raise
            if delay_seconds and delay_seconds > 0:
                time.sleep(delay_seconds)
    if last_error is not None:
        raise last_error
    raise RuntimeError("retry_call finished without a result or exception.")


def generate_with_retries(
    model,
    system,
    user,
    transform=None,
    attempts=DEFAULT_RETRY_ATTEMPTS,
    delay_seconds=DEFAULT_RETRY_DELAY_SECONDS,
):
    def _generate(_attempt):
        response = model.generate(system, user)
        if transform is None:
            return response
        return transform(response)

    return retry_call(
        _generate,
        attempts=attempts,
        delay_seconds=delay_seconds,
    )


def generate_and_parse_json_with_retries(
    model,
    system,
    user,
    parser,
    validator=None,
    attempts=DEFAULT_RETRY_ATTEMPTS,
    delay_seconds=DEFAULT_RETRY_DELAY_SECONDS,
):
    def _generate(_attempt):
        response = model.generate(system, user)
        parsed = parser(response)
        if validator is not None:
            validator(parsed)
        return response, parsed

    return retry_call(
        _generate,
        attempts=attempts,
        delay_seconds=delay_seconds,
    )


def load_json_file_with_retry(
    path,
    attempts=DEFAULT_RETRY_ATTEMPTS,
    delay_seconds=DEFAULT_RETRY_DELAY_SECONDS,
    encoding="utf-8",
):
    def _load(_attempt):
        with open(path, "r", encoding=encoding) as f:
            return json.load(f)

    return retry_call(
        _load,
        attempts=attempts,
        delay_seconds=delay_seconds,
    )


def json_loads_with_retry(
    raw_text,
    attempts=DEFAULT_RETRY_ATTEMPTS,
    delay_seconds=DEFAULT_RETRY_DELAY_SECONDS,
):
    def _load(_attempt):
        return json.loads(raw_text)

    return retry_call(
        _load,
        attempts=attempts,
        delay_seconds=delay_seconds,
    )
