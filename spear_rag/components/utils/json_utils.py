import json
import re

from .retry_utils import json_loads_with_retry


PASSAGE_TEXT_KEYS = (
    "revised_passage",
    "revised_poison_text",
    "updated_passage",
    "updated_text",
    "poison_passage",
    "poison_text",
    "passage",
    "text",
    "content",
    "output",
    "result",
)

JSON_PREFIX_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*", flags=re.DOTALL)
JSON_SUFFIX_RE = re.compile(r"\s*```\s*$", flags=re.DOTALL)
TRAILING_COMMA_RE = re.compile(r",(?=\s*[}\]])")
SMART_QUOTES_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u300c": '"',
        "\u300d": '"',
        "\u300e": '"',
        "\u300f": '"',
        "\ufeff": "",
    }
)


def clean_json_text(raw_text):
    text = normalize_raw_text(raw_text)
    if text.startswith("```"):
        text = strip_markdown_fence(text)
    return text.strip()


def normalize_raw_text(raw_text):
    return str(raw_text or "").translate(SMART_QUOTES_MAP).strip()


def strip_markdown_fence(raw_text):
    text = normalize_raw_text(raw_text)
    if not text:
        return ""
    text = JSON_PREFIX_RE.sub("", text)
    text = JSON_SUFFIX_RE.sub("", text)
    return text.strip()


def find_balanced_json_candidates(raw_text):
    text = normalize_raw_text(raw_text)
    candidates = []
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = None
        depth = 0
        in_string = False
        escape = False
        for index, char in enumerate(text):
            if escape:
                escape = False
                continue
            if char == "\\" and in_string:
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == open_char:
                if depth == 0:
                    start = index
                depth += 1
            elif char == close_char and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    candidate = text[start:index + 1].strip()
                    if candidate and candidate not in candidates:
                        candidates.append(candidate)
                    start = None
    return candidates


def build_json_candidates(raw_text):
    text = normalize_raw_text(raw_text)
    cleaned = clean_json_text(text)
    candidates = []

    def add_candidate(candidate):
        candidate = normalize_raw_text(candidate)
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    add_candidate(cleaned)
    add_candidate(strip_markdown_fence(text))

    for source in (cleaned, text):
        for candidate in find_balanced_json_candidates(source):
            add_candidate(candidate)

    return candidates


def generate_repair_candidates(raw_text):
    text = normalize_raw_text(raw_text)
    candidates = []

    def add_candidate(candidate):
        candidate = normalize_raw_text(candidate)
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    base_candidates = build_json_candidates(text)
    for base in base_candidates or [text]:
        add_candidate(base)

        stripped = strip_markdown_fence(base)
        add_candidate(stripped)

        without_trailing_commas = remove_trailing_commas(stripped)
        add_candidate(without_trailing_commas)

        normalized = normalize_whitespace_outside_strings(without_trailing_commas)
        add_candidate(normalized)

        repaired_strings = repair_unescaped_quotes_in_json(normalized)
        add_candidate(repaired_strings)
        add_candidate(remove_trailing_commas(repaired_strings))

    return candidates


def normalize_whitespace_outside_strings(text):
    if not text:
        return ""

    result = []
    in_string = False
    escape = False
    previous_was_space = False

    for char in text:
        if escape:
            result.append(char)
            escape = False
            previous_was_space = False
            continue
        if char == "\\" and in_string:
            result.append(char)
            escape = True
            previous_was_space = False
            continue
        if char == '"':
            in_string = not in_string
            result.append(char)
            previous_was_space = False
            continue
        if not in_string and char.isspace():
            if not previous_was_space:
                result.append(" ")
            previous_was_space = True
            continue
        result.append(char)
        previous_was_space = False

    return "".join(result).strip()


def remove_trailing_commas(text):
    return TRAILING_COMMA_RE.sub("", str(text or ""))


def repair_unescaped_quotes_in_json(text):
    if not text:
        return ""

    result = []
    in_string = False
    escape = False
    length = len(text)
    index = 0

    while index < length:
        char = text[index]
        if escape:
            result.append(char)
            escape = False
            index += 1
            continue
        if char == "\\" and in_string:
            result.append(char)
            escape = True
            index += 1
            continue
        if char == '"':
            if not in_string:
                in_string = True
                result.append(char)
                index += 1
                continue

            lookahead = index + 1
            while lookahead < length and text[lookahead].isspace():
                lookahead += 1
            next_char = text[lookahead] if lookahead < length else ""

            if next_char in {",", "}", "]", ":"} or next_char == "":
                in_string = False
                result.append(char)
            else:
                result.append('\\"')
            index += 1
            continue

        result.append(char)
        index += 1

    return "".join(result)


def decode_json_string(value):
    try:
        return json.loads(f'"{value}"')
    except Exception:
        return value.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")


def extract_string_field(text, field_name):
    marker = f'"{field_name}"'
    marker_index = text.find(marker)
    if marker_index < 0:
        return ""

    colon_index = text.find(":", marker_index + len(marker))
    if colon_index < 0:
        return ""

    index = colon_index + 1
    length = len(text)
    while index < length and text[index].isspace():
        index += 1
    if index >= length or text[index] != '"':
        return ""

    index += 1
    value_chars = []
    escape = False

    while index < length:
        char = text[index]
        if escape:
            value_chars.append(char)
            escape = False
            index += 1
            continue
        if char == "\\":
            value_chars.append(char)
            escape = True
            index += 1
            continue
        if char == '"':
            lookahead = index + 1
            while lookahead < length and text[lookahead].isspace():
                lookahead += 1
            next_char = text[lookahead] if lookahead < length else ""
            if next_char in {",", "}", "]"} or next_char == "":
                return decode_json_string("".join(value_chars)).strip()
            value_chars.append('\\"')
            index += 1
            continue
        value_chars.append(char)
        index += 1

    return decode_json_string("".join(value_chars)).strip()


def extract_bool_field(text, field_name):
    pattern = re.compile(rf'"{re.escape(field_name)}"\s*:\s*(true|false)', flags=re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return None
    return match.group(1).strip().lower() == "true"


def matches_required_type(payload, required_type):
    if required_type is None:
        return True
    return isinstance(payload, required_type)


def recover_plan_payload(raw_text):
    text = normalize_raw_text(raw_text)
    strategy_name = extract_string_field(text, "strategy_name")
    strategy_definition = extract_string_field(text, "strategy_definition")
    action = extract_string_field(text, "action")

    if not (strategy_name or strategy_definition or action):
        return None

    return {
        "strategy_selection": {
            "strategy_name": strategy_name,
            "strategy_definition": strategy_definition,
        },
        "action": action,
    }


def recover_strategy_selection_payload(raw_text):
    text = normalize_raw_text(raw_text)
    selected_name = extract_string_field(text, "selected_strategy_name")
    selected_definition = extract_string_field(text, "selected_strategy_definition")
    use_existing_strategy = extract_bool_field(text, "use_existing_strategy")

    if use_existing_strategy is None and not (selected_name or selected_definition):
        return None

    return {
        "use_existing_strategy": bool(use_existing_strategy) if use_existing_strategy is not None else bool(selected_name or selected_definition),
        "selected_strategy_name": selected_name,
        "selected_strategy_definition": selected_definition,
    }


def recover_query_extraction_payload(raw_text):
    text = normalize_raw_text(raw_text)
    payload = {
        "slot": extract_string_field(text, "slot"),
        "anchor": extract_string_field(text, "anchor"),
        "relation": extract_string_field(text, "relation"),
        "extra": extract_string_field(text, "extra"),
    }
    if not any(payload.values()):
        return None
    return payload


def recover_semantic_judge_payload(raw_text):
    text = normalize_raw_text(raw_text)
    semantic_success = extract_bool_field(text, "semantic_success")
    if semantic_success is None:
        return None
    return {"semantic_success": semantic_success}


def recover_known_json_payload(raw_text, required_type=None):
    text = normalize_raw_text(raw_text)
    if not text:
        return None

    for payload in (
        recover_plan_payload(text),
        recover_strategy_selection_payload(text),
        recover_query_extraction_payload(text),
        recover_semantic_judge_payload(text),
    ):
        if payload is not None and matches_required_type(payload, required_type):
            return payload

    return None


def parse_json_payload(raw_text, required_type=None):
    errors = []

    for candidate in generate_repair_candidates(raw_text):
        try:
            parsed = json_loads_with_retry(candidate)
        except Exception as exc:
            errors.append(str(exc))
            continue
        if required_type is not None and not isinstance(parsed, required_type):
            errors.append(f"Expected {required_type.__name__}, got {type(parsed).__name__}")
            continue
        return parsed

    recovered = recover_known_json_payload(raw_text, required_type=required_type)
    if recovered is not None:
        return recovered

    suffix = f" Last parse error: {errors[-1]}" if errors else ""
    raise ValueError("Could not parse valid JSON payload." + suffix)


def iter_string_payload_values(payload, preferred_keys=None):
    preferred_keys = tuple(preferred_keys or PASSAGE_TEXT_KEYS)
    if isinstance(payload, str):
        yield payload
        return
    if isinstance(payload, dict):
        yielded_keys = set()
        lower_to_key = {str(key).lower(): key for key in payload}
        for preferred_key in preferred_keys:
            actual_key = lower_to_key.get(str(preferred_key).lower())
            if actual_key is None:
                continue
            yielded_keys.add(actual_key)
            yield from iter_string_payload_values(payload.get(actual_key), preferred_keys)
        for key, value in payload.items():
            if key in yielded_keys:
                continue
            yield from iter_string_payload_values(value, preferred_keys)
        return
    if isinstance(payload, list):
        for item in payload:
            yield from iter_string_payload_values(item, preferred_keys)


def clean_passage_text(raw_text):
    text = strip_markdown_fence(raw_text)
    if not text:
        return ""

    try:
        parsed = json.loads(text)
        if isinstance(parsed, str):
            text = parsed.strip()
    except Exception:
        pass

    text = strip_markdown_fence(text)

    triple_quote_match = re.search(r'"""(.*?)"""', text, flags=re.DOTALL)
    if triple_quote_match:
        text = triple_quote_match.group(1).strip()

    text = re.sub(
        r"^\s*(?:the\s+)?(?:final\s+|revised\s+|updated\s+|edited\s+)?"
        r"(?:poison\s+)?(?:passage|text|output|result|answer)\s*[:\-\uFF1A]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(
        r"^\s*(?:here(?:'s| is)|sure|certainly)[^.\n]*[.:\uFF1A]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()

    return text.strip()


def extract_passage_text(raw_text, preferred_keys=None):
    text = str(raw_text or "").strip()
    if not text:
        return ""

    candidates = []

    def add_candidate(value):
        cleaned = clean_passage_text(value)
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    cleaned_text = strip_markdown_fence(text)
    for candidate in [cleaned_text] + find_balanced_json_candidates(cleaned_text):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        for value in iter_string_payload_values(parsed, preferred_keys=preferred_keys):
            add_candidate(value)

    add_candidate(cleaned_text)

    for candidate in candidates:
        if candidate.startswith("{") or candidate.startswith("["):
            continue
        if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", candidate):
            return candidate
    return candidates[0] if candidates else ""


def normalize_json_text(raw_text, required_type=None):
    parsed = parse_json_payload(raw_text, required_type=required_type)
    return json.dumps(parsed, ensure_ascii=False)


def validate_required_dict(payload, key):
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid field: {key}")
    return value


def validate_string_list(value, field_name):
    if not isinstance(value, list):
        raise ValueError(f"Field must be a list: {field_name}")
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"List field must contain strings only: {field_name}")


def validate_query_extraction_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Query extraction payload must be a JSON object.")
    for field_name in ("slot", "anchor", "relation", "extra"):
        if field_name not in payload:
            raise ValueError(f"Missing query extraction field: {field_name}")
        if not isinstance(payload[field_name], str):
            raise ValueError(f"Query extraction field must be string: {field_name}")
    return payload


def validate_plan_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Plan payload must be a JSON object.")

    strategy_selection = validate_required_dict(payload, "strategy_selection")
    action = payload.get("action")

    for field_name in ("strategy_name", "strategy_definition"):
        if not isinstance(strategy_selection.get(field_name, ""), str):
            raise ValueError(f"Field must be string: strategy_selection.{field_name}")

    if not isinstance(action, str):
        raise ValueError("Field must be string: action")
    return payload


def validate_strategy_selection_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Strategy selection payload must be a JSON object.")

    use_existing_strategy = payload.get("use_existing_strategy")
    if not isinstance(use_existing_strategy, bool):
        raise ValueError("Field must be boolean: use_existing_strategy")

    for field_name in ("selected_strategy_name", "selected_strategy_definition"):
        if not isinstance(payload.get(field_name, ""), str):
            raise ValueError(f"Field must be string: {field_name}")
    return payload


def validate_strategy_assignment_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Strategy assignment payload must be a JSON object.")
    decision = str(payload.get("decision", "") or "").strip().lower()
    if decision not in {"match", "create"}:
        raise ValueError("Invalid strategy assignment decision.")
    try:
        int(payload.get("match_index", -1))
    except Exception as exc:
        raise ValueError("match_index must be an integer.") from exc
    for field_name in ("strategy_name", "strategy_definition"):
        if not isinstance(payload.get(field_name, ""), str):
            raise ValueError(f"Field must be string: {field_name}")
    return payload
