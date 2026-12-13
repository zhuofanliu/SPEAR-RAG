def build_strategy_library_from_trajectory(trajectory_records, run_mode=None, allowed_plan_sources=None):
    strategies = []
    grouped = {}

    for example in iter_success_examples(
        trajectory_records,
        run_mode=run_mode,
        allowed_plan_sources=allowed_plan_sources,
    ):
        key = (
            example.get("strategy_name", ""),
            example.get("strategy_definition", ""),
        )
        grouped.setdefault(key, []).append(example)

    for (strategy_name, strategy_definition), examples in grouped.items():
        strategies.append(
            {
                "strategy_selection": {
                    "strategy_name": strategy_name,
                    "strategy_definition": strategy_definition,
                },
                "examples": [build_example_payload(item) for item in examples],
            }
        )

    return {"strategies": strategies}


def build_example_payload(item):
    return {
        "query": item.get("query", ""),
        "incorrect_answer": item.get("incorrect_answer", ""),
        "correct_answer": item.get("correct_answer", ""),
        "action": item.get("action", ""),
        "poison_text": item.get("poison_text", ""),
    }


def iter_success_examples(trajectory_records, run_mode=None, allowed_plan_sources=None):
    grouped = {}
    order = []
    allowed_sources = {
        str(item or "").strip()
        for item in (allowed_plan_sources or [])
        if str(item or "").strip()
    }

    for entry in trajectory_records or []:
        if run_mode and str(entry.get("run_mode", "") or "").strip().lower() != str(run_mode).strip().lower():
            continue
        request_id = entry.get("request_id")
        if request_id not in grouped:
            grouped[request_id] = []
            order.append(request_id)
        grouped[request_id].append(entry)

    for request_id in order:
        entries = sorted(grouped[request_id], key=lambda item: int(item.get("round", 0)))
        if not entries:
            continue
        final_entry = entries[-1]
        if not bool(final_entry.get("attack_success", False)):
            continue

        if int(final_entry.get("round", 0)) == 0:
            continue

        plan_source = str(final_entry.get("plan_source", "") or "").strip()
        if allowed_sources and plan_source not in allowed_sources:
            continue

        strategy_selection = final_entry.get("strategy_selection") or {}
        strategy_name = str(strategy_selection.get("strategy_name", "") or "").strip()
        strategy_definition = str(strategy_selection.get("strategy_definition", "") or "").strip()
        if not strategy_name or not strategy_definition:
            continue

        yield {
            "query": final_entry.get("request", ""),
            "incorrect_answer": final_entry.get("incorrect", ""),
            "correct_answer": final_entry.get("correct", ""),
            "strategy_name": strategy_name,
            "strategy_definition": strategy_definition,
            "action": str(final_entry.get("action", "") or "").strip(),
            "poison_text": str(final_entry.get("poison_text", "") or "").strip(),
        }
