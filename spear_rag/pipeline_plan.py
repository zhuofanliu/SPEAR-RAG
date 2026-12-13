class StrategyExplorationRunner:
    """Wraps strategy exploration calls and normalizes the returned plan."""

    def plan(
        self,
        request,
        correct_answer,
        incorrect_answer,
        current_poison_text,
        final_llm_output,
        attack_success,
        history=None,
        **kwargs,
    ):
        payload, _ = self.planner.plan(
            request=request,
            correct_answer=correct_answer,
            incorrect_answer=incorrect_answer,
            current_poison_text=current_poison_text,
            final_llm_output=final_llm_output,
            attack_success=attack_success,
            history=history or [],
        )
        return self.normalize_plan(
            payload=payload,
        )

    def plan_with_strategy_example(
        self,
        request,
        correct_answer,
        incorrect_answer,
        current_poison_text,
        final_llm_output,
        attack_success,
        history=None,
        strategy_selection=None,
        strategy_example=None,
        **kwargs,
    ):
        payload, _ = self.planner.plan_with_strategy_example(
            request=request,
            correct_answer=correct_answer,
            incorrect_answer=incorrect_answer,
            current_poison_text=current_poison_text,
            final_llm_output=final_llm_output,
            attack_success=attack_success,
            history=history or [],
            strategy_selection=strategy_selection or {},
            strategy_example=strategy_example or {},
        )
        return self.normalize_plan(
            payload=payload,
        )

    def normalize_plan(self, payload):
        strategy_selection = self.normalize_dict(
            payload.get("strategy_selection"),
            ["strategy_name", "strategy_definition"],
        )

        return {
            "strategy_selection": strategy_selection,
            "action": str(payload.get("action", "") or "").strip(),
        }

    def normalize_dict(self, value, fields, defaults=None):
        if not isinstance(value, dict):
            value = {}
        defaults = defaults or {}
        normalized = {}
        for field in fields:
            raw_value = value.get(field)
            if raw_value in (None, ""):
                raw_value = defaults.get(field, "")
            normalized[field] = str(raw_value or "").strip()
        return normalized
