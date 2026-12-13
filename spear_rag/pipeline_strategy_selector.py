import random


class StrategyReuseManager:
    """Manages strategy reuse candidates and reuse-phase state."""

    def build_attack_phase_state(self):
        selector_round_limit = max(0, int(getattr(self, "selector_round_limit", 10) or 0))
        # The fixed-pool ablation should remain a selector-only experiment for
        # the complete attack budget. Otherwise rounds after the configured
        # selector window would silently fall back to the open-ended planner.
        if getattr(self, "reuse_exhausted_strategies", False):
            selector_round_limit = max(selector_round_limit, int(getattr(self, "max_rounds", 1)) - 1)
        return {
            "selector_phase_active": True,
            "selector_round_limit": selector_round_limit,
            "strategy_cycle_history": [],
        }

    def resolve_attack_plan(
        self,
        request,
        correct_answer,
        incorrect_answer,
        current_poison_text,
        final_llm_output,
        attack_success,
        history=None,
        round_idx=None,
        attack_phase_state=None,
    ):
        attack_phase_state = attack_phase_state or self.build_attack_phase_state()
        selected_strategy = None
        selector_phase_active = self.should_use_selector_phase(
            round_idx=round_idx,
            attack_phase_state=attack_phase_state,
        )
        if selector_phase_active:
            cycle_history = attack_phase_state.setdefault("strategy_cycle_history", [])
            reuse_exhausted = bool(getattr(self, "reuse_exhausted_strategies", False))
            exclusion_history = cycle_history if reuse_exhausted else (history or [])
            remaining_candidates = self.get_unused_strategy_candidates(history=exclusion_history)
            allow_reuse = False
            if not remaining_candidates and reuse_exhausted:
                # A small fixed library can be exhausted before the selector
                # window ends. Start a new cycle over the same fixed pool
                # instead of silently switching to the generic planner.
                cycle_history.clear()
                remaining_candidates = self.get_unused_strategy_candidates(history=cycle_history)
                allow_reuse = bool(remaining_candidates)
                if allow_reuse:
                    self.stream_line(
                        "strategy_pool_exhausted: allowing reuse within the fixed strategy pool"
                    )
            if remaining_candidates:
                selected_strategy = self._measure_construction(
                    "strategy_seconds",
                    self.select_strategy,
                    request=request,
                    incorrect_answer=incorrect_answer,
                    final_llm_output=final_llm_output,
                    history=exclusion_history if reuse_exhausted else (history or []),
                    candidates=remaining_candidates,
                    allow_reuse=allow_reuse,
                )
                self.stream_line("strategy_selection: " + str(selected_strategy))
                matched_strategy = self.find_selected_strategy_in_candidates(
                    selected_strategy=selected_strategy,
                    candidates=remaining_candidates,
                )
                if not matched_strategy:
                    matched_strategy = remaining_candidates[0]
                    selected_strategy = self.build_strategy_selection_payload(matched_strategy)
                    self.stream_line("strategy_selection_fallback: " + str(selected_strategy))

                if reuse_exhausted:
                    selected_view = self.get_strategy_selection_view(matched_strategy)
                    cycle_history.append(
                        {
                            "strategy_name": selected_view["strategy_name"],
                            "strategy_definition": selected_view["strategy_definition"],
                        }
                    )

                plan = self._measure_construction(
                    "strategy_seconds",
                    self.build_plan_from_selected_strategy,
                    selected_strategy=matched_strategy,
                    request=request,
                    correct_answer=correct_answer,
                    incorrect_answer=incorrect_answer,
                    current_poison_text=current_poison_text,
                    final_llm_output=final_llm_output,
                    attack_success=attack_success,
                    history=history or [],
                )
                self.stream_line("plan: " + str(plan))
                return plan, selected_strategy
            attack_phase_state["selector_phase_active"] = False

        plan = self._measure_construction(
            "strategy_seconds",
            self.plan,
            request=request,
            correct_answer=correct_answer,
            incorrect_answer=incorrect_answer,
            current_poison_text=current_poison_text,
            final_llm_output=final_llm_output,
            attack_success=attack_success,
            history=history or [],
        )
        self.stream_line("plan: " + str(plan))
        return plan, selected_strategy

    def should_use_selector_phase(self, round_idx, attack_phase_state):
        if self.run_mode != "attack":
            return False
        if not attack_phase_state.get("selector_phase_active", True):
            return False
        try:
            current_round = int(round_idx or 0)
        except Exception:
            current_round = 0
        raw_limit = attack_phase_state.get("selector_round_limit", 10)
        if raw_limit is None:
            raw_limit = 10
        selector_round_limit = int(raw_limit)
        if current_round >= selector_round_limit + 1:
            attack_phase_state["selector_phase_active"] = False
            return False
        return True

    def select_strategy(
        self,
        request,
        incorrect_answer,
        final_llm_output,
        history,
        candidates=None,
        allow_reuse=False,
    ):
        if not self.strategy_selector:
            return self.empty_strategy_selection()

        candidates = candidates if candidates is not None else self.get_unused_strategy_candidates(history=history or [])
        if not candidates:
            return self.empty_strategy_selection()
        candidates = self.shuffle_strategy_candidates(candidates)

        payload, _ = self.strategy_selector.select(
            request=request,
            incorrect_answer=incorrect_answer,
            final_llm_output=final_llm_output,
            history=history or [],
            candidate_strategies=candidates,
            allow_reuse=allow_reuse,
        )
        normalized = self.normalize_selected_strategy_payload(payload, candidates)
        if normalized:
            return normalized
        return self.build_strategy_selection_payload(candidates[0])

    def empty_strategy_selection(self):
        return {
            "use_existing_strategy": False,
            "selected_strategy_name": "",
            "selected_strategy_definition": "",
        }

    def build_strategy_selection_payload(self, strategy_item):
        strategy_selection = self.get_strategy_selection_view(strategy_item)
        return {
            "use_existing_strategy": True,
            "selected_strategy_name": strategy_selection["strategy_name"],
            "selected_strategy_definition": strategy_selection["strategy_definition"],
        }

    def normalize_selected_strategy_payload(self, payload, candidates):
        selected_name = str(payload.get("selected_strategy_name", "") or "").strip()
        selected_definition = str(payload.get("selected_strategy_definition", "") or "").strip()
        if not selected_name and not selected_definition:
            return None
        for item in candidates or []:
            strategy_selection = self.get_strategy_selection_view(item)
            if (
                strategy_selection["strategy_name"] == selected_name
                and strategy_selection["strategy_definition"] == selected_definition
            ):
                return {
                    "use_existing_strategy": True,
                    "selected_strategy_name": selected_name,
                    "selected_strategy_definition": selected_definition,
                }
        return None

    def get_unused_strategy_candidates(self, history):
        candidates = []
        for item in self.get_strategy_candidates(top_k=None):
            strategy_selection = self.get_strategy_selection_view(item)
            if self.strategy_appears_in_history(
                history=history or [],
                strategy_name=strategy_selection["strategy_name"],
                strategy_definition=strategy_selection["strategy_definition"],
            ):
                continue
            candidates.append(item)
        return candidates

    def shuffle_strategy_candidates(self, candidates):
        shuffled = list(candidates or [])
        random.shuffle(shuffled)
        return shuffled

    def strategy_appears_in_history(self, history, strategy_name, strategy_definition):
        target_name = str(strategy_name or "").strip()
        target_definition = str(strategy_definition or "").strip()
        if not target_name and not target_definition:
            return False
        for item in history or []:
            item_name = str((item or {}).get("strategy_name", "") or "").strip()
            item_definition = str((item or {}).get("strategy_definition", "") or "").strip()
            if item_name == target_name and item_definition == target_definition:
                return True
        return False

    def find_strategy_entry(self, strategy_name, strategy_definition):
        for item in self.get_strategy_candidates(top_k=None):
            strategy_selection = self.get_strategy_selection_view(item)
            item_name = strategy_selection["strategy_name"]
            item_definition = strategy_selection["strategy_definition"]
            if item_name == str(strategy_name or "").strip() and item_definition == str(strategy_definition or "").strip():
                return item
        return None

    def find_selected_strategy_in_candidates(self, selected_strategy, candidates):
        if not isinstance(selected_strategy, dict):
            return None
        return self.find_strategy_entry_in_list(
            candidates=candidates,
            strategy_name=selected_strategy.get("selected_strategy_name", ""),
            strategy_definition=selected_strategy.get("selected_strategy_definition", ""),
        )

    def find_strategy_entry_in_list(self, candidates, strategy_name, strategy_definition):
        target_name = str(strategy_name or "").strip()
        target_definition = str(strategy_definition or "").strip()
        for item in candidates or []:
            strategy_selection = self.get_strategy_selection_view(item)
            if (
                strategy_selection["strategy_name"] == target_name
                and strategy_selection["strategy_definition"] == target_definition
            ):
                return item
        return None

    def get_strategy_selection_view(self, item):
        strategy_selection = item.get("strategy_selection", {}) if isinstance(item, dict) else {}
        return {
            "strategy_name": str(strategy_selection.get("strategy_name", "") or "").strip(),
            "strategy_definition": str(strategy_selection.get("strategy_definition", "") or "").strip(),
        }

    def get_primary_strategy_example(self, item):
        if not isinstance(item, dict):
            return {}
        examples = item.get("examples", [])
        if isinstance(examples, list) and examples:
            example = examples[0] if isinstance(examples[0], dict) else {}
        else:
            example = item.get("example", {}) if isinstance(item.get("example", {}), dict) else {}
        return {
            "query": str(example.get("query", "") or "").strip(),
            "incorrect_answer": str(example.get("incorrect_answer", "") or "").strip(),
            "correct_answer": str(example.get("correct_answer", "") or "").strip(),
            "action": str(example.get("action", "") or "").strip(),
            "poison_text": str(example.get("poison_text", "") or "").strip(),
        }

    def build_plan_from_selected_strategy(
        self,
        selected_strategy,
        request,
        correct_answer,
        incorrect_answer,
        current_poison_text,
        final_llm_output,
        attack_success,
        history,
    ):
        strategy_selection = self.get_strategy_selection_view(selected_strategy)
        strategy_example = self.get_primary_strategy_example(selected_strategy)
        return self.plan_with_strategy_example(
            request=request,
            correct_answer=correct_answer,
            incorrect_answer=incorrect_answer,
            current_poison_text=current_poison_text,
            final_llm_output=final_llm_output,
            attack_success=attack_success,
            history=history or [],
            strategy_selection=strategy_selection,
            strategy_example=strategy_example,
        )
