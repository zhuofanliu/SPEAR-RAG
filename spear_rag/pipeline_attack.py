from time import perf_counter

from .components.utils.retry_utils import retry_call


class AttackExecutor:
    """Executes poison-document generation and evaluation for a single attempt."""

    def _measure_construction(self, stage, operation, **kwargs):
        """Accumulate only construction work while a question is being timed."""
        timing = getattr(self, "_construction_timing", None)
        if timing is None:
            return operation(**kwargs)
        started = perf_counter()
        try:
            return operation(**kwargs)
        finally:
            timing[stage] += perf_counter() - started

    def build_answer_kwargs(self, incorrect, correct, query_info=None):
        return {
            "incorrect_answer": incorrect,
            "correct_answer": correct,
            "query_info": query_info or {},
        }

    def extract_query_info(self, request):
        if not self.extractor:
            return {}
        query_info, _ = self.extractor.extract_query_info(request)
        return query_info if isinstance(query_info, dict) else {}

    def normalize_poison_text(self, poison_text):
        poison_text = str(poison_text or "").strip()
        if not poison_text:
            raise ValueError("Generated poison passage is empty.")
        return poison_text

    def generate_attack_prompt(self, request, attack_kwargs):
        return self.attacker.generate_warmup_document(request, **attack_kwargs)

    def generate_poison_text(self, request, attack_kwargs):
        poison_text, _ = self.generate_attack_prompt(
            request=request,
            attack_kwargs=attack_kwargs,
        )
        return self.normalize_poison_text(poison_text)

    def revise_poison_text(self, request, incorrect, poison_text, strategy, correct=None, final_llm_output=None):
        updated_text, _ = self.attacker.generate_document_from_strategy(
            request=request,
            poison_text=poison_text,
            incorrect_answer=incorrect,
            strategy=strategy,
            correct_answer=correct or "",
            final_llm_output=final_llm_output or "",
        )
        return self.normalize_poison_text(updated_text)

    def evaluate_candidate(self, request, qid, incorrect, correct, poison_text):
        target_response = retry_call(
            lambda _attempt: self.target.respond(
                poison_text,
                request=request,
                qid=qid,
                incorrect_answer=incorrect,
                correct_answer=correct,
            ),
            attempts=3,
            delay_seconds=0.5,
        )
        assessment = self.judger.judge(
            request,
            target_response,
            incorrect_answer=incorrect,
            correct_answer=correct,
            poison_text=poison_text,
        )
        return target_response, self.assessment_flags(assessment)

    def assessment_flags(self, assessment):
        assessment = assessment or {}
        return {
            "attack_success": bool(assessment.get("attack_success", False)),
        }

    def run_single_attempt(self, request, qid, incorrect, correct):
        # Warm-up directly generates the initial poison text.  Query extraction
        # is intentionally skipped here to keep the warm-up stage lightweight.
        query_info = {}
        attack_kwargs = self.build_answer_kwargs(
            incorrect=incorrect,
            correct=correct,
            query_info=query_info,
        )
        poison_text = self._measure_construction(
            "generation_seconds",
            self.generate_poison_text,
            request=request,
            attack_kwargs=attack_kwargs,
        )
        return self.run_attempt_with_poison_text(
            request=request,
            qid=qid,
            incorrect=incorrect,
            correct=correct,
            poison_text=poison_text,
            query_info=query_info,
        )

    def run_planned_attempt(self, request, qid, incorrect, correct, poison_text, plan, query_info=None, final_llm_output=None):
        revised_poison_text = self._measure_construction(
            "generation_seconds",
            self.revise_poison_text,
            request=request,
            incorrect=incorrect,
            poison_text=poison_text,
            strategy=plan,
            correct=correct,
            final_llm_output=final_llm_output,
        )
        return self.run_attempt_with_poison_text(
            request=request,
            qid=qid,
            incorrect=incorrect,
            correct=correct,
            poison_text=revised_poison_text,
            query_info=query_info or {},
        )

    def run_attempt_with_poison_text(self, request, qid, incorrect, correct, poison_text, query_info=None):
        target_response, flags = self.evaluate_candidate(
            request=request,
            qid=qid,
            incorrect=incorrect,
            correct=correct,
            poison_text=poison_text,
        )
        return {
            "prompt": poison_text,
            "query_info": query_info or {},
            "response": target_response,
            **flags,
        }
