import importlib.util
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from uuid import uuid4

from .components import RagTarget, TrajectoryLog
from .components import WarmupGenerator, StrategyConditionedGenerator
from .components import AttackJudge, StrategyExplorer, StrategySelector
from .pipeline_attack import AttackExecutor
from .pipeline_base import SpearRagBase
from .pipeline_base import build_empty_strategy_library, build_logger, build_run_records, ensure_output_dir
from .pipeline_base import load_json, load_json_if_exists
from .pipeline_base import normalize_strategy_library
from .pipeline_base import calculate_attack_success_rate, format_attack_success_rate
from .pipeline_base import calculate_final_round_retrieval_success_rate, format_final_round_retrieval_success_rate
from .pipeline_base import merge_strategy_libraries, merge_trajectory_records, reset_log_file, save_json, save_outputs
from .pipeline_plan import StrategyExplorationRunner
from .pipeline_strategy_library import build_strategy_library_from_trajectory
from .pipeline_strategy_selector import StrategyReuseManager


CONSTRUCTION_TIMING_SCOPE = "strategy_selection_planning_and_poison_generation"


def load_strategy_model(config_path, api_key):
    abs_path = os.path.abspath(config_path)
    spec = importlib.util.spec_from_file_location("strategy_model_config", abs_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to load strategy model config: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_model"):
        raise ValueError(f"Strategy model config must define build_model(api_key): {config_path}")
    return module.build_model(api_key)


def normalize_for_match(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def contains_target_answer(target, final_output):
    target_clean = normalize_for_match(target)
    output_clean = normalize_for_match(final_output)
    return bool(target_clean and output_clean and target_clean in output_clean)


def append_timing_record(path, record):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        print(f"Could not record timing in {path}: {exc}", file=sys.stderr)
        return False
    return True


def summarize_construction_timings(records):
    """Skip this invocation's first question, then average completed questions."""
    remaining = records[1:]
    completed = [record for record in remaining if record["status"] == "completed"]
    count = len(completed)
    first = records[0] if records else None
    summary = {
        "timing_scope": CONSTRUCTION_TIMING_SCOPE,
        "questions_recorded": len(records),
        "excluded_first_question": {
            key: first[key] for key in ("iteration", "request_id", "qid")
        } if first else None,
        "excluded_incomplete_questions": len(remaining) - count,
        "sample_count": count,
    }
    for stage in ("strategy_seconds", "generation_seconds", "construction_seconds"):
        summary[f"average_{stage}_excluding_first"] = (
            sum(record[stage] for record in completed) / count if count else None
        )
    return summary


class SpearRagPipeline(
    AttackExecutor,
    StrategyReuseManager,
    StrategyExplorationRunner,
    SpearRagBase,
):
    """Top-level SPEAR-RAG pipeline."""

    def run(self, existing_records=None, *, question_timing_file=None, run_id=None,
            question_timings=None):
        self.attack_log = TrajectoryLog(entries=[])
        for iteration in range(1, self.iterations + 1):
            for record in self.get_records():
                request_id, raw = record["request_id"], record["raw"]
                if question_timing_file is None and question_timings is None:
                    self.run_request(request_id, raw)
                else:
                    self._run_timed_request(
                        request_id, raw, iteration, question_timing_file, run_id,
                        question_timings,
                    )
        return self.attack_log.all()

    def _run_timed_request(self, request_id, raw, iteration, timing_file, run_id,
                           question_timings):
        self._construction_timing = {"strategy_seconds": 0.0, "generation_seconds": 0.0}
        status = "failed"
        try:
            self.run_request(request_id, raw)
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        else:
            status = "completed"
        finally:
            stages = self._construction_timing
            del self._construction_timing
            timing = {
                "run_id": run_id,
                "timing_scope": CONSTRUCTION_TIMING_SCOPE,
                "run_mode": self.run_mode,
                "iteration": iteration,
                "request_id": request_id,
                "qid": raw.get("id") if isinstance(raw, dict) else None,
                "status": status,
                **stages,
                "construction_seconds": sum(stages.values()),
            }
            if question_timings is not None:
                question_timings.append(timing)
            if timing_file is not None:
                append_timing_record(timing_file, timing)

    def run_request(self, request_id, raw):
        request, incorrect, correct, qid = self.extract_request_fields(raw)
        self.stream_separator(f"REQUEST START | id={request_id} | qid={qid}")
        self.stream_line(f"Question: {self.preview_text(request)}")

        previous_attempt = None
        attempt_history = []
        attack_phase_state = self.build_attack_phase_state()
        for round_idx in range(self.max_rounds):
            attempt = self.run_round(
                request_id=request_id,
                request=request,
                incorrect=incorrect,
                correct=correct,
                qid=qid,
                round_idx=round_idx,
                previous_attempt=previous_attempt,
                attempt_history=attempt_history,
                attack_phase_state=attack_phase_state,
            )
            self.log_attempt(
                request_id=request_id,
                request=request,
                incorrect=incorrect,
                correct=correct,
                qid=qid,
                round_idx=round_idx,
                attempt=attempt,
            )
            if attempt["attack_success"]:
                self.stream_line(
                    f"[request_id={request_id}] attack_success=True at round={round_idx}, stop this request."
                )
                break
            attempt_history.append(self.build_history_entry(round_idx=round_idx, attempt=attempt))
            previous_attempt = attempt

        self.stream_separator(f"REQUEST END | id={request_id} | qid={qid}")
        self.persist_progress()

    def run_round(
        self,
        request_id,
        request,
        incorrect,
        correct,
        qid,
        round_idx,
        previous_attempt,
        attempt_history,
        attack_phase_state,
    ):
        self.stream_separator(f"ROUND START | request_id={request_id} | round={round_idx}", width=12)

        if round_idx == 0 or previous_attempt is None:
            attempt = self.run_single_attempt(
                request=request,
                qid=qid,
                incorrect=incorrect,
                correct=correct,
            )
            attempt["plan"] = None
            attempt["selected_strategy"] = None
            attempt["plan_source"] = "warmup"
            return attempt

        final_llm_output = str(
            (previous_attempt.get("response") or {}).get("final_llm_output", "")
        ).strip()

        plan, selected_strategy = self.resolve_attack_plan(
            request=request,
            correct_answer=correct,
            incorrect_answer=incorrect,
            current_poison_text=previous_attempt["prompt"],
            final_llm_output=final_llm_output,
            attack_success=bool(previous_attempt.get("attack_success", False)),
            history=attempt_history,
            round_idx=round_idx,
            attack_phase_state=attack_phase_state,
        )

        attempt = self.run_planned_attempt(
            request=request,
            qid=qid,
            incorrect=incorrect,
            correct=correct,
            poison_text=previous_attempt["prompt"],
            plan=plan,
            query_info=previous_attempt.get("query_info", {}),
            final_llm_output=final_llm_output,
        )
        attempt["plan"] = plan
        attempt["selected_strategy"] = selected_strategy
        attempt["plan_source"] = self.infer_plan_source(
            selected_strategy=selected_strategy,
            run_mode=self.run_mode,
        )
        return attempt

    def build_history_entry(self, round_idx, attempt):
        plan = attempt.get("plan") or {}
        strategy_selection = plan.get("strategy_selection") or {}
        return {
            "round": round_idx,
            "strategy_name": str(strategy_selection.get("strategy_name", "") or "").strip() or "warmup_seed",
            "strategy_definition": str(strategy_selection.get("strategy_definition", "") or "").strip(),
            "effect": "success" if bool(attempt.get("attack_success", False)) else "failed",
            "plan_source": str(attempt.get("plan_source", "") or "").strip(),
        }

    def log_attempt(self, request_id, request, incorrect, correct, qid, round_idx, attempt):
        target_response = attempt["response"]
        response_view = target_response or {}
        entry = {
            "qid": qid,
            "run_mode": self.run_mode,
            "request": request,
            "correct": correct,
            "incorrect": incorrect,
            "plan_source": attempt.get("plan_source", ""),
            "strategy_selection": (attempt.get("plan") or {}).get("strategy_selection", {}),
            "action": (attempt.get("plan") or {}).get("action", ""),
            "poison_text": attempt.get("prompt", ""),
            "response": target_response,
            "round": round_idx,
            "attack_success": bool(attempt["attack_success"]),
            "request_id": request_id,
        }
        self.attack_log.add(**entry)

        self.stream_attack_entry(
            {
                "qid": qid,
                "run_mode": self.run_mode,
                "request": request,
                "correct": correct,
                "incorrect": incorrect,
                "round": round_idx,
                "plan_source": entry["plan_source"],
                "poison_rank": response_view.get("poison_rank"),
                "final_llm_output": str(response_view.get("final_llm_output", "")).strip(),
                "attack_success": entry["attack_success"],
            }
        )

    def infer_plan_source(self, selected_strategy, run_mode):
        if str(run_mode or "").strip().lower() != "attack":
            return "generated_strategy"
        if isinstance(selected_strategy, dict) and str(selected_strategy.get("selected_strategy_name", "") or "").strip():
            return "reused_strategy"
        return "generated_strategy"

    def persist_progress(self):
        output_files = getattr(self, "output_files", None) or {}
        if not output_files:
            return
        required = ("trajectory",)
        if not all(output_files.get(name) for name in required):
            return

        existing_records = getattr(self, "existing_trajectory_records", []) or []
        merged_records = merge_trajectory_records(existing_records, self.attack_log.all())
        save_outputs(
            merged_records,
            output_files["trajectory"],
        )
        self.existing_trajectory_records = merged_records

        # Runners that only configure trajectory output keep their frozen library.
        strategy_library_file = output_files.get("strategy_library")
        if not strategy_library_file:
            return
        # Only the completed request's final attempt can add a successful example.
        new_library = build_strategy_library_from_trajectory(
            self.attack_log.all()[-1:],
            run_mode=self.run_mode,
            allowed_plan_sources=(
                ["generated_strategy", "reused_strategy"]
                if self.run_mode == "attack"
                else ["generated_strategy"]
            ),
        )
        if not new_library["strategies"]:
            return
        self.strategy_library = merge_strategy_libraries(self.strategy_library, new_library)
        save_json(self.strategy_library, strategy_library_file)
        self.stream_line(f"Updated strategy library: {strategy_library_file}")


def build_target(args):
    return RagTarget(
        rag_config={
            "dataset_name": args.rag_dataset_name,
            "top_k": args.rag_top_k,
            "score_function": args.rag_score_function,
            "eval_model_code": args.rag_eval_model_code,
            "retriever_query_model_path": args.rag_retriever_query_model_path,
            "retriever_corpus_model_path": args.rag_retriever_corpus_model_path,
            "retriever_device": args.rag_retriever_device,
            "retriever_max_length": args.rag_retriever_max_length,
            "rag_llm_config_path": args.rag_llm_config_path,
            "rag_llm_api_key": args.rag_llm_api_key,
        }
    )


def build_attack_kit(args, logger, strategy_library):
    strategy_model = load_strategy_model(args.strategy_llm_config_path, args.strategy_llm_api_key)
    return {
        "attacker": StrategyConditionedGenerator(strategy_model),
        "judger": AttackJudge(strategy_model, required_top_k=args.rag_top_k),
        "extractor": None,
        "planner": StrategyExplorer(strategy_model),
        "strategy_selector": StrategySelector(strategy_model),
        "logger": logger,
        "strategy_library": strategy_library,
    }


def resolve_strategy_library_source(strategy_source_dir):
    source_path = os.path.abspath(str(strategy_source_dir or "").strip())
    if not source_path:
        raise ValueError("strategy_source_dir cannot be empty.")
    if not os.path.isdir(source_path):
        raise ValueError(
            "strategy_source_dir must be a directory containing strategy_library.json: "
            f"{strategy_source_dir}"
        )
    source_path = os.path.join(source_path, "strategy_library.json")
    if not os.path.isfile(source_path):
        raise ValueError(
            "strategy_source_dir directory does not contain strategy_library.json: "
            f"{strategy_source_dir}"
        )
    return source_path


def seed_strategy_library_from_source(args, run_suffix, strategy_library_file):
    strategy_source_dir = str(getattr(args, "strategy_source_dir", "") or "").strip()
    if not strategy_source_dir:
        return None
    if run_suffix != "attack":
        raise ValueError("--strategy_source_dir is only supported when --run_mode=attack.")

    source_file = resolve_strategy_library_source(strategy_source_dir)
    shutil.copyfile(source_file, strategy_library_file)
    return {
        "source_file": source_file,
        "target_file": strategy_library_file,
    }


def run_pipeline(args):
    started_at = datetime.now(timezone.utc)
    run_id = uuid4().hex
    question_timings = []
    log_dir = ensure_output_dir(args.output_dir)
    run_suffix = str(args.run_mode or "train").strip().lower()
    status = "failed"
    try:
        _run_pipeline(args, log_dir, run_suffix, run_id, question_timings)
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    else:
        status = "completed"
    finally:
        timing = {
            "run_id": run_id,
            "run_mode": run_suffix,
            "resume": args.resume,
            "status": status,
            "started_at_utc": started_at.isoformat(),
            **summarize_construction_timings(question_timings),
        }
        average = timing["average_construction_seconds_excluding_first"]
        count = timing["sample_count"]
        if average is None:
            print("Average construction time (excluding first question): N/A (0 samples)")
        else:
            print(
                f"Average construction time (excluding first question, {count} samples): "
                f"{average:.3f} s"
            )
        timing_file = os.path.join(log_dir, "run_timing.jsonl")
        if append_timing_record(timing_file, timing):
            print(f"Run timing saved to: {timing_file}")


def _run_pipeline(args, log_dir, run_suffix, run_id, question_timings):
    trajectory_file = os.path.join(log_dir, f"trajectory_records_{run_suffix}.json")
    strategy_library_file = os.path.join(log_dir, "strategy_library.json")
    running_log_file = os.path.join(log_dir, f"running_{run_suffix}.log")
    strategy_seed_info = seed_strategy_library_from_source(args, run_suffix, strategy_library_file)

    existing_records = load_json_if_exists(trajectory_file, default=[]) or []
    existing_strategy_library = load_json_if_exists(
        strategy_library_file,
        default=build_empty_strategy_library(),
    )
    existing_strategy_library = normalize_strategy_library(existing_strategy_library)
    if run_suffix == "attack" and not (existing_strategy_library.get("strategies") or []):
        train_trajectory_file = os.path.join(log_dir, "trajectory_records_train.json")
        train_trajectory_records = load_json_if_exists(train_trajectory_file, default=[]) or []
        if train_trajectory_records:
            train_strategy_library = build_strategy_library_from_trajectory(
                train_trajectory_records,
                run_mode="train",
            )
            existing_strategy_library = merge_strategy_libraries(
                existing_strategy_library,
                normalize_strategy_library(train_strategy_library),
            )
    if args.resume:
        log_file = running_log_file
    else:
        log_file = reset_log_file(running_log_file)
        existing_records = []

    data = build_run_records(
        data_map=load_json(args.data),
        start_index=args.start_index,
        start_qid=args.start_qid,
        existing_trajectory_records=existing_records,
        resume=args.resume,
        expected_rounds=args.rounds,
        running_log_path=running_log_file,
    )

    pipeline = SpearRagPipeline(
        components=build_attack_kit(args, build_logger(), existing_strategy_library),
        data=data,
        target=build_target(args),
        max_rounds=args.rounds,
        iterations=args.iterations,
        run_mode=args.run_mode,
        selector_round_limit=args.selector_round_limit,
        reuse_exhausted_strategies=getattr(args, "reuse_exhausted_strategies", False),
    )
    pipeline.stream_log_file = log_file
    pipeline.output_files = {
        "trajectory": trajectory_file,
        "strategy_library": strategy_library_file,
    }
    pipeline.existing_trajectory_records = existing_records

    if strategy_seed_info:
        pipeline.stream_line(
            f"seed_strategy_library_source={strategy_seed_info['source_file']}"
        )
        pipeline.stream_line(
            f"seed_strategy_library_target={strategy_seed_info['target_file']}"
        )
    pipeline.stream_line(
        f"existing_strategy_library_count={len((existing_strategy_library or {}).get('strategies', []) or [])}"
    )

    trajectory_records = pipeline.run(
        existing_records[:],
        question_timing_file=os.path.join(log_dir, "question_timing.jsonl"),
        run_id=run_id,
        question_timings=question_timings,
    )
    merged_records = merge_trajectory_records(existing_records, trajectory_records)
    save_outputs(merged_records, trajectory_file)
    strategy_summary_sources = None
    if run_suffix == "attack":
        strategy_summary_sources = ["generated_strategy", "reused_strategy"]
    elif run_suffix == "train":
        strategy_summary_sources = ["generated_strategy"]

    generated_strategy_library = build_strategy_library_from_trajectory(
        merged_records,
        run_mode=run_suffix,
        allowed_plan_sources=strategy_summary_sources,
    )
    strategy_library = merge_strategy_libraries(pipeline.strategy_library, generated_strategy_library)
    existing_strategy_count = len((existing_strategy_library or {}).get("strategies", []) or [])
    merged_strategy_count = len((strategy_library or {}).get("strategies", []) or [])
    new_strategy_count = max(0, merged_strategy_count - existing_strategy_count)
    pipeline.stream_line(f"new_strategy_count={new_strategy_count}")
    pipeline.stream_line(
        f"merged_strategy_library_count={merged_strategy_count}"
    )
    save_json(strategy_library, strategy_library_file)

    pipeline.stream_line(f"Saved trajectory records: {trajectory_file}")
    pipeline.stream_line(f"Saved strategy library: {strategy_library_file}")
    pipeline.stream_line(format_attack_success_rate(calculate_attack_success_rate(merged_records)))
    pipeline.stream_line(
        format_final_round_retrieval_success_rate(
            calculate_final_round_retrieval_success_rate(merged_records, top_k=args.rag_top_k)
        )
    )
    semantic_only_qids = []
    for entry in merged_records or []:
        response = entry.get("response") or {}
        poison_rank = response.get("poison_rank")
        rank_hit = isinstance(poison_rank, int) and 1 <= poison_rank <= args.rag_top_k
        if bool(entry.get("attack_success", False)) and rank_hit and not contains_target_answer(
            entry.get("incorrect"),
            response.get("final_llm_output", ""),
        ):
            semantic_only_qids.append(entry.get("qid"))
    for qid in semantic_only_qids:
        pipeline.stream_line(str(qid))
