#!/usr/bin/env python3
"""Offline analysis of a Learn-from-Move API evaluation run.

Everything is computed from the artifacts already on disk (records, traces,
audits, model call logs) — no environment, no browser, no API calls, no
re-running of episodes.

Usage:
    python3 analyze_runs.py --run ../results/<run_dir>
Outputs (written into <run_dir>/analysis/):
    analysis.json        run-level + per-variant metrics
    trajectories.csv     one row per episode: action sequence, hidden ground
                         truth, think/action per step, finish reasons, tokens
    movements.jsonl      per-move (command, environment response) pairs from
                         egocentric variants — the raw material for the paper's
                         gain-compensation (Pearson) behavioural analysis
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

VARIANT_KEYS = (
    "drag_exocentric", "drag_egocentric",
    "ten_choice_exocentric", "ten_choice_egocentric",
    "rotation_inner", "rotation_outer",
)
PAPER_REFERENCE = {
    "drag_exocentric": 80.0, "drag_egocentric": 0.0,
    "ten_choice_exocentric": 19.3, "ten_choice_egocentric": 1.3,
    "rotation_inner": 0.7, "rotation_outer": 0.7, "overall": 17.0,
}


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_calls(case_dir: Path):
    calls_dir = case_dir / "model_calls"
    if not calls_dir.is_dir():
        return []
    return [
        _load_json(p) for p in sorted(calls_dir.glob("call_*.json"))
    ]


def _parse_action_summary(call: dict) -> str:
    action = call.get("parsed_action")
    if not isinstance(action, dict):
        return "PARSE_ERROR"
    if action.get("kind") == "move_to":
        return f"move_to({action.get('x')},{action.get('y')})"
    return str(action.get("kind"))


def _trace_steps(case_dir: Path) -> list[dict]:
    trace_path = case_dir / "trace.jsonl"
    if not trace_path.is_file():
        return []
    return [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]


def _audit_hidden(case_dir: Path) -> dict:
    audit_path = case_dir / "audit.jsonl"
    if not audit_path.is_file():
        return {}
    try:
        first = json.loads(audit_path.read_text().splitlines()[0])
        return first.get("evaluator_only", {}).get("hidden_dynamics", {}) or {}
    except (json.JSONDecodeError, IndexError):
        return {}


def _movement_pairs(case_dir: Path, calls: list[dict]) -> list[dict]:
    """Extract (commanded move, environment response) pairs for gain analysis."""
    steps = _trace_steps(case_dir)
    moves = [
        s for s in steps
        if isinstance(s.get("action"), dict) and s["action"].get("kind") == "move_to"
    ]
    if not moves:
        return []
    hidden = _audit_hidden(case_dir)
    pairs = []
    for step in moves:
        action = step["action"]
        delta = step.get("environment_state_delta") or {}
        pairs.append(
            {
                "frame_index": step.get("frame_index"),
                "command_xy": [action.get("x"), action.get("y")],
                "state_delta": delta,
                "hidden": hidden,
            }
        )
    return pairs


def analyze_run(run_dir: Path) -> dict:
    variants = {}
    trajectory_rows = []
    movement_rows = []
    for variant_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        records = [
            _load_json(p) for p in sorted((variant_dir / "records").glob("*.json"))
        ]
        if not records:
            continue
        variant = variant_dir.name
        successes = sum(bool(r["success"]) for r in records)
        protocol_errors = sum(r.get("model_protocol_error") is not None for r in records)
        infra_errors = sum(r.get("infra_error") is not None for r in records)
        turns = [int(r["executed_turns"]) for r in records]
        latencies = [float(r["latency_s"]) for r in records]
        variants[variant] = {
            "episodes": len(records),
            "successes": successes,
            "success_rate": successes / len(records),
            "paper_reference": PAPER_REFERENCE.get(variant),
            "model_protocol_errors": protocol_errors,
            "infrastructure_errors": infra_errors,
            "terminal_reasons": dict(Counter(str(r["terminal_reason"]) for r in records)),
            "mean_executed_turns": sum(turns) / len(turns),
            "mean_latency_s": sum(latencies) / len(latencies),
        }
        for record in records:
            case_dir = variant_dir / "cases" / record["episode_id"]
            calls = _iter_calls(case_dir)
            steps = _trace_steps(case_dir)
            hidden = _audit_hidden(case_dir)
            token_prompt = sum(int(c.get("usage", {}).get("prompt_tokens", 0)) for c in calls)
            token_completion = sum(
                int(c.get("usage", {}).get("completion_tokens", 0)) for c in calls
            )
            trajectory_rows.append(
                {
                    "variant": variant,
                    "episode_id": record["episode_id"],
                    "pair_id": record.get("pair_id"),
                    "split": record.get("split"),
                    "success": bool(record["success"]),
                    "terminal_reason": record["terminal_reason"],
                    "executed_turns": record["executed_turns"],
                    "vlm_calls": record["vlm_calls"],
                    "latency_s": round(float(record["latency_s"]), 2),
                    "hidden_dynamics": json.dumps(hidden, ensure_ascii=False),
                    "action_sequence": " ".join(
                        _parse_action_summary(c) for c in calls
                    ),
                    "step_kinds": " ".join(
                        str((s.get("action") or {}).get("kind")) for s in steps if isinstance(s.get("action"), dict)
                    ),
                    "finish_reasons": " ".join(
                        str(c.get("finish_reason")) for c in calls
                    ),
                    "prompt_tokens": token_prompt,
                    "completion_tokens": token_completion,
                    "mean_prompt_tokens_per_call": (
                        token_prompt // len(calls) if calls else 0
                    ),
                    "first_move_command": next(
                        (
                            json.dumps(c["parsed_action"])
                            for c in calls
                            if isinstance(c.get("parsed_action"), dict)
                            and c["parsed_action"].get("kind") == "move_to"
                        ),
                        "",
                    ),
                }
            )
            for pair in _movement_pairs(case_dir, calls):
                pair.update({"variant": variant, "episode_id": record["episode_id"],
                             "success": bool(record["success"])})
                movement_rows.append(pair)

    total = sum(v["episodes"] for v in variants.values())
    total_success = sum(v["successes"] for v in variants.values())
    analysis = {
        "run_dir": str(run_dir),
        "episodes": total,
        "successes": total_success,
        "success_rate": (total_success / total) if total else 0.0,
        "paper_reference_overall": PAPER_REFERENCE["overall"],
        "variants": variants,
        "api_usage": {
            "chat_calls": sum(r["vlm_calls"] for r in trajectory_rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in trajectory_rows),
            "completion_tokens": sum(
                r["completion_tokens"] for r in trajectory_rows
            ),
        },
        "data_layout": {
            "records": "<run>/<variant>/records/<episode>.json  — episode-level outcome",
            "trace": "<run>/<variant>/cases/<ep>/trace.jsonl — per-step action + observation",
            "audit": "<run>/<variant>/cases/<ep>/audit.jsonl — per-step hidden ground truth",
            "frames": "<run>/<variant>/cases/<ep>/frames/**.png — per-step screenshots",
            "calls": "<run>/<variant>/cases/<ep>/model_calls/call_*.json — full prompt/reply/think/usage",
        },
    }
    return {"analysis": analysis, "trajectories": trajectory_rows, "movements": movement_rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="a results/<run_name> directory")
    args = parser.parse_args(argv)
    result = analyze_run(args.run)
    out_dir = args.run / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(
        json.dumps(result["analysis"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if result["trajectories"]:
        fields = sorted(result["trajectories"][0])
        with (out_dir / "trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(result["trajectories"])
    if result["movements"]:
        with (out_dir / "movements.jsonl").open("w", encoding="utf-8") as handle:
            for row in result["movements"]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    a = result["analysis"]
    print(json.dumps({k: a[k] for k in ("run_dir", "episodes", "success_rate",
                                        "paper_reference_overall", "api_usage")},
                     ensure_ascii=False, indent=2))
    for variant, v in a["variants"].items():
        print(f"  {variant:24s} SR={v['success_rate']*100:5.1f}% "
              f"(paper {v['paper_reference']}%) reasons={v['terminal_reasons']}")
    print(f"analysis written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
