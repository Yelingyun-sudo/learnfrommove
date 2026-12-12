#!/usr/bin/env python3
"""Evaluate a commercial API model (OpenAI-compatible endpoint) on Learn from Move.

Runs the paper's own evaluation loop (``run_episode``: 12 turns, three
screenshots, Think/action contract, strict first-release scoring) with an
API backend instead of a local LatentLearner checkpoint — mirroring how the
paper itself evaluated DeepSeek-V4.1-Flash (six-action JSON schema, zero
training).

Progress is streamed to the console AND to ``progress.log``; every episode is
persisted as JSON (resume-safe); a ``summary.json`` is written at the end.

Example:
    OPENAI_API_KEY=sk-... python3 run_experiment.py \
        --base-url https://api.openai-proxy.org/v1 \
        --model deepseek-v4.1-flash \
        --limit-per-variant 10 --profile baseline
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from latentguiworld.suite import load_evaluation_manifest
from gui_agent_captcha.benchmarks.exploration_depth.contracts import episodes_for_variant
from gui_agent_captcha.benchmarks.exploration_depth.service import RotationReplayServer
from gui_agent_captcha.eval.exploration_depth_local import run_episode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_backend import EXPLORE_PROMPT_SUFFIX, OpenAICompatibleAPIBackend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "repo/data/formal_benchmarks/learn_from_move/manifest.json"
PAPER_VARIANTS = (
    "drag_exocentric",
    "drag_egocentric",
    "ten_choice_exocentric",
    "ten_choice_egocentric",
    "rotation_inner",
    "rotation_outer",
)
PAPER_REFERENCE = {  # Paper Table 2, DeepSeek-V4.1-Flash row (%)
    "drag_exocentric": 80.0,
    "drag_egocentric": 0.0,
    "ten_choice_exocentric": 19.3,
    "ten_choice_egocentric": 1.3,
    "rotation_inner": 0.7,
    "rotation_outer": 0.7,
    "overall": 17.0,
}


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from experiment/.env (not tracked by git)."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _build_logger(log_dir: Path) -> logging.Logger:
    logger = logging.getLogger("lfm_experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(log_dir / "progress.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default=os.environ.get("LFM_BASE_URL",
                        "https://api.openai-proxy.org/v1"))
    parser.add_argument("--model", default=os.environ.get("LFM_MODEL",
                        "deepseek-v4.1-flash"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""),
                        help="defaults to $OPENAI_API_KEY")
    parser.add_argument("--profile", choices=("baseline", "explore"), default="baseline",
                        help="baseline = paper's task prompt; explore adds the Table-3 "
                             "exploration+egocentric suffix (paper only tested this on GPT-6)")
    parser.add_argument("--variants", nargs="+", default=list(PAPER_VARIANTS),
                        choices=PAPER_VARIANTS)
    parser.add_argument("--limit-per-variant", type=int, default=10,
                        help="episodes per environment (paper: 150; Table 3 ablation: 50)")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="generation cap per API call")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image-max-pixels", type=int, default=921600)
    args = parser.parse_args(argv)

    run_name = f"{args.profile}_{args.model}_{datetime.now():%Y%m%d_%H%M%S}"
    output_root = args.output_root / run_name
    output_root.mkdir(parents=True, exist_ok=True)
    logger = _build_logger(output_root)
    logger.info("=" * 78)
    logger.info("Learn from Move · API-model evaluation")
    logger.info("model=%s base_url=%s profile=%s", args.model, args.base_url, args.profile)
    logger.info("variants=%s limit/variant=%d max_turns=%d",
                ",".join(v.split("_")[0] for v in args.variants),
                args.limit_per_variant, args.max_turns)
    logger.info("output=%s", output_root)
    logger.info("=" * 78)
    if not args.api_key or args.api_key == "skxxxxxxx":
        logger.info("[WARN] API key missing/placeholder — set OPENAI_API_KEY first!")

    manifest = load_evaluation_manifest(args.manifest)
    backend = OpenAICompatibleAPIBackend(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        image_max_pixels=args.image_max_pixels,
        instruction_suffix=EXPLORE_PROMPT_SUFFIX if args.profile == "explore" else "",
    )

    all_records: list[dict] = []
    variant_summaries: dict[str, dict] = {}
    started = time.monotonic()
    total_planned = len(args.variants) * args.limit_per_variant

    for variant in args.variants:
        episodes = episodes_for_variant(manifest, variant)[: args.limit_per_variant]
        logger.info("")
        logger.info(">>> variant %s — %d episodes (paper ref: %.1f%%)",
                    variant, len(episodes), PAPER_REFERENCE[variant])
        replay = (
            RotationReplayServer(public_root=args.manifest.parent)
            if variant.startswith("rotation_")
            else nullcontext(None)
        )
        records: list[dict] = []
        with replay as replay_server:
            rotation_base_url = replay_server.base_url if replay_server else None
            for index, episode in enumerate(episodes, start=1):
                episode_id = str(episode["episode_id"])
                episode_started = time.monotonic()
                record = run_episode(
                    backend=backend,
                    episode=episode,
                    manifest_path=args.manifest,
                    output_root=output_root / variant,
                    checkpoint_step=0,
                    rotation_base_url=rotation_base_url,
                    max_turns=args.max_turns,
                    thinking_mode="with-think",
                    strict_first_release=True,
                )
                records.append(record)
                all_records.append(record)
                done_global = len(all_records)
                success_rate = sum(bool(r["success"]) for r in records) / len(records)
                logger.info(
                    "[%d/%d|%d/%d] %-22s ep=%-14s ok=%-5s terminal=%-22s "
                    "turns=%-2d calls=%-2d %5.1fs | SR so far %.0f%% (%d/%d)",
                    index, len(episodes), done_global, total_planned,
                    variant, episode_id, bool(record["success"]),
                    record["terminal_reason"], record["executed_turns"],
                    record["vlm_calls"], record["latency_s"],
                    success_rate * 100,
                    sum(bool(r["success"]) for r in records), len(records),
                )

        success_count = sum(bool(r["success"]) for r in records)
        infra_errors = sum(r.get("infra_error") is not None for r in records)
        protocol_errors = sum(r.get("model_protocol_error") is not None for r in records)
        variant_summaries[variant] = {
            "episodes": len(records),
            "successes": success_count,
            "success_rate": success_count / len(records),
            "paper_reference_success_rate": PAPER_REFERENCE[variant] / 100.0,
            "infrastructure_errors": infra_errors,
            "model_protocol_errors": protocol_errors,
            "terminal_reasons": dict(Counter(str(r["terminal_reason"]) for r in records)),
            "mean_executed_turns": sum(int(r["executed_turns"]) for r in records) / len(records),
            "mean_latency_s": sum(float(r["latency_s"]) for r in records) / len(records),
        }
        logger.info("    variant summary: SR=%.1f%% (paper: %.1f%%) reasons=%s",
                    variant_summaries[variant]["success_rate"] * 100,
                    PAPER_REFERENCE[variant],
                    variant_summaries[variant]["terminal_reasons"])
        _write_json(output_root / f"{variant}.json", variant_summaries[variant])

    total = sum(s["episodes"] for s in variant_summaries.values())
    total_success = sum(s["successes"] for s in variant_summaries.values())
    elapsed = time.monotonic() - started
    usage = backend.usage_total
    summary = {
        "run_name": run_name,
        "model": args.model,
        "base_url": args.base_url,
        "profile": args.profile,
        "manifest": str(args.manifest),
        "protocol": {
            "max_turns": args.max_turns,
            "max_tokens_per_call": args.max_tokens,
            "thinking_mode": "with-think",
            "strict_first_release": True,
            "image_history": 3,
            "scoring": "episode success; rotation strict first-release",
        },
        "variants": variant_summaries,
        "episodes": total,
        "successes": total_success,
        "success_rate": total_success / total if total else 0.0,
        "paper_reference_overall": PAPER_REFERENCE["overall"] / 100.0,
        "api_usage": {
            "chat_calls": usage.get("calls", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        },
        "wall_time_s": elapsed,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(output_root / "summary.json", summary)

    logger.info("")
    logger.info("=" * 78)
    logger.info("FINAL — %d episodes, overall SR %.1f%% (paper ref %.1f%%)",
                total, summary["success_rate"] * 100, PAPER_REFERENCE["overall"])
    for variant, s in variant_summaries.items():
        logger.info("  %-24s %5.1f%%  (paper %5.1f%%)  %s",
                    variant, s["success_rate"] * 100,
                    PAPER_REFERENCE[variant], s["terminal_reasons"])
    logger.info("  API usage: %s calls, %s prompt tok, %s completion tok",
                usage.get("calls", 0), usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0))
    logger.info("  wall time: %.1f min | summary: %s", elapsed / 60.0,
                output_root / "summary.json")
    logger.info("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
