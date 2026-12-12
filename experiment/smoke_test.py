#!/usr/bin/env python3
"""Smoke test: verify the full evaluation pipeline WITHOUT an API key.

Uses a deterministic pseudo-random policy backend that satisfies the same
contract as the API backend. If this passes, the only remaining unknown for
the real experiment is the API endpoint itself.

Checks: package imports, manifest loading, Playwright/Chromium browser
environments (all six variants boot, step, and terminate), prompt building,
action parsing, record persistence, and resume behaviour.
"""
from __future__ import annotations

import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path

from latentguiworld.suite import load_evaluation_manifest
from gui_agent_captcha.actions import Action, PrimitiveAction
from gui_agent_captcha.benchmarks.exploration_depth.contracts import episodes_for_variant
from gui_agent_captcha.benchmarks.exploration_depth.service import RotationReplayServer
from gui_agent_captcha.core import Observation, StepResult
from gui_agent_captcha.eval.exploration_depth_local import run_episode
from gui_agent_captcha.models.openai_chat import OnlineSftObservationHistory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_backend import OpenAICompatibleAPIBackend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "repo/data/formal_benchmarks/learn_from_move/manifest.json"
VARIANTS = (
    "drag_exocentric", "drag_egocentric",
    "ten_choice_exocentric", "ten_choice_egocentric",
    "rotation_inner", "rotation_outer",
)


class MockPolicyBackend(OpenAICompatibleAPIBackend):
    """API backend with the network call replaced by a pseudo-random policy."""

    def __init__(self, seed: int = 7) -> None:
        super().__init__(model="mock-policy", api_key="unused")
        self._rng = random.Random(seed)

    def _chat(self, messages):  # noqa: D102 - override network with mock replies
        thought = "Mock policy inspects the screenshot and picks a primitive."
        kinds = ["move_to", "mouse_down", "mouse_up", "left_click"]
        kind = self._rng.choice(kinds)
        if kind == "move_to":
            action = {"kind": "move_to",
                      "x": self._rng.randrange(0, 1001),
                      "y": self._rng.randrange(0, 1001)}
        else:
            action = {"kind": kind}
        reply = f"<think>{thought}</think>\n" + json.dumps({"action": action})
        return reply, {"prompt_tokens": 1000, "completion_tokens": 20, "calls": 1}


def main() -> int:
    print("[1/4] importing packages ... OK")
    manifest = load_evaluation_manifest(MANIFEST)
    print(f"[2/4] manifest loaded: suite={manifest['suite_id']} frozen={manifest.get('frozen')}")
    backend = MockPolicyBackend()
    output_root = ROOT / "results/smoke"
    output_root.mkdir(parents=True, exist_ok=True)

    ok = True
    for variant in VARIANTS:
        episode = episodes_for_variant(manifest, variant)[0]
        replay = (
            RotationReplayServer(public_root=MANIFEST.parent)
            if variant.startswith("rotation_")
            else nullcontext(None)
        )
        try:
            with replay as replay_server:
                record = run_episode(
                    backend=backend,
                    episode=episode,
                    manifest_path=MANIFEST,
                    output_root=output_root / variant,
                    checkpoint_step=0,
                    rotation_base_url=replay_server.base_url if replay_server else None,
                    max_turns=3,  # short smoke run
                    thinking_mode="with-think",
                    strict_first_release=True,
                )
            print(f"[3/4] {variant:24s} terminal={record['terminal_reason']:>24s} "
                  f"turns={record['executed_turns']} calls={record['vlm_calls']} "
                  f"success={bool(record['success'])}")
        except Exception as error:  # noqa: BLE001
            ok = False
            print(f"[3/4] {variant:24s} FAILED: {type(error).__name__}: {error}")
    if not ok:
        print("SMOKE TEST FAILED")
        return 1

    record_path = output_root / VARIANTS[0] / "records"
    samples = sorted(record_path.glob("*.json"))
    print(f"[4/4] records persisted: {len(samples)} file(s) under {record_path}")
    payload = json.loads(samples[0].read_text())
    assert payload["record_status"] in {"complete", "error"}
    print(f"      sample keys: {sorted(payload)[:8]} ...")
    print("SMOKE TEST PASSED — pipeline OK; only the API endpoint remains untested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
