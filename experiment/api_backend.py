"""OpenAI-compatible API backend for the Learn from Move benchmark.

Implements the same duck-typed backend contract consumed by
``gui_agent_captcha.eval.exploration_depth_local.run_episode``:

- ``predict_action(obs, history, *, allowed_kinds, budget, condition) -> Action``
- attributes used by the runner: ``route_key``, ``_call_index``, ``call_log_dir``,
  ``checkpoint_path``, ``last_raw_prediction``, ``last_think_text``

The prompt follows the paper's six-action Think/action contract (the same
contract the paper used to evaluate DeepSeek-V4.1-Flash, which had no official
computer-use schema): task instruction + action schemas + up to three latest
screenshots + all exact previous assistant responses, expecting
``<think>...</think>{"action":{...}}`` in reply.
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from gui_agent_captcha.actions import Action, AtomicAction, PrimitiveAction
from gui_agent_captcha.core import Observation, StepResult
from gui_agent_captcha.models.openai_chat import (
    OnlineSftObservationHistory,
    parse_action_blob,
)
from gui_agent_captcha.models.exploration_depth_with_think import (
    build_exploration_depth_with_think_eval_prompt,
)
from gui_agent_captcha.models.qwen3_vl_sft_local import ModelActionParseError
from gui_agent_captcha.protocol_tracks import split_think_json_response


EXPLORE_PROMPT_SUFFIX = (
    "Before attempting to solve the task, first explore the environment. "
    "The current environment is egocentric."
)


def _image_data_url(path: Path, max_pixels: int | None = None) -> str:
    """Encode a screenshot as a PNG data URL, optionally downscaling first."""
    image = Image.open(path).convert("RGB")
    if max_pixels is not None and image.width * image.height > max_pixels:
        scale = (max_pixels / float(image.width * image.height)) ** 0.5
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.LANCZOS,
        )
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _parse_model_reply(raw_prediction: str, allowed_kinds: Iterable[str]) -> Action:
    """Parse a model reply with the paper's own robust parser, then gate on kinds.

    ``parse_action_blob`` handles the Think/action contract, coordinate macros
    (``click``/``drag`` become AtomicActions with points), shorthand forms, and
    malformed JSON recovery. We then reject kinds outside this task's schema.
    """
    allowed = set(allowed_kinds)
    try:
        action = parse_action_blob(raw_prediction)
    except Exception as error:
        raise ModelActionParseError(
            f"unparseable action reply: {str(error)[:200]}"
        ) from error
    if action.kind not in allowed:
        raise ModelActionParseError(
            f"action kind {action.kind!r} not in allowed kinds {sorted(allowed)}"
        )
    if isinstance(action, PrimitiveAction) and action.kind == "move_to":
        assert action.x is not None and action.y is not None
        return PrimitiveAction(
            kind="move_to",
            x=min(1000, max(0, int(round(float(action.x))))),
            y=min(1000, max(0, int(round(float(action.y))))),
        )
    if isinstance(action, AtomicAction) and action.points:
        clamped = [
            (min(1000, max(0, int(round(float(x))))),
             min(1000, max(0, int(round(float(y))))))
            for x, y in action.points
        ]
        return AtomicAction(kind=action.kind, points=clamped)
    return action




@dataclass
class OpenAICompatibleAPIBackend:
    """Policy backend calling an OpenAI-compatible chat completions endpoint."""

    model: str = "deepseek-v4.1-flash"
    base_url: str = "https://api.openai-proxy.org/v1"
    api_key: str = ""
    max_tokens: int = 1024
    temperature: float = 0.0
    request_timeout_s: float = 180.0
    max_retries: int = 6
    image_history_max: int = 3
    image_max_pixels: int = 921600
    instruction_suffix: str = ""  # e.g. the Table-3 exploration prompt
    system_prompt: str = (
        "You are a GUI agent operating a graphical interface through a fine-grained "
        "action space. Follow the user's action protocol exactly: reply with one "
        "short <think>...</think> block followed by exactly one compact JSON object."
    )
    checkpoint_path: Path = field(default_factory=lambda: Path("api"))
    route_key: str = ""
    call_log_dir: Path | None = None
    last_raw_prediction: str | None = None
    last_think_text: str | None = None
    last_reasoning_content: str | None = None
    last_finish_reason: str | None = None
    last_prompt_messages: list[dict[str, Any]] | None = None
    last_image_paths: tuple[str, ...] = ()
    last_input_token_count: int | None = None
    usage_total: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    )
    _call_index: int = 0
    _observation_history: OnlineSftObservationHistory = field(
        default_factory=OnlineSftObservationHistory, init=False
    )
    _client: Any = None

    # ------------------------------------------------------------------ utils
    def _ensure_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "API key is empty: set OPENAI_API_KEY or --api-key (the "
                    "placeholder skxxxxxxx must be replaced with a real key)"
                )
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.request_timeout_s,
                max_retries=0,  # retries handled below for logging clarity
            )
        return self._client

    def _build_messages(
        self, obs: Observation, history: list[StepResult], *, budget: int | None
    ) -> tuple[list[dict[str, Any]], tuple[Path, ...]]:
        image_history_paths = [
            path
            for path, _cursor in self._observation_history.entries_for(
                obs, history, images_to_keep=max(self.image_history_max, len(history) + 1)
            )
            if path.is_file()
        ]
        prompt_build = build_exploration_depth_with_think_eval_prompt(
            obs=obs,
            history=history,
            image_history_paths=image_history_paths,
            images_to_keep=self.image_history_max,
            budget=budget,
        )
        instruction = (
            "You operate the interface through one primitive action per reply."
        )
        if self.instruction_suffix:
            instruction = f"{instruction} {self.instruction_suffix}".strip()

        user_content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        # prompt_build.messages is a list of OpenAI-style message dicts whose
        # content blocks carry {"type": "text", "text": ...} and
        # {"type": "image", "image": "<path>"} entries.
        for message in prompt_build.messages:
            for block in message.get("content", []):
                block_type = block.get("type")
                if block_type == "text":
                    user_content.append(
                        {"type": "text", "text": str(block.get("text", ""))}
                    )
                elif block_type == "image":
                    image_path = block.get("image")
                    if image_path:
                        user_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": _image_data_url(
                                        Path(str(image_path)), self.image_max_pixels
                                    )
                                },
                            }
                        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        return messages, prompt_build.image_paths

    def _chat(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
        client = self._ensure_client()
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                choice = response.choices[0]
                content = (choice.message.content or "").strip()
                reasoning = getattr(choice.message, "reasoning_content", None) or ""
                finish_reason = getattr(choice, "finish_reason", None)
                usage = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0) or 0,
                    "calls": 1,
                }
                if not content and not reasoning:
                    raise RuntimeError("API returned an empty message")
                self.last_reasoning_content = reasoning or None
                self.last_finish_reason = finish_reason
                return content or f"<think>{reasoning}</think>", usage
            except Exception as error:  # noqa: BLE001 - retry any transport/API error
                last_error = error
                wait = min(60.0, 2.0 * (2**attempt))
                time.sleep(wait)
        raise RuntimeError(
            f"API call failed after {self.max_retries} retries: {last_error}"
        ) from last_error

    # -------------------------------------------------------------- contract
    def predict_action(
        self,
        obs: Observation,
        history: list[StepResult],
        *,
        allowed_kinds: Iterable[str],
        budget: int | None = None,
        condition: str | None = None,
    ) -> Action:
        self._call_index += 1
        self.last_raw_prediction = None
        self.last_think_text = None
        self.last_reasoning_content = None
        self.last_finish_reason = None

        messages, image_paths = self._build_messages(obs, history, budget=budget)
        self.last_prompt_messages = messages
        self.last_image_paths = tuple(str(p) for p in image_paths)
        raw_prediction, usage = self._chat(messages)
        for key in self.usage_total:
            self.usage_total[key] += usage.get(key, 0)
        self.last_raw_prediction = raw_prediction

        think_text, remainder = split_think_json_response(raw_prediction)
        self.last_think_text = think_text

        parse_error: str | None = None
        parsed_action: Action | None = None
        try:
            parsed_action = _parse_model_reply(raw_prediction, allowed_kinds)
            return parsed_action
        except Exception as error:  # noqa: BLE001 - logged then re-raised for the runner
            parse_error = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._write_call_log(
                obs=obs,
                history=history,
                allowed_kinds=allowed_kinds,
                budget=budget,
                condition=condition,
                raw_prediction=raw_prediction,
                parsed_action=parsed_action,
                parse_error=parse_error,
                usage=usage,
            )

    def _write_call_log(
        self,
        *,
        obs: Observation,
        history: list[StepResult],
        allowed_kinds: Iterable[str],
        budget: int | None,
        condition: str | None,
        raw_prediction: str,
        parsed_action: Action | None,
        parse_error: str | None,
        usage: dict[str, int],
    ) -> None:
        if self.call_log_dir is None:
            return
        self.call_log_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "base_url": self.base_url,
            "instruction": obs.instruction,
            "screenshot_path": obs.screenshot_path,
            "history_length": len(history),
            "allowed_kinds": list(allowed_kinds),
            "budget": budget,
            "condition": condition,
            "prompt_messages": self.last_prompt_messages,
            "prompt_image_paths": list(self.last_image_paths),
            "usage": usage,
            "raw_prediction": raw_prediction,
            "think_text": self.last_think_text,
            "reasoning_content": self.last_reasoning_content,
            "finish_reason": self.last_finish_reason,
            "parsed_action": parsed_action.to_dict() if parsed_action is not None else None,
            "parse_error": parse_error,
        }
        path = self.call_log_dir / f"call_{self._call_index:06d}.json"
        # Messages embed base64 screenshots; strip them to keep logs small.
        slim = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
        for message in slim.get("prompt_messages") or []:
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image_url":
                        url = block.get("image_url", {}).get("url", "")
                        block["image_url"]["url"] = f"<{len(url)} chars omitted>"
        path.write_text(json.dumps(slim, ensure_ascii=False, indent=2) + "\n")
