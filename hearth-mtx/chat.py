"""Share Hearth's OpenAI tool and prompt conventions without loading XRT."""

import json
import sys
from pathlib import Path

from jinja2 import TemplateError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hearth-npu"))
from hearth_npu.tokenizer import Qwen4Tokenizer
from hearth_npu.tool_parser import StreamingToolCallParser, tool_schemas_by_name  # noqa: F401


class Renderer(Qwen4Tokenizer):
    def __init__(self, model):
        self.chat_template = model.meta.get("tokenizer.chat_template", "")
        self.encoder = model.codec.ids
        self.decoder = model.codec.tokens
        self.bos_token_id = model.codec.bos
        self.eos_token_id = model.codec.eos

    def encode(self, text, *, allow_special=True):
        # The GGUF codec tokenizes the finished string exactly once, including BOS.
        return text

    def prompt(self, body):
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Expected nonempty messages")
        clean = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in (
                "user",
                "system",
                "developer",
                "assistant",
                "tool",
            ):
                raise ValueError("Invalid chat message role")
            msg = dict(msg)
            calls = msg.get("tool_calls") or []
            if not isinstance(calls, list) or any(
                not isinstance(c, dict) or not isinstance(c.get("function"), dict)
                for c in calls
            ):
                raise ValueError("Invalid assistant tool_calls")
            if msg["role"] == "developer":
                msg["role"] = "system"
            text = msg.get("content")
            if isinstance(text, list):
                if any(
                    not isinstance(p, dict) or not isinstance(p.get("text"), str)
                    for p in text
                ):
                    raise ValueError("Only text parts are supported")
                text = "".join(p["text"] for p in text)
            if text is None and msg.get("tool_calls"):
                text = ""
            if not isinstance(text, str):
                raise TypeError("Expected text content")
            msg["content"] = text
            clean.append(msg)
        tools = body.get("tools") or []
        choice = body.get("tool_choice") or "auto"
        if not isinstance(tools, list) or len(tool_schemas_by_name(tools)) != len(
            tools
        ):
            raise ValueError("Expected uniquely named tools")
        if choice == "none":
            tools = []
        elif isinstance(choice, dict):
            if choice.get("type") != "function" or not isinstance(
                choice.get("function"), dict
            ):
                raise ValueError("Invalid function choice")
            name = choice["function"].get("name")
            tools = [t for t in tools if t.get("function", t).get("name") == name]
            if not tools:
                raise ValueError("Unknown selected function")
        elif choice not in ("required", "auto") or (choice == "required" and not tools):
            raise ValueError("Invalid tool_choice")
        if choice == "required" or isinstance(choice, dict):
            instruction = "Call one of the provided functions for this turn."
            if clean[0]["role"] == "system":
                clean[0]["content"] += "\n" + instruction
            else:
                clean.insert(0, {"role": "system", "content": instruction})
        if body.get("chat_template_kwargs") and not isinstance(
            body["chat_template_kwargs"], dict
        ):
            raise ValueError("Invalid chat_template_kwargs")
        think = bool(
            body.get(
                "enable_thinking",
                (body.get("chat_template_kwargs") or {}).get("enable_thinking", False),
            )
        )
        if self.chat_template and (not tools or "tools" in self.chat_template):
            try:
                prompt = self.render_native_chat(
                    clean,
                    tools=tools or None,
                    tool_choice=choice,
                    enable_thinking=think,
                )
            except TemplateError as exc:
                raise ValueError(str(exc)) from exc
        else:
            chatml = "<|im_start|>" in self.encoder

            def turn(role, text):
                return (
                    f"<|im_start|>{role}\n{text}<|im_end|>\n"
                    if chatml
                    else f"{role}: {text}\n"
                )

            prompt = (
                turn("system", self._render_tools_block(tools, choice)) if tools else ""
            )
            for msg in clean:
                text = msg["content"]
                for call in msg.get("tool_calls") or []:
                    text += (
                        "<tool_call>" + json.dumps(call["function"]) + "</tool_call>"
                    )
                if msg["role"] == "tool":
                    text = "<tool_response>" + text + "</tool_response>"
                prompt += turn(msg["role"], text)
            prompt += "<|im_start|>assistant\n" if chatml else "assistant: "
            if think:
                prompt += "<think>\n"
        if self.bos_token_id is not None:
            prompt = prompt.removeprefix(self.decoder[self.bos_token_id])
        return prompt, tools, prompt.rstrip().endswith("<think>")
