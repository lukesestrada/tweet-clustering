"""Thin chat-model interface so the pipeline can be tested without network calls."""

from __future__ import annotations

from typing import Protocol

from . import config


class ChatModel(Protocol):
    name: str

    def complete(self, prompt: str) -> str: ...


class OpenAIChat:
    def __init__(self, model: str = config.CHAT_MODEL, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(max_retries=5)
        self.client = client
        self.name = model

    def complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.name,
            messages=[{"role": "user", "content": prompt}],
        )
        return (response.choices[0].message.content or "").strip()
