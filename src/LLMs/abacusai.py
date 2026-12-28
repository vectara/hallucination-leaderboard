"""Abacus.AI "Faithful" models via Abacus.AI's OpenAI-compatible endpoint.

Each model is an open-weights base model with a faithfulness "Dial" merged into
its weights (GitHub issues #201-#204). Abacus.AI serves them for the evaluation
window behind an OpenAI-compatible URL; both the URL and the key come from the
environment (ABACUSAI_BASE_URL, ABACUSAI_API_KEY) because the URL can change.

Settings follow Abacus.AI's defaults: the prompt is the only user message (no
system prompt), temperature as configured (their default is 0), and no extra
parameters, so e.g. Qwen4 runs with thinking off as their endpoint is set up.
"""

import os
from typing import Literal

from openai import OpenAI

from . AbstractLLM import AbstractLLM
from .. data_model import BasicLLMConfig, BasicSummary, BasicJudgment
from .. data_model import ModelInstantiationError, SummaryError
from enum import Enum, auto

COMPANY = "abacusai"


class AbacusAIConfig(BasicLLMConfig):
    company: Literal["abacusai"] = "abacusai"
    model_name: Literal[
        "Llama-3.3-70B-Instruct-Faithful",
        "gemma-4-12B-it-faithful",
        "gemma-4-31B-it-faithful",
        "Qwen4-35B-A3B-Faithful",
    ]
    date_code: str = ""
    execution_mode: Literal["api"] = "api"
    endpoint: Literal["chat", "response"] = "chat"
    api_type: Literal["default"] = "default"


class AbacusAISummary(BasicSummary):
    endpoint: Literal["chat", "response"] | None = None
    api_type: Literal["default"] | None = None

    class Config:
        extra = "ignore"


class ClientMode(Enum):
    CHAT_DEFAULT = auto()  # OpenAI-compatible chat completion, prompt as the only user turn
    RESPONSE_DEFAULT = auto()
    UNDEFINED = auto()


class LocalMode(Enum):
    CHAT_DEFAULT = auto()
    RESPONSE_DEFAULT = auto()
    UNDEFINED = auto()


client_mode_group = {
    "Llama-3.3-70B-Instruct-Faithful": {"chat": ClientMode.CHAT_DEFAULT},
    "gemma-4-12B-it-faithful": {"chat": ClientMode.CHAT_DEFAULT},
    "gemma-4-31B-it-faithful": {"chat": ClientMode.CHAT_DEFAULT},
    "Qwen4-35B-A3B-Faithful": {"chat": ClientMode.CHAT_DEFAULT},
}

local_mode_group = {}


class AbacusAILLM(AbstractLLM):
    """Abacus.AI Faithful models served from Abacus.AI's OpenAI-compatible endpoint."""

    def __init__(self, config: AbacusAIConfig):
        super().__init__(config)
        self.endpoint = config.endpoint
        self.execution_mode = config.execution_mode
        self.api_type = config.api_type
        self.full_config = config

    def summarize(self, prepared_text: str) -> str:
        summary = SummaryError.EMPTY_SUMMARY
        if self.client:
            match client_mode_group[self.model_name][self.endpoint]:
                case ClientMode.CHAT_DEFAULT:
                    response = self.client.chat.completions.create(
                        model=f"{COMPANY}/{self.model_name}",
                        messages=[{"role": "user", "content": prepared_text}],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                    summary = response.choices[0].message.content
        elif self.local_model:
            pass
        else:
            raise Exception(
                ModelInstantiationError.MISSING_SETUP.format(
                    class_name=self.__class__.__name__
                )
            )
        return summary

    def setup(self):
        if self.execution_mode == "api":
            if self.model_name in client_mode_group:
                if self.api_type == "default":
                    api_key = os.getenv(f"{COMPANY.upper()}_API_KEY")
                    base_url = os.getenv(f"{COMPANY.upper()}_BASE_URL")
                    assert api_key, f"{COMPANY.upper()}_API_KEY not found in environment"
                    assert base_url, f"{COMPANY.upper()}_BASE_URL not found in environment"
                    # Always pass api_key explicitly: the OpenAI SDK would otherwise fall back to
                    # OPENAI_API_KEY from the environment and send our OpenAI key to this endpoint.
                    self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=600)
                else:
                    raise ValueError(f"Unknown api_type: {self.api_type}")
            else:
                raise Exception(
                    ModelInstantiationError.CANNOT_EXECUTE_IN_MODE.format(
                        model_name=self.model_name,
                        company=self.company,
                        execution_mode=self.execution_mode
                    )
                )

    def teardown(self):
        """Close the client so the threaded pipeline doesn't leak one connection pool per article."""
        if self.client:
            self.close_client()
        elif self.local_model:
            pass

    def close_client(self):
        if self.client:
            self.client.close()
        self.client = None
