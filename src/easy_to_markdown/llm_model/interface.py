from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from easy_to_markdown.llm_model import APIModelConfig, LocalModelConfig
from easy_to_markdown.pkg.result import Result

T = TypeVar("T")


class LocalModelInterface(ABC, Generic[T]):
    @abstractmethod
    def __init__(self, config: LocalModelConfig | APIModelConfig):
        pass

    @staticmethod
    @abstractmethod
    def generate_message(
        content: list[dict[str, Any]] | str, role: str = "user"
    ) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def preprocess_image(
        self, prompt: str | None = None, images: list[str] | None = None
    ) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    async def request_vllm(
        self,
        messages: list[list[dict[str, Any]]],
        schema: type[BaseModel] | None = None,
    ) -> list[Result]:
        pass
