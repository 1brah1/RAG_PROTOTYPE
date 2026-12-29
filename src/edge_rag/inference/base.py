from __future__ import annotations

from abc import ABC, abstractmethod

from edge_rag.types import GenerationResult


class InferenceClient(ABC):
    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    def uses_local_gpu(self) -> bool:
        """Whether generation runs on this machine's GPU, so nvidia-smi readings apply to it."""
        return True

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        raise NotImplementedError
