from vllm.v1.core.sched.scheduler import Scheduler

class LLMEngine:
    scheduler: Scheduler

class LLM:
    llm_engine: LLMEngine

    def __init__(self, *, model: str, **engine_kwargs: object) -> None: ...
    def generate(self, prompt: str, sampling_params: object | None = ...) -> object: ...
