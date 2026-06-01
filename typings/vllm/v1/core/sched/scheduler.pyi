from vllm.v1.core.kv_cache_manager import KVCacheManager

class VLLMRequest:
    request_id: str
    prompt_len: int
    num_generated_tokens: int

class Scheduler:
    waiting: list[VLLMRequest]
    running: list[VLLMRequest]
    kv_cache_manager: KVCacheManager

    def schedule(self) -> object: ...
