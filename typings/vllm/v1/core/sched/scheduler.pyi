from vllm.v1.core.kv_cache_manager import KVCacheManager

class Scheduler:
    waiting: list[object]
    running: list[object]
    kv_cache_manager: KVCacheManager

    def schedule(self) -> object: ...
