class BlockPool:
    num_blocks: int
    ref_counts: list[int]
    content_hashes: dict[int, int | None]
    free_block_queue: list[int]

class KVCacheCoordinator:
    cached_block_hash_to_block: dict[int, int]

class KVCacheManager:
    block_pool: BlockPool
    req_to_blocks: dict[str, list[int]]
    coordinator: KVCacheCoordinator
