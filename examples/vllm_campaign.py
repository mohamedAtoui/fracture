"""Experimental Linux/CUDA adapter usage. This is not a verified bug reproducer."""

import fracture
from fracture.targets.vllm import VLLMTarget


class VLLMCampaign:
    @staticmethod
    def run() -> None:
        target = VLLMTarget(model="Qwen/Qwen2.5-0.5B-Instruct", enforce_eager=True)
        for finding in fracture.Campaign(target=target, iterations=10, seed=42).run():
            print(finding)


if __name__ == "__main__":
    VLLMCampaign.run()
