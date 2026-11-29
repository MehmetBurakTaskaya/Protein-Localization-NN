"""Fetch the ESM-2 checkpoints from the Hugging Face Hub at pinned revisions.

    python scripts/02_fetch_models.py

Only the safetensors weights, the config and the tokenizer files are fetched (the repositories
also hold PyTorch and TensorFlow copies of the same weights). The ESM-2 repositories were
published under facebook/ and now resolve to biohub/; the revision hashes pin the files.
"""

import os
import sys
import time

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    # 35M parameters, 12 layers, 480-dimensional embeddings: the model of the analysis
    "esm2_t12_35M_UR50D": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    # 8M parameters, 6 layers, 320-dimensional: used only to test the pipeline quickly
    "esm2_t6_8M_UR50D": "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
}
FILES = ["config.json", "model.safetensors", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.txt"]


def main():
    for name, revision in MODELS.items():
        dest = os.path.join(ROOT, "models", name)
        t0 = time.time()
        snapshot_download(repo_id="biohub/" + name, revision=revision,
                          allow_patterns=FILES, local_dir=dest)
        size = sum(os.path.getsize(os.path.join(dest, f)) for f in FILES)
        print("%-22s %s  %.1f MB  %.0f s" % (name, revision[:10], size / 1e6, time.time() - t0),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
