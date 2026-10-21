#!/usr/bin/env python3
"""Make Bench2DriveZoo / Hydra-NeXt setup.py honour FORCE_CUDA=1 (build-time, image copy only).

Upstream setup.py enables CUDA ops only when `torch.cuda.is_available()` is true (in two places:
make_cuda_ext and get_extensions). `docker build` has no GPU, so without this patch it silently
builds a CPU-only mmcv._ext and fails at the first CUDA op at runtime.

    python patch_setup_force_cuda.py /workspace/zoo/b2dzoo/setup.py
"""
import sys

OLD = "if torch.cuda.is_available():"
NEW = "if torch.cuda.is_available() or os.getenv('FORCE_CUDA', '0') == '1':  # [AD_env patch]"


def main(path: str) -> None:
    src = open(path).read()
    if "[AD_env patch]" in src:
        print(f"already patched: {path}")
        return
    n = src.count(OLD)
    if n != 2 or "\nimport os\n" not in src:
        sys.exit(f"patch_setup_force_cuda: expected 2 occurrences + 'import os' in {path}, got {n}")
    open(path, "w").write(src.replace(OLD, NEW))
    print(f"patched ({n} sites): {path}")


if __name__ == "__main__":
    main(sys.argv[1])
