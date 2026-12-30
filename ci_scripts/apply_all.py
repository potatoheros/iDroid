"""Entry point applying clean v5 patches onto materialized metal2vulkan & reims-vgpu trees."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from m2v_export import apply_export  # noqa: E402
from m2v_memory import apply_memory  # noqa: E402
from m2v_simple import apply_simple  # noqa: E402
from rvg_patch import apply_rvg  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: apply_all.py <metal2vulkan_dir> <reims_vgpu_dir>")
    m2v_root = Path(sys.argv[1]).resolve()
    rvg_root = Path(sys.argv[2]).resolve()
    probe_rs = (HERE / "dma_heap_probe.rs").read_text(encoding="utf-8")
    test_rs = (HERE / "rvg_test.rs").read_text(encoding="utf-8")
    apply_simple(m2v_root)
    apply_memory(m2v_root)
    apply_export(m2v_root, probe_rs)
    apply_rvg(rvg_root, test_rs)
    print("All v5 source edits applied cleanly.")


if __name__ == "__main__":
    main()
