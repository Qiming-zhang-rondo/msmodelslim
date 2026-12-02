"""Create isolated calibration and evaluation launchers from the recorded deployment."""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    base = "/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-SWA-vscale"
    ext = Path("/mnt/sfs_turbo/hxd/qk_alg1_hardmard/vllm_edit/vllm-iquest-npu")
    script = Path("/mnt/sfs_turbo/hxd/qk_alg1_hardmard/script/start_all_mx_alg1_swa_vscale_20261127.sh").read_text()
    # Only Python sources need a private copy. Reuse repository-level package assets.
    runtime = root / "runtime"
    runtime.mkdir()
    for entry in ext.iterdir():
        if entry.name == "vllm_ascend":
            shutil.copytree(entry, runtime / entry.name, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif entry.name != ".git":
            (runtime / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    target = runtime / "vllm_ascend/attention/attention_c8_mxfp.py"
    source = target.read_text()
    anchor = "            value_mxfp8 = torch_npu.npu_quantize("
    if source.count(anchor) != 1:
        raise ValueError("Expected unique E4M3 V cache writer")
    target.write_text(source.replace(anchor, "            from v_capture import capture\n"
        "            capture(self, layer, value, attn_metadata.num_actual_tokens)\n"+anchor))
    for mode in ("capture", "baseline", "candidate"):
        launch = script.replace("--enable-prefix-caching", "--no-enable-prefix-caching")
        if mode == "capture":
            launch = launch.replace(str(ext), f"{runtime}:{root}")
        if mode == "candidate":
            launch = launch.replace(base, base + "-fit-v1")
            probe = "/mnt/sfs_turbo/hxd/debug/iquest-swa-vscale-20261127/loader_probe"
            launch = launch.replace('export PYTHONPATH="', f'export IQUEST_LOADER_AUDIT="{root}/candidate-loader"\nexport PYTHONPATH="{probe}:', 1)
        launch = launch.replace('echo "$!" > "$TASK/service-container.pid"', f'echo "$!" > "{root}/{mode}.pid"')
        launch = launch.replace('set -e', f'set -e\nexport VFIT_RUN="{root}"\nexport SERVICE_LOG="{root}/{mode}.log"', 1)
        (root / f"start-{mode}.sh").write_text(launch)


if __name__ == "__main__":
    main()
