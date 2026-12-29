"""Cube-and-bin simulation for a Franka Panda, built on LIBERO (robosuite + MuJoCo)."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIBERO_ROOT = ROOT / "third_party" / "LIBERO"

# Render without a window. EGL works on this laptop even with the NVIDIA driver down.
os.environ.setdefault("MUJOCO_GL", "egl")

# LIBERO asks questions on first import unless its config exists. Keep ours inside the project, not in ~/.libero.
_cfg = ROOT / ".libero"
os.environ["LIBERO_CONFIG_PATH"] = str(_cfg)
_cfg.mkdir(exist_ok=True)
_base = LIBERO_ROOT / "libero" / "libero"
(_cfg / "config.yaml").write_text(
    f"benchmark_root: {_base}\nbddl_files: {_base}/bddl_files\ninit_states: {_base}/init_files\n"
    f"datasets: {_base.parent}/datasets\nassets: {_base}/assets\n"
)
if str(LIBERO_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBERO_ROOT))
