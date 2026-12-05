# Setup details

The README's quick start is enough on most machines. This page covers the rest.

## Platforms

Runs on Linux, macOS and Windows, on CUDA, Apple MPS or CPU. Both the render
backend and the torch device are detected automatically.

| platform | rendering | notes |
|---|---|---|
| Windows | WGL | use `make` from Git Bash, or run the `scripts/*.py` directly |
| macOS (Intel or Apple Silicon) | CGL | trains on `mps`; the interactive viewer needs `mjpython scripts/view_scene.py` |
| Linux with a desktop | GLX | |
| Linux headless / CI | EGL, else OSMesa | probed by rendering a real frame, because cloud images ship `libEGL.so` with no driver behind it |

The detected backend is cached in `.simgrasp_gl_backend`; delete that file to
re-probe, or set `MUJOCO_GL` yourself. On headless Linux with neither backend:

```bash
sudo apt-get install -y libosmesa6      # software, works anywhere
sudo apt-get install -y libegl1         # hardware, needs a GPU driver
```

## Without make (macOS, Linux)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python scripts/check_install.py
.venv/bin/python scripts/run_baseline.py --episodes 200 --workers 4
.venv/bin/python scripts/collect_dataset.py --episodes 10000 --workers 4 --split seen --out data/grasp10k
.venv/bin/python scripts/train.py --data data/grasp10k --out runs/grasp_cnn
.venv/bin/python scripts/evaluate.py --checkpoint runs/grasp_cnn/best.pt
```

## Windows (cmd.exe)

Each command on one line. On Windows the default PyPI `torch` wheel is CPU-only,
so NVIDIA users should install the CUDA build first (match the CUDA version to
the driver):

```cmd
py -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python scripts\fetch_assets.py
.venv\Scripts\python scripts\check_install.py
```

`check_install.py` prints the selected torch device; if it says `cpu` on an
NVIDIA machine, the CUDA wheel did not install.

## Training without a GPU

A step at the default 224x224 input costs about 3.7 s on four CPU cores.
`--input-size 112` is about 4x cheaper (7 min per epoch over 9,000 samples) and
quantises grasp positions to 4.4 mm instead of 2.2 mm, which is acceptable next
to 20 to 60 mm objects. The reference checkpoint was trained this way:

```bash
python scripts/train.py --data data/grasp10k --out runs/grasp_cnn \
    --epochs 12 --batch-size 16 --input-size 112
```

## A segfault with no traceback on headless Linux

Almost always software rendering (OSMesa) together with a CUDA PyTorch wheel:
Mesa's `llvmpipe` and PyTorch's bundled Triton each load their own LLVM, and
whichever loads second crashes the process. `scripts/_bootstrap.py` imports
torch and Triton before any GL context exists, so this only bites in your own
scripts. Import torch **and** `triton` before touching MuJoCo's renderer
(importing torch alone is not enough, it loads Triton lazily), or install a GPU
driver so EGL is used. Details in [design.md section 8](design.md).
