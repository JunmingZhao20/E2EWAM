# RoboTwin 2.0

[Install E2EWAM](../README.md#installation) and download UMT5-XXL from the [Model Zoo](../README.md#model-zoo). Run commands from the repository root.

- **Evaluate** `E2EWAM-FT-RoboTwin` on Clean and Randomized. Go to [simulator setup](#simulator-setup).
- **Fine-tune** `E2EWAM-Pretrain` on Clean. Start with [dataset preparation](#dataset-preparation).

## Dataset Preparation

Download the [Clean demonstrations](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset) for all 50 tasks. Use the `aloha-agilex_clean_50.zip` archives, each with 50 episodes.

```bash
uvx --from huggingface-hub hf download TianxingChen/RoboTwin2.0 \
  --repo-type dataset --revision 9dc9299c163db059931898a9f0852098a61155a1 \
  --include 'dataset/*/aloha-agilex_clean_50.zip' --local-dir data/robotwin
```

Extract the HDF5 files and instructions with `bsdtar` (`libarchive-tools` on Ubuntu).

```bash
for archive in data/robotwin/dataset/*/aloha-agilex_clean_50.zip; do
  task=$(basename "$(dirname "$archive")")
  target="data/robotwin/dataset/Clean/$task"
  mkdir -p "$target"
  bsdtar -xf "$archive" -C "$target" --strip-components 1 \
    '*/data/*.hdf5' '*/instructions/*.json'
done
```

Training reads the HDF5 files directly. Keep `data/robotwin/dataset/Clean/` in place after indexing. Run the preparation command once and make both `data/robotwin/` and `data/robotwin_ft/` available on both nodes.

```bash
uv sync --locked --extra train
.venv/bin/python scripts/prepare_data.py --config configs/robotwin.yaml \
  --raw data/robotwin --text models/umt5-xxl --out data/robotwin_ft
```

## Fine-tuning

The reference run uses **two nodes with 8 BF16-capable CUDA GPUs each**. Each GPU processes 16 samples per update for a global batch size of 256.

Run `uv sync --locked --extra train` on each node and make the pretrained weights available on both. Use a shared `runs/robotwin` directory so all ranks can write to the same checkpoint.

Run the following command on **both nodes**. Use the same reachable address for node 0 and the same free port on both nodes. Set `NODE_RANK` to `0` on the first node and `1` on the second.

```bash
MASTER_ADDR=node0  # Replace with the hostname or IP address of node 0.
MASTER_PORT=29500
NODE_RANK=0        # Set to 1 on the second node.

.venv/bin/torchrun --nnodes 2 --nproc-per-node 8 \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  scripts/finetune.py --config configs/robotwin.yaml --data data/robotwin_ft \
  --micro-batch-size 16 --pretrained models/E2EWAM-Pretrain --out runs/robotwin
```

The trained policy is saved to `runs/robotwin/policy`.

If GPU memory is limited, set `--micro-batch-size 8` to accumulate gradients over two passes per update while keeping the global batch size unchanged.

**Single-GPU smoke test only.** If the model and optimizer fit on one GPU, run one update in a separate output directory. This still requires 256 forward and backward passes.

```bash
.venv/bin/python scripts/finetune.py --config configs/robotwin.yaml --data data/robotwin_ft \
  --pretrained models/E2EWAM-Pretrain --out runs/robotwin-smoke \
  --micro-batch-size 1 --stop-after 1
```

## Simulator Setup

On Linux x86-64, follow the [RoboTwin prerequisites](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) for NVIDIA graphics and Vulkan. Building cuRobo requires a visible GPU, a CUDA 12 toolkit with `nvcc` and a compatible C++ compiler. Set `CUDA_HOME` to the toolkit directory.

Create a separate simulator environment and download the [assets](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186). The setup script pins the simulator assets separately from the training demonstrations and verifies their SHA-256 checksums. Allow space for 14.9 GB of downloads plus the extracted files.

```bash
git submodule update --init third_party/RoboTwin
uv venv --python 3.10.19 .venv-robotwin
.venv-robotwin/bin/python scripts/setup_robotwin.py
.venv-robotwin/bin/python scripts/setup_robotwin.py --assets
```

Check the installation and confirm that the renderer prints `Render Well`.

```bash
.venv-robotwin/bin/python scripts/setup_robotwin.py --check
(cd third_party/RoboTwin && ../../.venv-robotwin/bin/python scripts/test_render.py)
```

## Evaluation

The same policy runs on Clean and Randomized, with 5,000 trials per mode. For your own policy, set `POLICY=runs/robotwin/policy`. Choose a fresh output directory for each run.

```bash
POLICY=models/E2EWAM-FT-RoboTwin
RESULTS=results/robotwin

for mode in clean randomized; do
  .venv-robotwin/bin/python scripts/eval_robotwin.py --mode "$mode" --gpus 0 \
    --root third_party/RoboTwin \
    --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
    --text models/umt5-xxl --out "$RESULTS/$mode"
done
```

To run one mode, keep only `clean` or `randomized` in the loop. Use `--gpus 0,1` to split tasks across two GPUs.

Print success rates and write `summary.json` in each mode directory.

```bash
.venv/bin/python scripts/summarize.py --results "$RESULTS"
```
