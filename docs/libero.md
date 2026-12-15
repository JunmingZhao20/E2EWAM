# LIBERO & LIBERO-Plus

[Install E2EWAM](../README.md#installation) and download UMT5-XXL from the [Model Zoo](../README.md#model-zoo). Run commands from the repository root.

- **Evaluate** `E2EWAM-FT-LIBERO` on either benchmark. Go to [simulator setup](#simulator-setup).
- **Fine-tune** `E2EWAM-Pretrain` on LIBERO. Start with [dataset preparation](#dataset-preparation).

## Dataset Preparation

Fine-tuning uses all 1,693 [OpenVLA-filtered demonstrations](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/main) from Spatial, Object, Goal and Long.

```bash
uvx --from huggingface-hub hf download openvla/modified_libero_rlds \
  --repo-type dataset --local-dir data/libero

uv sync --locked --extra train
.venv/bin/python scripts/prepare_data.py --config configs/libero.yaml \
  --raw data/libero --text models/umt5-xxl --out data/libero_ft
```

## Fine-tuning

Set `--nproc-per-node` to the number of BF16-capable CUDA GPUs to use.

```bash
.venv/bin/torchrun --standalone --nproc-per-node 1 scripts/finetune.py \
  --config configs/libero.yaml --data data/libero_ft \
  --pretrained models/E2EWAM-Pretrain --out runs/libero
```

The trained policy is saved to `runs/libero/policy`.

## Simulator Setup

```bash
git submodule update --init third_party/LIBERO third_party/LIBERO-plus
```

Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) in separate environments because both provide the `libero` package. Follow the upstream instructions for the suite you want to run, using the checkout under `third_party/`. Leave `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` unset.

### LIBERO Original

Set `LIBERO_PYTHON` to the path of the LIBERO environment's Python executable. Original reads task instructions from the [HDF5 demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/main).

```bash
uvx --from huggingface-hub hf download yifengzhu-hf/LIBERO-datasets \
  --repo-type dataset --exclude 'libero_90/*' --local-dir data/libero_demos
export LIBERO_DEMOS="$PWD/data/libero_demos"
```

### LIBERO-Plus

Set `PLUS_PYTHON` to the path of the Plus environment's Python executable. Install its extra requirements and extract the [Plus assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main).

```bash
uvx --from huggingface-hub hf download Sylvest/LIBERO-plus assets.zip \
  --repo-type dataset --local-dir data/libero_plus
unzip data/libero_plus/assets.zip -d third_party/LIBERO-plus/libero/libero/
```

## Evaluation

Use the same policy for Original and zero-shot evaluation on Plus. For your own policy, set `POLICY=runs/libero/policy`. Choose a fresh output directory for each run.

```bash
POLICY=models/E2EWAM-FT-LIBERO
RESULTS=results/libero
```

**Original** · 2,000 trials

```bash
"$LIBERO_PYTHON" scripts/eval_libero.py --suite original --gpus 0 \
  --root third_party/LIBERO --demos "$LIBERO_DEMOS" \
  --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
  --text models/umt5-xxl --out "$RESULTS/original"
```

**Plus** · 10,030 trials

```bash
"$PLUS_PYTHON" scripts/eval_libero.py --suite plus --gpus 0 \
  --root third_party/LIBERO-plus \
  --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
  --text models/umt5-xxl --out "$RESULTS/plus"
```

Use `--gpus 0,1` to split tasks across two GPUs. After either or both suites finish, print the success rates and write `summary.json` in each suite directory.

```bash
.venv/bin/python scripts/summarize.py --results "$RESULTS"
```
