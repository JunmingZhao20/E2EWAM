<h1 align="center">E2EWAM</h1>

<p align="center">
  <strong>Elucidating the Design Space of End-to-end<br>
  Latent Representation Learning in World Action Models</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41351"><img height="23" alt="Paper" src="https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://e2ewam.github.io/"><img height="23" alt="Project Page" src="https://img.shields.io/badge/Project%20Page-176B73?style=for-the-badge&amp;logo=githubpages&amp;logoColor=white"></a>
  <a href="https://huggingface.co/E2EWAM"><img height="23" alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-202939?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
</p>

https://github.com/user-attachments/assets/ee6933d8-3e36-44a0-988f-8e3cf210bc76

<p align="center">
  <em>From pixels to latent space</em>
  &nbsp;·&nbsp; <a href="video/teaser.mp4"><strong>Full video (38 s)</strong></a>
</p>

## Installation

Install [uv](https://docs.astral.sh/uv/) and run the following commands.

```bash
git clone https://github.com/JunmingZhao20/E2EWAM.git
cd E2EWAM
uv sync --locked --python 3.11
source .venv/bin/activate
```

<a id="checkpoints"></a>

## Model Zoo

| Model | Use | Download |
|---|---|---|
| **E2EWAM-Pretrain** | Extract visual features or fine-tune a policy | [Hugging Face](https://huggingface.co/E2EWAM/E2EWAM-Pretrain) |
| **E2EWAM-FT-LIBERO** | Evaluate LIBERO and LIBERO-Plus | [Hugging Face](https://huggingface.co/E2EWAM/E2EWAM-FT-LIBERO) |
| **E2EWAM-FT-RoboTwin** | Evaluate RoboTwin 2.0 Clean and Randomized | [Hugging Face](https://huggingface.co/E2EWAM/E2EWAM-FT-RoboTwin) |

Set `MODEL` to the checkpoint you need. For evaluation, download just the fine-tuned policy and UMT5-XXL.

```bash
MODEL=E2EWAM-Pretrain
uvx --from huggingface-hub hf download "E2EWAM/$MODEL" --local-dir "models/$MODEL"
(cd "models/$MODEL" && sha256sum -c SHA256SUMS)
```

<details>
<summary><strong>Download UMT5-XXL</strong> · Required for fine-tuning, action prediction and evaluation</summary>

Both policies share the same [text encoder](https://huggingface.co/google/umt5-xxl/tree/66cb9e7e85526fe440a945569e42c72fb6cbc0ad). Skip this download for visual feature extraction.

```bash
uvx --from huggingface-hub hf download google/umt5-xxl \
  tokenizer.json pytorch_model.bin.index.json \
  pytorch_model-00001-of-00006.bin pytorch_model-00002-of-00006.bin \
  pytorch_model-00003-of-00006.bin \
  --revision 66cb9e7e85526fe440a945569e42c72fb6cbc0ad --local-dir models/umt5-xxl
```

</details>

## Quick Start

### Visual Feature Extraction

Encode an RGB image on CPU and use the mask to identify valid patches.

```python
import numpy as np
from e2ewam import E2EWAM

model = E2EWAM.from_pretrained("models/E2EWAM-Pretrain")
rgb = np.zeros((240, 320, 3), dtype=np.uint8)
features, mask = model.encode_images(rgb, return_mask=True)
print(features.shape, mask.shape)  # [1, 24, 24, 1408], [1, 24, 24]
```

### Action Prediction

Use the LIBERO policy and UMT5-XXL to predict 16 action targets from synthetic inputs on a CUDA GPU.

```python
import numpy as np
from e2ewam import LIBEROPolicy

policy = LIBEROPolicy.from_pretrained(
    "models/E2EWAM-FT-LIBERO", text_dir="models/umt5-xxl", device="cuda"
)
policy.reset()
images = np.zeros((2, 128, 128, 3), dtype=np.uint8)
state = np.array([0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, 1.0])
goals = policy.predict_action(images, state, "open the top drawer")
print(goals.shape)  # (16, 8)
```

## Fine-tuning & Evaluation

Fine-tuning requires BF16-capable CUDA GPUs. The reference runs use **8 GPUs on one node for LIBERO** and **16 GPUs across two nodes for RoboTwin**. If memory is limited, lower `--micro-batch-size` to `8` to keep the same global batch size through gradient accumulation. Use a single GPU only for a smoke test.

To evaluate a released policy, skip fine-tuning and follow the simulator setup for your benchmark. Use `--gpus 0,1` to run on two GPUs.

### LIBERO & LIBERO-Plus

[Dataset preparation](docs/libero.md#dataset-preparation) · [Simulator setup](docs/libero.md#simulator-setup) · [Full guide](docs/libero.md)

<details>
<summary><strong>Fine-tuning</strong></summary>

```bash
uv sync --locked --extra train
.venv/bin/python scripts/prepare_data.py --config configs/libero.yaml \
  --raw data/libero --text models/umt5-xxl --out data/libero_ft

.venv/bin/torchrun --standalone --nproc-per-node 8 scripts/finetune.py \
  --config configs/libero.yaml --data data/libero_ft \
  --micro-batch-size 16 --pretrained models/E2EWAM-Pretrain --out runs/libero
```

</details>

<details>
<summary><strong>Evaluation</strong> · Original and Plus</summary>

To test your own policy, set `POLICY` to `runs/libero/policy` and choose a new `RESULTS` directory.

```bash
POLICY=models/E2EWAM-FT-LIBERO
RESULTS=results/libero

"$LIBERO_PYTHON" scripts/eval_libero.py --suite original --gpus 0 \
  --root third_party/LIBERO --demos "$LIBERO_DEMOS" \
  --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
  --text models/umt5-xxl --out "$RESULTS/original"

"$PLUS_PYTHON" scripts/eval_libero.py --suite plus --gpus 0 \
  --root third_party/LIBERO-plus \
  --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
  --text models/umt5-xxl --out "$RESULTS/plus"

.venv/bin/python scripts/summarize.py --results "$RESULTS"
```

</details>

### RoboTwin 2.0

[Dataset preparation](docs/robotwin.md#dataset-preparation) · [Simulator setup](docs/robotwin.md#simulator-setup) · [Full guide](docs/robotwin.md)

<details>
<summary><strong>Fine-tuning</strong></summary>

Run `uv sync --locked --extra train` on both nodes. Prepare the data once. Both nodes need the same raw data, prepared data and pretrained weights, and must share the `runs/robotwin` output directory.

```bash
.venv/bin/python scripts/prepare_data.py --config configs/robotwin.yaml \
  --raw data/robotwin --text models/umt5-xxl --out data/robotwin_ft
```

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

</details>

<details>
<summary><strong>Evaluation</strong> · Clean and Randomized</summary>

To test your own policy, set `POLICY` to `runs/robotwin/policy` and choose a new `RESULTS` directory.

```bash
POLICY=models/E2EWAM-FT-RoboTwin
RESULTS=results/robotwin

for mode in clean randomized; do
  .venv-robotwin/bin/python scripts/eval_robotwin.py --mode "$mode" --gpus 0 \
    --root third_party/RoboTwin \
    --policy-python "$PWD/.venv/bin/python" --policy "$POLICY" \
    --text models/umt5-xxl --out "$RESULTS/$mode"
done

.venv/bin/python scripts/summarize.py --results "$RESULTS"
```

</details>

## Citation

```bibtex
@article{zhao2026e2ewam,
  title={Elucidating the Design Space of End-to-end Latent Representation Learning in World Action Models},
  author={Zhao, Junming and Sheng, Shi and You, Jiacheng and Li, Chenxi and Hu, Bowen and Yuan, Chengbo and Hu, Yingdong and Ye, Weirui and Gao, Yang},
  journal={arXiv preprint arXiv:2611.41351},
  year={2026}
}
```

## License

The code is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party acknowledgments. Checkpoint, dataset and simulator terms are provided separately.
