# GLM-OCR Fine-tuning with LLaMA-Factory

> **This is a patched fork** of [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) with two bug fixes and a performance optimization required for fine-tuning [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR). See [Patches Applied](#patches-applied) for details.

---

## What Was Trained

| Run | Config | Frozen layers | Result |
|-----|--------|---------------|--------|
| 1 | `glm_ocr_full_sft_a100.yaml` (freeze_vision_tower: true) | Vision tower + projector | `NafisAshraf/GLM-OCR-finetuned-vision-frozen` |
| 2 | `glm_ocr_full_sft_a100.yaml` (all freeze_* false) | None (full SFT) | `NafisAshraf/GLM-OCR-finetuned-all-layers` |

Both runs: 100k OCR samples, 1 epoch, A100 80GB SXM4, batch size 64 (16 × 4 grad accum), lr 1e-5, ~3–5h each.

---

## Hardware Requirements

| Component | Minimum | Used |
|-----------|---------|------|
| GPU | A100 40GB | A100 SXM4 80GB |
| RAM | 64 GB | 2 TB |
| `/dev/shm` RAM disk | 50 GB | 117 GB |
| Storage | 100 GB | MooseFS (RunPod) |

> **Critical:** images **must** be copied to `/dev/shm` (RAM disk). The model's image processor is called once per sample during tokenization; at 320ms per open on a network filesystem × 100k samples × 16 workers, tokenization takes 3+ hours. From RAM disk it takes ~3 minutes.

---

## Patches Applied

### 1. `src/llamafactory/data/mm_plugin.py` — image_grid_thw cache

**Problem:** `GLM4VPlugin.process_messages` calls the full image processor on every sample during tokenization, even when all images are the same size. On 100k samples this is the tokenization bottleneck.

**Fix:** Added a module-level `_IMAGE_GRID_THW_CACHE: dict[tuple[int,int], Tensor]` that maps `(width, height)` → `image_grid_thw` tensor. On a cache hit the full image processor is skipped. For datasets where all images are the same size (as with typical OCR line images), this makes tokenization ~100× faster.

This patch is already committed in this repo — no manual action needed.

### 2. `transformers/integrations/flash_attention.py` — `s_aux` None guard

**Problem:** In transformers 5.6.0, the Flash Attention forward pass calls `s_aux.to(query.dtype)` unconditionally. When `s_aux=None` (default for GLM-OCR), this crashes with `AttributeError: 'NoneType' object has no attribute 'to'`.

**Fix:** Guard with `if s_aux is not None else None`.

This patch is **not** in this repo (it lives in the installed `transformers` package). The `setup_env.sh` script applies it automatically.

---

## Setup (New Environment)

### 1. Clone and install

```bash
git clone https://github.com/NafisAshraf/LLaMA-Factory-GLM-OCR.git
cd LLaMA-Factory-GLM-OCR

# Apply bug fixes and install
bash examples/glm_ocr/setup_env.sh
```

### 2. Install exact package versions

These versions are known-good. Mismatches (especially transformers) may re-introduce bugs:

```bash
pip install \
  "transformers==5.6.0" \
  "flash-attn==2.8.3" \
  "liger-kernel==0.8.0" \
  "deepspeed==0.18.4" \
  "peft==0.18.1" \
  "accelerate==1.11.0" \
  "trl==0.24.0" \
  "datasets==4.0.0"
```

> **Important:** Do NOT upgrade transformers above 5.6.0. GLM-OCR (`GlmOcrForConditionalGeneration`) is natively included only from 5.6.0 onward, and the s_aux bug fix assumes 5.6.0's signature. Always set `DISABLE_VERSION_CHECK=1` when running training.

### 3. Prepare dataset

Your dataset must be a JSONL file (one JSON object per line) in ShareGPT format:

```json
{
  "messages": [
    {"role": "user",    "content": "<image>\nPlease perform OCR on the image."},
    {"role": "assistant","content": "The text in the image is: Hello World"}
  ],
  "images": ["data/images/line_000000000.png"]
}
```

Image paths are relative to the `data/` directory inside the LLaMA-Factory repo root.

**Register your dataset** in `data/dataset_info.json`:

```json
"my_ocr_dataset": {
  "file_name": "my_ocr_dataset.json",
  "formatting": "sharegpt",
  "columns": {"messages": "messages", "images": "images"},
  "tags": {
    "role_tag": "role", "content_tag": "content",
    "user_tag": "user",  "assistant_tag": "assistant"
  }
}
```

Then create the symlinks:

```bash
# Point my_ocr_dataset.json at your actual JSONL file
ln -s /path/to/your/data.json data/my_ocr_dataset.json

# Create data/data/images/ directory pointing to your images
mkdir -p data/data
ln -s /path/to/your/images data/data/images
```

### 4. Copy images to RAM disk

```bash
# Allocate RAM disk if needed (adjust size to your image total)
# On RunPod, /dev/shm is already a tmpfs

mkdir -p /dev/shm/ocr_images
cp /path/to/your/images/*.png /dev/shm/ocr_images/
# Or with rsync for progress:
rsync -a --progress /path/to/your/images/ /dev/shm/ocr_images/

# Then update the symlink to point to RAM disk
rm data/data/images
ln -s /dev/shm/ocr_images data/data/images
```

---

## Training

### Configuration

Edit `examples/glm_ocr/glm_ocr_full_sft_a100.yaml` before training:

```yaml
# Change these per run:
output_dir: /workspace/saves/glm-ocr/full/sft-all-layers   # where to save checkpoints
freeze_vision_tower: false          # true = freeze vision encoder only
freeze_multi_modal_projector: false # true = freeze projector
freeze_language_model: false        # true = freeze LLM (LoRA/adapter only)
num_train_epochs: 1                 # how many epochs
```

**Two common configurations:**

| Mode | freeze_vision_tower | freeze_multi_modal_projector | freeze_language_model | Notes |
|------|--------------------|-----------------------------|----------------------|-------|
| LLM-only SFT | `true` | `true` | `false` | Faster, ~3.2h/epoch. Good first run. |
| Full SFT | `false` | `false` | `false` | All 1.1B params trainable. ~4.8h/epoch. |

### Launch

```bash
cd /path/to/LLaMA-Factory-GLM-OCR
bash examples/glm_ocr/run_training.sh
```

Or manually:

```bash
cd /path/to/LLaMA-Factory-GLM-OCR

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
TOKENIZERS_PARALLELISM=false \
DISABLE_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES=0 \
nohup llamafactory-cli train examples/glm_ocr/glm_ocr_full_sft_a100.yaml \
  > /workspace/training.log 2>&1 & echo $! | tee /workspace/training.pid
```

> **Why OMP/MKL_NUM_THREADS=4?** On machines with 256+ CPUs, PyTorch spawns 128 threads per dataloader worker by default. With 16 workers that is 2048 threads competing for 256 CPUs — causing severe oversubscription that stalls tokenization for 90+ minutes. Capping at 4 threads keeps total thread count sane.

### Monitor training

```bash
# Live log (may have binary noise from mixed processes)
tail -f /workspace/training.log

# Clean loss-only view (handles binary data in log)
watch -n 60 "strings /workspace/training.log | grep \"'loss'\" | tail -5"

# GPU usage
nvidia-smi

# Confirm the right number of epochs/steps
strings /workspace/training.log | grep -E "Total optim|Num update|trainable params"
```

Expected loss curve (100k OCR samples, 1 epoch):
- Step 20: ~0.83
- Step 40: ~0.58
- Step ~200: ~0.15
- Final (~1563): ~0.03–0.05

### Stop training

```bash
# Graceful stop (saves final checkpoint)
kill $(cat /workspace/training.pid)

# If that doesn't work (the pid file holds the nohup parent, not the trainer):
pkill -f "llamafactory-cli"

# Nuclear option:
pkill -9 -f "llamafactory-cli"

# Verify stopped:
ps aux | grep -E "llamafactory|python3" | grep -v grep
```

> **Known issue:** `kill $(cat training.pid)` kills the nohup shell but not the actual Python trainer child process. Always verify with `ps aux` after killing.

---

## After Training — Upload to HuggingFace

```python
from huggingface_hub import HfApi, upload_folder

# Find the latest checkpoint
import os, glob
ckpt_dirs = sorted(glob.glob("/workspace/saves/glm-ocr/full/sft-*/checkpoint-*"))
latest = ckpt_dirs[-1]
print(f"Uploading: {latest}")

upload_folder(
    folder_path=latest,
    repo_id="YourUsername/GLM-OCR-finetuned-all-layers",
    repo_type="model",
    token="hf_YOUR_TOKEN_HERE",
    ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "training_args.bin"],
)
print("Done.")
```

---

## Key Environment Variables

| Variable | Value | Why |
|----------|-------|-----|
| `DISABLE_VERSION_CHECK=1` | always | LLaMA-Factory 0.9.5.dev0 version check fails without it |
| `OMP_NUM_THREADS=4` | 4 | Prevent CPU thread oversubscription on many-core machines |
| `MKL_NUM_THREADS=4` | 4 | Same |
| `TOKENIZERS_PARALLELISM=false` | false | Suppresses HF tokenizer fork warning |
| `CUDA_VISIBLE_DEVICES=0` | 0 | Single GPU training |

---

## Troubleshooting

### Tokenization hangs at 0% for 90+ minutes
- **Cause A:** Images on a slow network filesystem (NFS/MooseFS). Copy to `/dev/shm`.
- **Cause B:** Thread oversubscription. Ensure `OMP_NUM_THREADS=4` is set.

### `AttributeError: 'NoneType' object has no attribute 'to'`
- Flash attention bug. Run `bash examples/glm_ocr/setup_env.sh` again, or apply manually:
  ```bash
  FLASH_FILE=$(python3 -c "import transformers,os; print(os.path.join(os.path.dirname(transformers.__file__),'integrations','flash_attention.py'))")
  sed -i 's/s_aux=s_aux\.to(query\.dtype),/s_aux=s_aux.to(query.dtype) if s_aux is not None else None,/g' "$FLASH_FILE"
  ```

### Training loss not decreasing / NaN loss
- Check `max_grad_norm: 1.0` is set in the YAML.
- Check `bf16: true` (A100 supports bf16; use fp16 only on older GPUs).
- Verify images load correctly: `python3 -c "from PIL import Image; img=Image.open('/dev/shm/ocr_images/line_000000000.png'); print(img.size)"`.

### `kill $(cat training.pid)` doesn't stop training
- The pid file holds the nohup shell PID, not the Python trainer. Use `pkill -f "llamafactory-cli"` instead.

### Old training process still running after kill
- Use `pkill -9 -f "llamafactory-cli"` and verify with `ps aux | grep llamafactory`.
- Two processes writing to the same `training.log` causes log corruption (binary mixed output). Use `strings training.log` instead of `grep` to read corrupted logs.

---

## File Structure

```
examples/glm_ocr/
├── README.md                    ← this file
├── glm_ocr_full_sft_a100.yaml   ← training config (edit per run)
├── setup_env.sh                 ← apply patches + install deps
└── run_training.sh              ← launch training

src/llamafactory/data/
└── mm_plugin.py                 ← patched: _IMAGE_GRID_THW_CACHE added

data/
├── dataset_info.json            ← patched: my_ocr_dataset entry added
├── my_ocr_dataset.json          ← symlink to your JSONL (gitignored)
└── data/
    └── images/                  ← symlink to /dev/shm/ocr_images (gitignored)
```
