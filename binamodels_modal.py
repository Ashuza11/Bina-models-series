"""
BinaModels — ACE-Step 1.5 LoRA Fine-Tuning on Modal
====================================================
GPU:    L4  (24 GB VRAM, $0.80/hr) — Flash Attention 2, good value sweet spot
Model:  ACE-Step 1.5 SFT  (highest quality, easiest fine-tuning)
Trainer: Side-Step (CLI-first, no Gradio needed)

── Estimated cost per full training run ──────────────────────────────────────
  download_models :  ~30 min (CPU only)       →  ~$0.05  (once, cached)
  preprocess      :  ~15–20 min (L4 GPU)      →  ~$0.20  (once per dataset version)
  train 100 epochs:  ~1–1.5 hr (L4 GPU)      →  ~$0.80–1.20
  ─────────────────────────────────────────────────────
  TOTAL per run   :                           ~$1.00–1.50
  Budget $91      :  ≈ 60–90 full training runs possible

── Run order ─────────────────────────────────────────────────────────────────
  pip install modal
  modal setup                                          # authenticate once

  # Step 1 — upload local dataset to Modal volume (run once)
  modal run binamodels_modal.py::upload_dataset

  # Step 2 — download ACE-Step model weights (~8 GB, run once)
  modal run binamodels_modal.py::download_models

  # Step 3 — preprocess audio → tensors (run once per dataset version)
  modal run binamodels_modal.py::preprocess

  # Step 4 — LoRA training (main workload, re-run to experiment)
  modal run binamodels_modal.py::train
  # Resume a stopped run:
  modal run binamodels_modal.py::train --resume-from /mnt/output/lora/checkpoint-epoch-100

  # Step 5 — download trained LoRA to local disk
  modal volume get binamodels-lora-output /lora ./lora_output_local
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

# ── Configuration ─────────────────────────────────────────────────────────────
# Edit these before running

LOCAL_DATASET_PATH = Path("/home/ashuza/2026-project/binamodels/Binadataset")
LOCAL_LORA_OUTPUT  = Path("/home/ashuza/2026-project/binamodels/lora_output_modal")

MODEL_VARIANT  = "sft"          # "base" | "sft" (recommended) | "turbo"
                                # sft   → high quality, 50-step inference, shift=1.0
                                # base  → simplest, 50-step inference, shift=1.0
                                # turbo → 8-step inference, shift=3.0, harder to fine-tune

LORA_RANK      = 64             # 16=small/fast, 64=recommended default, 128=max quality
LORA_ALPHA     = 128            # scaling = alpha/rank; keep at 2×rank (128 for rank 64)
                                # lower to rank value (64) to reduce effective scaling if overfitting
DROPOUT        = 0.1            # LoRA dropout; raise to 0.2 if overfitting, lower to 0.05 if underfitting
LEARNING_RATE  = 1e-4           # start here; raise to 3e-4 if underfitting, lower to 5e-5 if overfitting
EPOCHS         = 150            # Run 2: raised from 100 — loss 0.728 needs more steps to reach target 0.4–0.5
BATCH_SIZE     = 1              # 1 for safe L4 usage; try 2 if no OOM
GRAD_ACCUM     = 4              # effective batch = BATCH_SIZE × GRAD_ACCUM = 4
                                # raise to 8 if loss is unstable; does NOT affect peak VRAM
OPTIMIZER      = "adamw8bit"    # "adamw" | "adamw8bit" (saves ~30% VRAM) | "adafactor" (extreme OOM)
WEIGHT_DECAY   = 0.01           # L2 regularization; raise to 0.05 if overfitting
WARMUP_STEPS   = 100            # LR ramps up over first N optimizer steps; raise to 200 if unstable start
MAX_GRAD_NORM  = 1.0            # gradient clipping; lower to 0.5 if loss spikes
CHUNK_DURATION = 60             # randomly crop N seconds per song per step (data augmentation)
                                # Side-Step warns: values below 60s may reduce full-length inference quality
SAVE_EVERY     = 20             # checkpoint interval in epochs
SAVE_BEST_AFTER = 50            # start tracking best checkpoint after this epoch
                                # raised to 50 for 150-epoch run
MAX_DURATION   = 510            # seconds — clips longer than this get truncated
                                # 510s covers all songs including P176_Rhumba (501s)
                                # default is 240s — we raise it to keep longer real songs

GPU_TYPE       = "L4"           # 24 GB VRAM, $0.80/hr, Flash Attention 2 (Ada Lovelace)
                                # Upgrade options:  "A10G" ($1.10), "L40S" ($1.95), "A100" ($2.10)

# ── Modal volume mount points (inside containers) ─────────────────────────────
SIDESTEP_DIR  = "/workspace/Side-Step"
ACESTEP_DIR   = "/workspace/ACE-Step-1.5"   # acestep-download lives here
DATASET_MOUNT = "/mnt/dataset"      # dataset_vol
MODELS_MOUNT  = "/mnt/models"       # model_vol
OUTPUT_MOUNT  = "/mnt/output"       # output_vol

DATASET_DIR   = f"{DATASET_MOUNT}/Binadataset"
TENSORS_DIR   = f"{DATASET_MOUNT}/tensors"
CKPT_DIR      = f"{MODELS_MOUNT}/checkpoints"
LORA_OUT_DIR  = f"{OUTPUT_MOUNT}/lora"

# ── Modal infrastructure ──────────────────────────────────────────────────────
app = modal.App("binamodels-finetune")

model_vol   = modal.Volume.from_name("binamodels-model-weights", create_if_missing=True)
dataset_vol = modal.Volume.from_name("binamodels-dataset",       create_if_missing=True)
output_vol  = modal.Volume.from_name("binamodels-lora-output",   create_if_missing=True)

# Container image — Side-Step + PyTorch CUDA + Flash Attention 2 all baked in.
# Build time: ~8–12 min (first time only; cached on Modal after that).
# Flash Attention 2 installs via pre-built wheel — no CUDA compilation needed.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ffmpeg", "libsndfile1", "build-essential")
    .run_commands(
        # Install uv
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        # Side-Step — LoRA trainer
        f"git clone https://github.com/koda-dernet/Side-Step.git {SIDESTEP_DIR}",
        # ACE-Step-1.5 — provides acestep-download CLI and model utilities
        f"git clone https://github.com/ace-step/ACE-Step-1.5.git {ACESTEP_DIR}",
    )
    .env({
        "PATH":                 "/root/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    # Install Side-Step dependencies (flash-attn, torch, etc.)
    .workdir(SIDESTEP_DIR)
    .run_commands("uv sync")
    # Install ACE-Step-1.5 dependencies (registers acestep-download entry point)
    # Delete lock files first — they may have been generated on Windows and will
    # cause uv to try installing win_amd64 flash-attn wheels on Linux otherwise.
    .workdir(ACESTEP_DIR)
    .run_commands(
        "rm -f uv.lock acestep/third_parts/nano-vllm/uv.lock",
        "uv sync",
    )
    # Install tensorboard globally so modal serve tensorboard works
    .run_commands("pip install tensorboard")
)


# ── Step 1 — Upload dataset to Modal volume ───────────────────────────────────

@app.local_entrypoint()
def upload_dataset():
    """Upload the local Binadataset directory to the Modal dataset volume.

    Run this once (or again whenever the dataset changes).
    The WAV files total ~1–2 GB so allow a few minutes.
    """
    if not LOCAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {LOCAL_DATASET_PATH}\n"
            "Make sure Binadataset/ exists at that path."
        )

    wav_count = len(list(LOCAL_DATASET_PATH.rglob("*.wav")))
    print(f"Uploading {LOCAL_DATASET_PATH}  ({wav_count} WAV files) → Modal volume...")

    with dataset_vol.batch_upload(force=True) as batch:
        batch.put_directory(str(LOCAL_DATASET_PATH), "/Binadataset")

    print("✓ Dataset uploaded to volume 'binamodels-dataset' at /Binadataset")
    print("  Next: modal run binamodels_modal.py::download_models")


# ── Step 2 — Download ACE-Step model weights ──────────────────────────────────

@app.function(
    image=image,
    volumes={MODELS_MOUNT: model_vol},
    timeout=3600,
    cpu=2.0,          # CPU-only — no GPU needed for download
    memory=4096,
)
def download_models():
    """Download ACE-Step 1.5 model weights (~8 GB) to the persistent model volume.

    Run once. Re-running is safe — skips if already downloaded.
    """
    if os.path.exists(CKPT_DIR) and any(Path(CKPT_DIR).rglob("*.safetensors")):
        count = sum(1 for _ in Path(CKPT_DIR).rglob("*.safetensors"))
        print(f"✓ Model weights already cached ({count} .safetensors files). Skipping.")
        return

    os.makedirs(CKPT_DIR, exist_ok=True)
    _symlink_checkpoints()

    print("Downloading ACE-Step 1.5 sft weights (~8 GB)...")
    subprocess.run(
        [
            "uv", "run", "acestep-download",
            "--model", "acestep-v15-sft",   # downloads base bundle + sft DiT
            "--dir",   CKPT_DIR,            # save directly to the model volume
        ],
        cwd=ACESTEP_DIR,    # acestep-download lives in ACE-Step-1.5, not Side-Step
        env=_build_env(),
        check=True,
    )

    model_vol.commit()
    print(f"✓ Weights saved to volume at {CKPT_DIR}")
    print("  Next: modal run binamodels_modal.py::preprocess")


# ── Step 3 — Preprocess audio → tensors ──────────────────────────────────────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT:  model_vol,
        DATASET_MOUNT: dataset_vol,
    },
    gpu=GPU_TYPE,     # DiT encoder pass needs ~6 GB VRAM
    timeout=3600,
    memory=8192,
)
def preprocess():
    """Convert audio files to training tensors and save to the dataset volume.

    Run once per dataset version (re-run if you add/change songs).
    Two-pass process:
      Pass 1 — VAE + Text Encoder  (~3 GB VRAM, fast)
      Pass 2 — DiT Encoder         (~6 GB VRAM, slower)
    Estimated time: ~10–20 min for 48 songs on L4.
    """
    manifest_path = f"{TENSORS_DIR}/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        print(f"✓ Tensors already exist ({len(manifest)} samples). Skipping preprocessing.")
        print("  Delete /mnt/dataset/tensors/ on the volume to force re-preprocessing.")
        return

    os.makedirs(TENSORS_DIR, exist_ok=True)
    _symlink_checkpoints()

    # Rewrite audio_path entries to use the volume mount path
    json_original = f"{DATASET_DIR}/dataset.json"
    json_patched  = f"{DATASET_MOUNT}/dataset_modal.json"
    _patch_dataset_json(json_original, json_patched, DATASET_DIR)

    env = _build_env()

    print(f"Preprocessing dataset: {DATASET_DIR}")
    print(f"Model variant:         {MODEL_VARIANT}")
    print(f"Max audio duration:    {MAX_DURATION}s")
    print(f"Output tensors:        {TENSORS_DIR}")

    subprocess.run(
        [
            "uv", "run", "sidestep", "train",
            "--preprocess-only",             # preprocess audio → tensors, then exit
            "--dataset-json",    json_patched,
            "--tensor-output",   TENSORS_DIR,
            "--model",           MODEL_VARIANT,
            "--checkpoint-dir",  CKPT_DIR,
            "--max-duration",    str(MAX_DURATION),
            "--normalize",       "lufs",   # normalize all audio to -14 LUFS before encoding
            "--target-lufs",     "-14.0",  # reduces loss variance from volume differences between tracks
        ],
        cwd=SIDESTEP_DIR,
        env=env,
        check=True,
    )

    dataset_vol.commit()
    print(f"✓ Tensors saved to {TENSORS_DIR}")
    print("  Next: modal run binamodels_modal.py::train")


# ── Step 4 — LoRA training ────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT:  model_vol,
        DATASET_MOUNT: dataset_vol,
        OUTPUT_MOUNT:  output_vol,
    },
    gpu=GPU_TYPE,
    # Training 100 epochs × 60 songs on L4 ≈ 1–1.5 hr → ~$0.80–1.20
    # Modal Team plan supports up to 24-hour function timeouts.
    timeout=86400,
    memory=16384,
)
def train(resume_from: str = ""):
    """Fine-tune ACE-Step 1.5 using LoRA on the BinaModels dataset.

    Args:
        resume_from: Path to a checkpoint directory to resume from.
                     Leave empty to start fresh.
                     Example: "/mnt/output/lora/checkpoint-epoch-100"

    Training config:
        GPU:          L4 (24 GB VRAM, $0.80/hr)
        Model:        ACE-Step 1.5 SFT
        LoRA rank:    64  alpha 128  dropout 0.1
        Epochs:       100   (Side-Step recommendation: 50–100 for 50+ songs)
        LR:           1e-4  warmup 100 steps  cosine decay
        Optimizer:    adamw8bit  (saves ~30% VRAM vs adamw)
        Batch size:   1 × grad_accum 4 = effective batch 4
        Chunk:        45s  (data augmentation — crops random window per step)
        Timestep mode: continuous  (logit-normal; SFT/base. turbo uses discrete)
        Encoder offload: ON  (saves ~3 GB VRAM on L4)

    Loss targets:
        Good convergence:  loss dropping steadily, <0.3 by epoch 100–150
        Overfitting sign:  loss starts rising again → use --save-best checkpoint
        Not learning:      loss flat after 30 epochs → raise LR to 3e-4 or lower dropout

    After training, download the adapter:
        modal volume get binamodels-lora-output /lora ./lora_output_local

    Use the adapter in ACE-Step inference:
        uv run acestep  (load adapter path, enable LoRA, scale=1.0)
        Trigger tag:  binamodels_african_children
        Inference shift: 1.0  (for sft/base model)
    """
    os.makedirs(LORA_OUT_DIR, exist_ok=True)
    _symlink_checkpoints()

    env = _build_env()

    cmd = [
        "uv", "run", "sidestep", "train",
        "--model",             MODEL_VARIANT,
        "--checkpoint-dir",    CKPT_DIR,        # path to downloaded ACE-Step weights
        "--dataset-dir",       TENSORS_DIR,
        "--output-dir",        LORA_OUT_DIR,
        "--epochs",            str(EPOCHS),
        "--lr",                str(LEARNING_RATE),
        "--rank",              str(LORA_RANK),
        "--alpha",             str(LORA_ALPHA),
        "--dropout",           str(DROPOUT),
        "--batch-size",        str(BATCH_SIZE),
        "--gradient-accumulation", str(GRAD_ACCUM),
        "--optimizer-type",    OPTIMIZER,
        "--weight-decay",      str(WEIGHT_DECAY),
        "--warmup-steps",      str(WARMUP_STEPS),
        "--max-grad-norm",     str(MAX_GRAD_NORM),
        "--chunk-duration",    str(CHUNK_DURATION),
        "--scheduler-type",    "cosine",
        "--save-every",        str(SAVE_EVERY),
        "--save-best",
        "--save-best-after",   str(SAVE_BEST_AFTER),
        "--log-dir",           f"{LORA_OUT_DIR}/logs",  # persist TensorBoard logs to volume
        "--timestep-mode",          "continuous",  # SFT/base: logit-normal sampling (turbo uses discrete)
        "--adaptive-timestep-ratio", "0.3",       # biases 30% of steps toward low-noise detail (SFT only)
        "--cfg-ratio",         "0.15",       # 15% CFG dropout — matches sft pre-training
        "--loss-weighting",    "none",        # change to min_snr if output sounds mushy
        "--offload-encoder",                  # saves ~3 GB VRAM — keep ON for L4
        "--gradient-checkpointing",           # saves ~40% activation VRAM (10–30% slower)
        # "--no-target-mlp",                  # uncomment to save VRAM if OOM
        # "--loss-weighting",  "min_snr",     # uncomment if output lacks timbral detail
        # "--snr-gamma",       "5.0",         # only used with min_snr
    ]

    if resume_from:
        cmd += ["--resume-from", resume_from]
        print(f"Resuming from checkpoint: {resume_from}")
    else:
        print("Starting fresh training run.")

    print(f"""
╔══════════════════════════════════════════════════════╗
║         BinaModels — ACE-Step 1.5 LoRA Training      ║
╠══════════════════════════════════════════════════════╣
║  GPU          {GPU_TYPE} (24 GB, $0.80/hr)
║  Model        ACE-Step 1.5 {MODEL_VARIANT}
║  LoRA rank    {LORA_RANK}  alpha {LORA_ALPHA}  dropout {DROPOUT}
║  Epochs       {EPOCHS}
║  LR           {LEARNING_RATE}  warmup {WARMUP_STEPS} steps  decay {WEIGHT_DECAY}
║  Optimizer    {OPTIMIZER}  grad_clip {MAX_GRAD_NORM}
║  Batch        {BATCH_SIZE} × accum {GRAD_ACCUM} = effective {BATCH_SIZE * GRAD_ACCUM}
║  Chunk        {CHUNK_DURATION}s  save_best_after epoch {SAVE_BEST_AFTER}
║  Output       {LORA_OUT_DIR}
╚══════════════════════════════════════════════════════╝
    """)

    subprocess.run(cmd, cwd=SIDESTEP_DIR, env=env, check=True, input=b"y\n")

    output_vol.commit()
    print(f"✓ Training complete. LoRA adapter saved to {LORA_OUT_DIR}")
    print("\nTo download the adapter locally:")
    print("  modal volume get binamodels-lora-output /lora ./lora_output_local")


# ── Step 5 — Test inference: Gradio UI with your trained LoRA on Modal GPU ────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT: model_vol,
        OUTPUT_MOUNT: output_vol,
    },
    gpu=GPU_TYPE,
    timeout=1200,       # 20 min session — re-run if you need longer ($0.27 max)
    memory=16384,
)
@modal.web_server(port=7860, startup_timeout=300)
def gradio_test():
    """Start ACE-Step Gradio UI on a Modal L4 GPU with your trained LoRA.

    Run with:
        modal serve binamodels_modal.py

    Modal will print a public HTTPS URL — open it in your browser.

    In the Gradio UI:
      - Checkpoint dir is pre-loaded from the volume
      - In the LoRA / Advanced section, set:
          LoRA path  →  /mnt/output/lora/best
          LoRA scale →  1.0
      - Use these inference settings for SFT model:
          Steps:    50
          Shift:    1.0
          CFG scale: 7.0

    Example prompt to test BinaModels style:
      "Amapiano, piano, bass, marimba, children educational, joyful, 95 BPM, D major"
    Example lyrics:
      "[Verse 1]\\nLet us count together, one two three..."
    """
    gradio_output_dir = f"{OUTPUT_MOUNT}/gradio_outputs"
    os.makedirs(gradio_output_dir, exist_ok=True)

    env = _build_env()
    # GRADIO_TEMP_DIR  — where Gradio writes generated files
    # GRADIO_ALLOWED_PATHS — directories Gradio is allowed to serve back to browser
    # Both are required; without GRADIO_ALLOWED_PATHS you get "File not allowed"
    env["GRADIO_TEMP_DIR"]      = gradio_output_dir
    env["GRADIO_ALLOWED_PATHS"] = f"{gradio_output_dir}:/tmp"

    subprocess.Popen(
        [
            "uv", "run", "acestep",
            "--config_path",  f"acestep-v15-{MODEL_VARIANT}",
            "--server-name",  "0.0.0.0",
            "--port",         "7860",
            "--init_llm",     "false",
            "--init_service", "true",
        ],
        cwd=ACESTEP_DIR,
        env=env,
    )


# ── TensorBoard — live loss curves during or after training ───────────────────

@app.function(
    image=image,
    volumes={OUTPUT_MOUNT: output_vol},
    timeout=3600,   # stays alive up to 1 hr — re-run if you need longer
    cpu=1.0,
)
@modal.web_server(port=6006, startup_timeout=30)
def tensorboard():
    """Serve TensorBoard — open the printed URL in your browser.

    Use modal serve (not modal run) in a separate terminal:
        modal serve binamodels_modal.py

    Modal prints a public HTTPS URL for the tensorboard endpoint.
    Side-Step writes TensorBoard logs to: <output-dir>/logs/
    Keep this running alongside training to see live loss curves.
    """
    subprocess.Popen(
        [
            "tensorboard",
            "--logdir", f"{LORA_OUT_DIR}/logs",
            "--host",   "0.0.0.0",
            "--port",   "6006",
        ],
        env=_build_env(),
    )


# ── Verify CLI flags (run this first before preprocess/train) ─────────────────

@app.function(
    image=image,
    volumes={MODELS_MOUNT: model_vol},
    timeout=120,
    cpu=1.0,
)
def check_flags():
    """Print Side-Step's actual help text so you can verify flag names before running.

    Some flags in the train/preprocess commands were sourced from docs and may
    differ from the actual train.py implementation. Run this first:

        modal run binamodels_modal.py::check_flags

    Then cross-check against: --grad-accum, --max-duration, --audio-dir,
    --offload-encoder, --optimizer-type, --batch-size
    """
    print("=" * 60)
    print("Side-Step train.py -- help output")
    print("=" * 60)
    result = subprocess.run(
        ["uv", "run", "sidestep", "train", "--help"],
        cwd=SIDESTEP_DIR,
        env=_build_env(),
        capture_output=False,
    )
    if result.returncode != 0:
        # Some CLIs exit non-zero on --help; print stderr too
        print("\n(exit code non-zero — help text may still be above)")


# ── Helper functions ──────────────────────────────────────────────────────────

def _patch_dataset_json(src: str, dest: str, dataset_dir: str) -> None:
    """Rewrite dataset.json audio_path entries from local Linux paths
    to Modal volume paths (e.g. /home/ashuza/... → /mnt/dataset/Binadataset/...)."""
    with open(src, encoding="utf-8") as f:
        data = json.load(f)

    patched = 0
    for s in data["samples"]:
        old = s["audio_path"]
        new = re.sub(r"^.*/Binadataset/", f"{dataset_dir}/", old)
        if old != new:
            s["audio_path"] = new
            patched += 1

    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"✓ Patched {patched} audio_path entries → {dest}")


def _symlink_checkpoints() -> None:
    """Point Side-Step's expected ./checkpoints/ directory to the model volume."""
    sidestep_ckpt = f"{SIDESTEP_DIR}/checkpoints"
    if os.path.islink(sidestep_ckpt):
        os.unlink(sidestep_ckpt)
    elif os.path.isdir(sidestep_ckpt):
        shutil.rmtree(sidestep_ckpt)
    os.symlink(CKPT_DIR, sidestep_ckpt)


def _build_env() -> dict:
    """Build subprocess env with CUDA paths that Modal GPU containers need."""
    env = os.environ.copy()
    env["PATH"]                 = "/root/.local/bin:/usr/local/bin:/usr/bin:/bin"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_HOME"]            = "/usr/local/cuda"
    ld_base                     = "/usr/local/cuda/lib64"
    existing                    = env.get("LD_LIBRARY_PATH", "")
    if ld_base not in existing:
        env["LD_LIBRARY_PATH"]  = f"{ld_base}:{existing}"
    return env
