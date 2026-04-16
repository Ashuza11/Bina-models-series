"""
BinaModels — Afrobeats LoRA (Single-Genre)
===========================================
Trains a dedicated LoRA on the 20 Afrobeats songs only.
Produces cleaner genre output with less bleed from Amapiano/Rhumba.

GPU:    L4  (24 GB VRAM, $0.80/hr)
Model:  ACE-Step 1.5 SFT
Songs:  20 Afrobeats (14 AI + 6 real)
Epochs: 300  (ACE-Step recommends 800 for 10–20 songs; 300 is a safe start)

── Estimated cost ────────────────────────────────────────────────────────────
  preprocess  :  ~5 min  (L4 GPU)   →  ~$0.07  (once)
  train 300ep :  ~35–40 min (L4)    →  ~$0.50
  ─────────────────────────────────────────────────────
  TOTAL       :                     ~$0.57

── Run order ─────────────────────────────────────────────────────────────────
  # Step 0 — split main dataset.json into genre files (run once locally)
  python Binadataset/split_dataset_by_genre.py

  # Step 1 — upload dataset (if not already done by the main script)
  modal run binamodels_modal.py::upload_dataset

  # Step 2 — preprocess Afrobeats songs → tensors (separate tensor dir)
  modal run binamodels_afrobeats_modal.py::preprocess

  # Step 3 — train Afrobeats LoRA
  modal run binamodels_afrobeats_modal.py::train

  # Step 4 — test in Gradio (shared gradio_test with the main script)
  modal serve binamodels_afrobeats_modal.py

  # Retrieve trained adapter
  modal volume get binamodels-lora-output /lora_afrobeats ./lora_afrobeats_local

── Inference trigger tag ─────────────────────────────────────────────────────
  afrobeats_bina

── LoRA path to load in Gradio ───────────────────────────────────────────────
  /mnt/output/lora_afrobeats/best
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

# ── Genre config ───────────────────────────────────────────────────────────────
GENRE = "Afrobeats"
GENRE_KEY = "afrobeats"               # used in dir/file names
DATASET_JSON = "dataset_afrobeats.json"  # created by split_dataset_by_genre.py
TRIGGER_TAG = "afrobeats_bina"

# ── Training hyperparameters ──────────────────────────────────────────────────
MODEL_VARIANT = "sft"

# Single-genre LoRA: lower rank to reduce overfitting on 20 songs
LORA_RANK = 32             # 64 risks memorising training songs on 20-song dataset
# scaling = alpha/rank = 2.0 (same ratio as combined)
LORA_ALPHA = 64
DROPOUT = 0.1
LEARNING_RATE = 1e-4
EPOCHS = 300            # 300 is a safe start; ACE-Step docs say 800 for 10–20 songs
# resume with --resume-from if you want more
BATCH_SIZE = 1
GRAD_ACCUM = 4
OPTIMIZER = "adamw8bit"
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50             # shorter warmup — fewer total steps than combined run
MAX_GRAD_NORM = 1.0
CHUNK_DURATION = 60
SAVE_EVERY = 30
SAVE_BEST_AFTER = 80            # start tracking best after 80/300 epochs
MAX_DURATION = 220            # longest Afrobeats song: Birthday.wav ~193s

GPU_TYPE = "L4"

# ── Modal volume mount points ──────────────────────────────────────────────────
SIDESTEP_DIR = "/workspace/Side-Step"
ACESTEP_DIR = "/workspace/ACE-Step-1.5"
DATASET_MOUNT = "/mnt/dataset"
MODELS_MOUNT = "/mnt/models"
OUTPUT_MOUNT = "/mnt/output"

DATASET_DIR = f"{DATASET_MOUNT}/Binadataset"
# separate from combined tensors
TENSORS_DIR = f"{DATASET_MOUNT}/tensors_{GENRE_KEY}"
CKPT_DIR = f"{MODELS_MOUNT}/checkpoints"
LORA_OUT_DIR = f"{OUTPUT_MOUNT}/lora_{GENRE_KEY}"

LOCAL_DATASET_PATH = Path("/home/ashuza/2026-project/binamodels/Binadataset")

# ── Modal infrastructure ───────────────────────────────────────────────────────
app = modal.App(f"binamodels-{GENRE_KEY}-finetune")

# Reuse the same shared volumes as the main script
model_vol = modal.Volume.from_name(
    "binamodels-model-weights", create_if_missing=True)
dataset_vol = modal.Volume.from_name(
    "binamodels-dataset",       create_if_missing=True)
output_vol = modal.Volume.from_name(
    "binamodels-lora-output",   create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ffmpeg", "libsndfile1", "build-essential")
    .run_commands(
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        f"git clone https://github.com/koda-dernet/Side-Step.git {SIDESTEP_DIR}",
        f"git clone https://github.com/ace-step/ACE-Step-1.5.git {ACESTEP_DIR}",
    )
    .env({
        "PATH":                 "/root/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    .workdir(SIDESTEP_DIR)
    .run_commands("uv sync")
    .workdir(ACESTEP_DIR)
    .run_commands(
        "rm -f uv.lock acestep/third_parts/nano-vllm/uv.lock",
        "uv sync",
    )
    .run_commands("pip install tensorboard")
)


# ── Preprocess: Afrobeats audio → tensors ────────────────────────────────────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT:  model_vol,
        DATASET_MOUNT: dataset_vol,
    },
    gpu=GPU_TYPE,
    timeout=3600,
    memory=8192,
)
def preprocess():
    """Preprocess Afrobeats songs into a separate tensor directory.

    Run once. Tensors are stored separately from the combined run so they don't
    interfere. The combined preprocessing tensors remain intact.

    If you already have tensors from a previous run here, delete them first:
        modal volume rm binamodels-dataset /tensors_afrobeats --recursive
    """
    manifest_path = f"{TENSORS_DIR}/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        print(f"Tensors already exist ({len(manifest)} samples). Skipping.")
        print(f"  Delete {TENSORS_DIR} on the volume to re-preprocess.")
        return

    os.makedirs(TENSORS_DIR, exist_ok=True)
    _symlink_checkpoints()

    json_original = f"{DATASET_DIR}/{DATASET_JSON}"
    json_patched = f"{DATASET_MOUNT}/dataset_{GENRE_KEY}_modal.json"
    _patch_dataset_json(json_original, json_patched, DATASET_DIR)

    print(f"Preprocessing {GENRE} songs (genre-only subset)...")
    print(f"  Dataset JSON: {DATASET_JSON}")
    print(f"  Tensor output: {TENSORS_DIR}")

    subprocess.run(
        [
            "uv", "run", "sidestep", "train",
            "--preprocess-only",
            "--dataset-json",   json_patched,
            "--tensor-output",  TENSORS_DIR,
            "--model",          MODEL_VARIANT,
            "--checkpoint-dir", CKPT_DIR,
            "--max-duration",   str(MAX_DURATION),
            "--normalize",      "lufs",
            "--target-lufs",    "-14.0",
        ],
        cwd=SIDESTEP_DIR,
        env=_build_env(),
        check=True,
    )

    dataset_vol.commit()
    print(f"Tensors saved to {TENSORS_DIR}")
    print("Next: modal run binamodels_afrobeats_modal.py::train")


# ── Train: Afrobeats LoRA ─────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT:  model_vol,
        DATASET_MOUNT: dataset_vol,
        OUTPUT_MOUNT:  output_vol,
    },
    gpu=GPU_TYPE,
    timeout=86400,
    memory=16384,
)
def train(resume_from: str = ""):
    """Train an Afrobeats-only LoRA adapter.

    Single-genre training gives the model a focused signal — no Amapiano
    or Rhumba patterns to confuse it. Loss target is lower: 0.3–0.4.

    Inference:
        Trigger tag:  afrobeats_bina
        LoRA path:    /mnt/output/lora_afrobeats/best
        Steps: 50  Shift: 1.0  CFG: 7.0  Scale: 1.0
    """
    os.makedirs(LORA_OUT_DIR, exist_ok=True)
    _symlink_checkpoints()

    cmd = [
        "uv", "run", "sidestep", "train",
        "--model",                   MODEL_VARIANT,
        "--checkpoint-dir",          CKPT_DIR,
        "--dataset-dir",             TENSORS_DIR,
        "--output-dir",              LORA_OUT_DIR,
        "--epochs",                  str(EPOCHS),
        "--lr",                      str(LEARNING_RATE),
        "--rank",                    str(LORA_RANK),
        "--alpha",                   str(LORA_ALPHA),
        "--dropout",                 str(DROPOUT),
        "--batch-size",              str(BATCH_SIZE),
        "--gradient-accumulation",   str(GRAD_ACCUM),
        "--optimizer-type",          OPTIMIZER,
        "--weight-decay",            str(WEIGHT_DECAY),
        "--warmup-steps",            str(WARMUP_STEPS),
        "--max-grad-norm",           str(MAX_GRAD_NORM),
        "--chunk-duration",          str(CHUNK_DURATION),
        "--scheduler-type",          "cosine",
        "--save-every",              str(SAVE_EVERY),
        "--save-best",
        "--save-best-after",         str(SAVE_BEST_AFTER),
        "--log-dir",                 f"{LORA_OUT_DIR}/logs",
        "--timestep-mode",           "continuous",
        "--adaptive-timestep-ratio", "0.3",
        "--cfg-ratio",               "0.15",
        "--loss-weighting",          "none",
        "--offload-encoder",
        "--gradient-checkpointing",
    ]

    if resume_from:
        cmd += ["--resume-from", resume_from]
        print(f"Resuming from: {resume_from}")

    print(f"""
╔══════════════════════════════════════════════════════╗
║      BinaModels — {GENRE} LoRA Training              ║
╠══════════════════════════════════════════════════════╣
║  GPU          {GPU_TYPE} (24 GB, $0.80/hr)
║  Songs        20 Afrobeats (single-genre)
║  LoRA rank    {LORA_RANK}  alpha {LORA_ALPHA}  dropout {DROPOUT}
║  Epochs       {EPOCHS}
║  LR           {LEARNING_RATE}  warmup {WARMUP_STEPS}  decay {WEIGHT_DECAY}
║  Trigger tag  {TRIGGER_TAG}
║  Output       {LORA_OUT_DIR}
╚══════════════════════════════════════════════════════╝
    """)

    subprocess.run(cmd, cwd=SIDESTEP_DIR, env=_build_env(),
                   check=True, input=b"y\n")

    output_vol.commit()
    print(f"Training complete. Adapter saved to {LORA_OUT_DIR}")
    print("\nTo download:")
    print(
        f"  modal volume get binamodels-lora-output /lora_{GENRE_KEY} ./lora_{GENRE_KEY}_local")


# ── Gradio test ───────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={
        MODELS_MOUNT: model_vol,
        OUTPUT_MOUNT: output_vol,
    },
    gpu=GPU_TYPE,
    timeout=1200,
    memory=16384,
)
@modal.web_server(port=7860, startup_timeout=300)
def gradio_test():
    """Start ACE-Step Gradio UI pre-pointed at the Afrobeats LoRA.

        modal serve binamodels_afrobeats_modal.py

    In the Gradio UI LoRA section:
        LoRA path:  /mnt/output/lora_afrobeats/best
        LoRA scale: 1.0

    Test prompt:
        afrobeats_bina, Afrobeats, drums, bass, Afrobeats bass synth,
        synth chord stabs, African children's voices, educational,
        joyful, energetic, 100 BPM, C major
    """
    gradio_output_dir = f"{OUTPUT_MOUNT}/gradio_outputs"
    os.makedirs(gradio_output_dir, exist_ok=True)

    env = _build_env()
    env["GRADIO_TEMP_DIR"] = gradio_output_dir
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


# ── TensorBoard ───────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={OUTPUT_MOUNT: output_vol},
    timeout=3600,
    cpu=1.0,
)
@modal.web_server(port=6006, startup_timeout=30)
def tensorboard():
    """Live loss curves for the Afrobeats training run.

        modal serve binamodels_afrobeats_modal.py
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _patch_dataset_json(src: str, dest: str, dataset_dir: str) -> None:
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
    print(f"Patched {patched} audio_path entries → {dest}")


def _symlink_checkpoints() -> None:
    sidestep_ckpt = f"{SIDESTEP_DIR}/checkpoints"
    if os.path.islink(sidestep_ckpt):
        os.unlink(sidestep_ckpt)
    elif os.path.isdir(sidestep_ckpt):
        shutil.rmtree(sidestep_ckpt)
    os.symlink(CKPT_DIR, sidestep_ckpt)


def _build_env() -> dict:
    env = os.environ.copy()
    env["PATH"] = "/root/.local/bin:/usr/local/bin:/usr/bin:/bin"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_HOME"] = "/usr/local/cuda"
    ld_base = "/usr/local/cuda/lib64"
    existing = env.get("LD_LIBRARY_PATH", "")
    if ld_base not in existing:
        env["LD_LIBRARY_PATH"] = f"{ld_base}:{existing}"
    return env
