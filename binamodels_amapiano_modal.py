"""
BinaModels — Amapiano LoRA (Single-Genre)
==========================================
Trains a dedicated LoRA on the 20 Amapiano songs only.
Amapiano was the most problematic genre in the combined run — this isolates
it so the log drum / piano / sub-bass signature gets a clean, focused signal.

GPU:    L4  (24 GB VRAM, $0.80/hr)
Model:  ACE-Step 1.5 SFT
Songs:  20 Amapiano (14 AI with lyrics + 6 real instrumentals)
Epochs: 300

── Estimated cost ────────────────────────────────────────────────────────────
  preprocess  :  ~5 min  (L4 GPU)   →  ~$0.07  (once)
  train 300ep :  ~35–40 min (L4)    →  ~$0.50
  ─────────────────────────────────────────────────────
  TOTAL       :                     ~$0.57

── Run order ─────────────────────────────────────────────────────────────────
  # Step 0 — split main dataset.json (run once locally)
  python Binadataset/split_dataset_by_genre.py

  # Step 1 — upload dataset (if not already done)
  modal run binamodels_modal.py::upload_dataset

  # Step 2 — preprocess Amapiano songs → tensors
  modal run binamodels_amapiano_modal.py::preprocess

  # Step 3 — train Amapiano LoRA
  modal run binamodels_amapiano_modal.py::train

  # Step 4 — test in Gradio
  modal serve binamodels_amapiano_modal.py

  # Retrieve trained adapter
  modal volume get binamodels-lora-output /lora_amapiano ./lora_amapiano_local

── Inference trigger tag ─────────────────────────────────────────────────────
  amapiano_bina

── LoRA path to load in Gradio ───────────────────────────────────────────────
  /mnt/output/lora_amapiano/best
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

# ── Genre config ───────────────────────────────────────────────────────────────
GENRE = "Amapiano"
GENRE_KEY = "amapiano"
DATASET_JSON = "dataset_amapiano.json"
TRIGGER_TAG = "amapiano_bina"

# ── Training hyperparameters ──────────────────────────────────────────────────
MODEL_VARIANT = "sft"

LORA_RANK = 32
LORA_ALPHA = 64
DROPOUT = 0.1
LEARNING_RATE = 1e-4
EPOCHS = 300
BATCH_SIZE = 1
GRAD_ACCUM = 4
OPTIMIZER = "adamw8bit"
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50
MAX_GRAD_NORM = 1.0
CHUNK_DURATION = 60
SAVE_EVERY = 30
SAVE_BEST_AFTER = 80
MAX_DURATION = 280            # longest Amapiano song: suimm_amapiano_vibez.wav ~263s

GPU_TYPE = "L4"

# ── Modal volume mount points ──────────────────────────────────────────────────
SIDESTEP_DIR = "/workspace/Side-Step"
ACESTEP_DIR = "/workspace/ACE-Step-1.5"
DATASET_MOUNT = "/mnt/dataset"
MODELS_MOUNT = "/mnt/models"
OUTPUT_MOUNT = "/mnt/output"

DATASET_DIR = f"{DATASET_MOUNT}/Binadataset"
TENSORS_DIR = f"{DATASET_MOUNT}/tensors_{GENRE_KEY}"
CKPT_DIR = f"{MODELS_MOUNT}/checkpoints"
LORA_OUT_DIR = f"{OUTPUT_MOUNT}/lora_{GENRE_KEY}"

# ── Modal infrastructure ───────────────────────────────────────────────────────
app = modal.App(f"binamodels-{GENRE_KEY}-finetune")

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
    """Preprocess Amapiano songs into a separate tensor directory."""
    manifest_path = f"{TENSORS_DIR}/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        print(f"Tensors already exist ({len(manifest)} samples). Skipping.")
        return

    os.makedirs(TENSORS_DIR, exist_ok=True)
    _symlink_checkpoints()

    json_original = f"{DATASET_DIR}/{DATASET_JSON}"
    json_patched = f"{DATASET_MOUNT}/dataset_{GENRE_KEY}_modal.json"
    _patch_dataset_json(json_original, json_patched, DATASET_DIR)

    print(f"Preprocessing {GENRE} songs...")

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
    """Train an Amapiano-only LoRA adapter.

    Amapiano signature: log drum kick, piano chords, sub-bass groove, 112 BPM.
    Single-genre training gives the model a strong, clean Amapiano signal
    without Rhumba guitar or Afrobeats drum patterns bleeding in.

    Inference:
        Trigger tag:  amapiano_bina
        LoRA path:    /mnt/output/lora_amapiano/best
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

    print(f"""
╔══════════════════════════════════════════════════════╗
║      BinaModels — {GENRE} LoRA Training              ║
╠══════════════════════════════════════════════════════╣
║  GPU          {GPU_TYPE} (24 GB, $0.80/hr)
║  Songs        20 Amapiano (single-genre)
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
    """Start ACE-Step Gradio UI pre-pointed at the Amapiano LoRA.

        modal serve binamodels_amapiano_modal.py

    In the Gradio UI LoRA section:
        LoRA path:  /mnt/output/lora_amapiano/best
        LoRA scale: 1.0

    Test prompt:
        amapiano_bina, Amapiano, log drum, piano, sub-bass, synth pads,
        African children's voices, educational, playful, smooth, 112 BPM, A minor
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


@app.function(
    image=image,
    volumes={OUTPUT_MOUNT: output_vol},
    timeout=3600,
    cpu=1.0,
)
@modal.web_server(port=6006, startup_timeout=30)
def tensorboard():
    subprocess.Popen(
        ["tensorboard", "--logdir", f"{LORA_OUT_DIR}/logs",
         "--host", "0.0.0.0", "--port", "6006"],
        env=_build_env(),
    )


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
