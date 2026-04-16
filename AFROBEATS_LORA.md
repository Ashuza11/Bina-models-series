# BinaModels — Nigerian Afrobeats LoRA

Fine-tuned LoRA adapter for generating Nigerian Afrobeats children's educational music
using ACE-Step 1.5 SFT as the base model.

---

## Adapter

| Field | Value |
|-------|-------|
| Base model | ACE-Step 1.5 SFT |
| Adapter type | LoRA |
| Adapter size | 78.1 MiB |
| Saved path (Modal) | `/mnt/output/lora_afrobeats/final` |
| Trigger tag | `afrobeats_bina` |
| Trained by | BinaModels / albinomwigiri |
| Training date | 2026-03-26 |

---

## Dataset

| Field | Value |
|-------|-------|
| Genre | Nigerian Afrobeats |
| Total songs | 20 |
| AI-generated (with lyrics) | 14 |
| Real recordings (with lyrics) | 6 |
| Languages | English, Yoruba, Igbo, Hausa, Ibibio, Nigerian Pidgin English, Swahili, Zulu, Amharic |
| Duration range | 69s – 193s |
| BPM range | 97 – 115 (average: 105) |
| Normalization | -14 LUFS |

### Songs

#### AI-generated (14 songs with lyrics)

| File | Topic | BPM | Key |
|------|-------|-----|-----|
| calls.wav | Obedience and values | 104 | C major |
| colours.wav | Colors and movement | 104 | F major |
| pray.wav | Morning and bedtime prayer | 104 | Bb major |
| read.wav | Literacy and alphabet learning | 106 | C major |
| singalong.wav | Obedience and respect | 97 | C major |
| sleep.wav | Bedtime lullaby | 101 | Bb major |
| Clean_Hands_Song.wav | Hygiene and health | 100 | G major |
| Community_Helpers.wav | Community and careers | 100 | C major |
| Days_with_Toma.wav | Days of the week | 100 | D major |
| Feelings_with_Ayo.wav | Emotions and feelings | 101 | F major |
| Healthy_Foods_Dance.wav | Nutrition and food groups | 103 | C major |
| Hello_Africa.wav | African greetings (multilingual) | 99 | G major |
| Seven_Continents_Dance.wav | World geography | 104 | C major |
| Shapes_with_Glo.wav | Shapes and geometry | 102 | Bb major |

#### Real recordings (6 songs with lyrics)

| File | Topic | Duration | BPM | Key |
|------|-------|----------|-----|-----|
| Birthday.wav | Birthday celebration / twelve months | 193s | 113 | F major |
| Hippopo.wav | Spelling chant (hippopotamus) | 134s | 115 | D major |
| Numbers.wav | Counting in Yoruba, Igbo, Hausa, Ibibio | 168s | 110 | Ab major |
| Parts_of_my_body.wav | Body parts movement song | 128s | 114 | C major |
| Rain_Rain.wav | African nursery rhyme | 131s | 110 | Ab major |
| You Go.wav | Nigerian Pidgin English moral values | 127s | 115 | Bb major |

> **Note:** Unlike the Rhumba LoRA (which has 6 real *instrumental* songs up to 501s),
> all 6 real Afrobeats songs are *vocal* and relatively short (127–193s). The dataset
> is more homogeneous — all 20 songs share the same vocal format, BPM cluster, and
> production style — which makes it easier to learn but gives less acoustic diversity
> per epoch.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA L4 (22 GiB VRAM, $0.80/hr) |
| Trainer | Side-Step v1.1.2-beta |
| Model variant | sft |
| LoRA rank | 32 |
| LoRA alpha | 64 (scaling ratio = 2.0) |
| Dropout | 0.1 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Learning rate | 1e-4 |
| Optimizer | AdamW8bit |
| LR scheduler | Cosine |
| Epochs | 300 |
| Batch size | 1 |
| Gradient accumulation | 4 (effective batch = 4) |
| Steps per epoch | 5 (20 songs ÷ effective batch 4) |
| Total steps | 1,500 |
| Warmup steps | 50 |
| Weight decay | 0.01 |
| Max grad norm | 1.0 |
| Chunk duration | 60s |
| Max audio duration | 220s |
| Timestep mode | continuous (logit-normal, SFT/base) |
| Adaptive timestep ratio | 0.3 |
| CFG dropout ratio | 0.15 |
| Loss weighting | none |
| Gradient checkpointing | ON |
| Encoder offload | ON |
| Precision | bf16 |

---

## Results

| Metric | Value |
|--------|-------|
| Total training time | 52m 28s |
| Starting loss (epoch 1) | 1.2419 |
| Final loss (epoch 300) | 0.6732 (single batch) |
| **Best MA5 loss** | **0.6821 at epoch 287** |
| Best single-batch loss | 0.6077 (epoch 244) |
| Peak VRAM | 4.9 GiB / 24 GiB (20%) |
| Trainable parameters | 40,894,464 (1.68% of 2.43B total) |
| Estimated cost | ~$0.72 (preprocess + train) |

> **Summary display bug:** The training summary printed mid-run shows `Loss: 1.2419 -> 0.8550`
> and `Epochs: 0 / 300`. Both are Side-Step display bugs caused by Modal log interleaving —
> all 300 epochs ran correctly. The authoritative final message at the bottom of the log
> confirms: `LoRA final = best MA5 (epoch 287, MA5: 0.6821)`. The adapter is valid.

### Loss Curve — 6 Phases

```
Epoch   1:  1.2419   fast start — talking drum, Afrobeats bass synth, synth stabs absorbed
Epoch  10:  0.9017   rapid early gains slowing down
Epoch  15:  0.7962   most easy patterns learned
Epoch  20:  0.7866   PLATEAU BEGINS — same wall as Rhumba
Epoch  30:  0.7347   slow grinding — checkpoint 1 saved
Epoch  60:  0.7393   plateau breaking — checkpoint 2 saved
Epoch  80:  0.7152   best-model tracking activated — first best recorded
Epoch 100:  0.7261   still hovering near first best
Epoch 126:  0.7004   MA5 best = 0.7103 — breakthrough begins
Epoch 127:  0.7055   MA5 best = 0.7050 — consecutive improvement
Epoch 134:  0.6672   MA5 best = 0.6937 — biggest single jump
Epoch 178:  0.6947   MA5 best = 0.6885 — improvement after 44-epoch stall
Epoch 240:  0.7003   MA5 best = 0.6872 — slow cosine tail grinding
Epoch 271:  0.6666   MA5 best = 0.6850 — late improvement
Epoch 287:  0.6860   MA5 best = 0.6821 ← FINAL BEST → saved to /final
Epoch 290:  0.8671   single-batch spike (hard chunk window) — MA5 smooths it out
Epoch 300:  0.6732   individual batch (MA5 at 0.6975, already past best)
```

**Shape:** Very fast early drop (ep 1–15) → plateau (ep 20–80) → steady multi-stage descent
through epochs 126–134 → grinding with the cosine LR tail through epochs 178–287. The final
best at epoch 287 reflects micro-corrections made at very low LR (~0.00001).

### Saved Checkpoints

| Epoch | Single-batch loss | MA5 | Note |
|-------|------------------|-----|------|
| 30 | 0.7347 | — | scheduled |
| 60 | 0.7399 | — | scheduled |
| 80 | 0.7152 | 0.7152 | first best |
| 90 | 0.7302 | — | scheduled |
| 120 | 0.7215 | — | scheduled |
| 126 | 0.7004 | 0.7103 | best |
| 127 | 0.7055 | 0.7050 | best |
| 134 | 0.6672 | 0.6937 | best — biggest jump |
| 150 | 0.6993 | — | scheduled |
| 178 | 0.6947 | 0.6885 | best |
| 180 | 0.6804 | — | scheduled |
| 210 | 0.6743 | — | scheduled |
| 240 | 0.7003 | 0.6872 | best |
| 270 | 0.7094 | — | scheduled |
| 271 | 0.6666 | 0.6850 | best |
| **287** | **0.6860** | **0.6821** | **BEST — saved to /final** |
| 300 | 0.6732 | 0.6975 | last epoch |

---

## Analysis and Lessons Learned

### Why Afrobeats started lower than Rhumba (1.2419 vs 1.4063)

ACE-Step 1.5 was trained on a large corpus of global music. Nigerian Afrobeats is
widely distributed — it appears on YouTube, streaming platforms, and mainstream datasets.
The base model already had a strong prior for talking drum patterns, Afrobeats bass synth,
synth chord stabs, and West African vocal styles. It was starting from a more informed
position. Congolese Rhumba, being more regionally specific, was further from the base
model's prior — hence the higher starting loss.

### Why the Afrobeats final loss is lower than Rhumba (0.6821 vs 0.7452)

Two reasons work together:

**1. Dataset homogeneity.** All 20 Afrobeats songs share the same format: vocal, 97–115 BPM,
talking drum + Afrobeats bass synth texture, English lyrics, similar production style. The
model only had to learn one consistent distribution. By contrast, the Rhumba dataset mixed
14 short AI vocal songs with 6 very long real instrumentals (up to 501s) that are acoustically
very different — a 501s guitar instrumental and a 68s children's Lingala vocal are both
"Rhumba" but require the model to hold two very different patterns simultaneously.

**2. Western production overlap.** Afrobeats production (synthesizers, 4/4 drum patterns,
bass synths, chord stabs) overlaps significantly with pop and R&B patterns that large music
AI models are trained heavily on. The model had a head start.

### The plateau (epochs 20–80) is a diffusion model constant

Both Rhumba and Afrobeats hit the same wall around epoch 20 and grind for ~60 epochs.
This is not a training failure. Diffusion model loss landscapes have a shallow valley —
the scalar loss metric cannot measure the structural/style learning happening beneath it.
The model is absorbing rhythm, call-and-response patterns, and vocal phrasing during this
phase even though the number barely moves.

### The epoch 290 spike (0.8671) is normal

At epoch 290, a single-batch loss jumped to 0.8671 — the highest value since epoch 16.
This is a chunking artifact: the 60s sliding window landed on a particularly difficult
section of a song (complex transition, unusual harmonic moment, or dense vocal layering).
The MA5 at that point was 0.6957, showing the underlying trend was still fine. The spike
had zero effect on the saved adapter — the best model was already locked at epoch 287.

### 5 steps per epoch — thin signal per pass

20 songs ÷ effective batch 4 = 5 gradient steps per epoch. Each epoch costs ~10 seconds.
300 epochs × 5 steps = 1,500 total optimizer steps — identical to the Rhumba run and the
combined Run 1. The model is making very few updates per pass through the data, which is
why the multi-stage descent (ep 80 → 134 → 178 → 240 → 271 → 287) takes so long. Each
breakthrough requires the right combination of training windows to align.

### `/final` = `/best` = epoch 287

The training log explicitly confirms: `LoRA final = best MA5 (epoch 287, MA5: 0.6821)`.
Both paths are identical. Use either.

---

## Inference

### Settings

```
Base model:   ACE-Step 1.5 SFT
LoRA path:    /mnt/output/lora_afrobeats/best   (or /final — identical)
LoRA scale:   1.0
Steps:        50
Shift:        1.0
CFG scale:    7.0
```

### Test Prompts

**Upbeat educational — talking drum and group vocals:**
```
afrobeats_bina, Nigerian Afrobeats, talking drum, shaker rhythm, Afrobeats bass synth,
synth chord stabs, Nigerian children's voices, West African vocal style, call-and-response,
upbeat and energetic, Nigerian children's ensemble, 104 BPM, C major
```

**Soft lullaby — gentle texture:**
```
afrobeats_bina, Nigerian Afrobeats, soft talking drum, gentle shaker, soothing melody,
Nigerian child voice, West African accent, bedtime song, soft and gentle, slow tempo,
101 BPM, Bb major
```

**Nigerian Pidgin — street energy:**
```
afrobeats_bina, Nigerian Afrobeats, talking drum, driving percussion, guitar rhythm,
Nigerian Pidgin English, Nigerian children's vocals, West African vocal style, confident
and empowering, upbeat, 115 BPM, Bb major
```

**Multilingual — Yoruba / Igbo / Hausa counting or greetings:**
```
afrobeats_bina, Nigerian Afrobeats, talking drum, shaker rhythm, Afrobeats bass synth,
multilingual Yoruba Igbo Hausa, Nigerian children's group vocals, West African voices,
educational, call-and-response, clear and rhythmic, 110 BPM, Ab major
```

**With lyrics — structure markers:**
```
[Verse 1]
Wash your hands before you eat
Keep your body clean and neat

[Chorus]
Clean and healthy, strong and bright
Afrobeats children, doing right

[Bridge]
Ade, Chisom, Akpan too
We all know what we must do
```

### LoRA Scale Tuning Guide

| Scale | Effect |
|-------|--------|
| 0.7 | Subtle Afrobeats coloring — closer to base ACE-Step |
| 1.0 | Recommended starting point |
| 1.2 | Stronger Nigerian character, more talking drum presence |
| 1.5 | Maximum style pull — risk of vocal artifacts if pushed too far |

### Gradio (testing on Modal)

```bash
modal serve binamodels_afrobeats_modal.py
```

### Download Adapter Locally

```bash
modal volume get binamodels-lora-output /lora_afrobeats ./lora_afrobeats_local
```

The adapter directory contains:
```
lora_afrobeats_local/
  final/
    adapter_config.json           — LoRA configuration
    adapter_model.safetensors     — weights (78.1 MiB)
```

---

## Comparison: Afrobeats vs Rhumba LoRA

| Metric | Rhumba | Afrobeats |
|--------|--------|-----------|
| Start loss | 1.4063 | 1.2419 |
| Best MA5 loss | 0.7452 (ep 272) | **0.6821 (ep 287)** |
| Final ep 300 loss | 0.7199 | 0.6732 |
| Total time | 53m 52s | 52m 28s |
| Adapter size | 78.1 MiB | 78.1 MiB |
| Real songs type | 6 Instrumental (181–501s) | 6 Vocal (127–193s) |
| BPM spread | 53–163 BPM (wide) | 97–115 BPM (tight) |
| Dataset homogeneity | Mixed (vocal + long instr.) | Consistent (all vocal) |

The Afrobeats LoRA learned more deeply than Rhumba by every metric. Lower loss does
not necessarily mean better-sounding audio — but it does mean the model has a stronger,
more consistent grip on the style. Expect the Afrobeats trigger tag to respond more
predictably to prompts than the Rhumba tag.

---

## What to Try Next

**If talking drum sounds weak:**
Add `"heavy talking drum"` or `"prominent talking drum, Nigerian percussion"` — the model
responds strongly to percussion descriptors because all 20 training songs feature the talking
drum prominently.

**If vocals don't sound Nigerian enough:**
Strengthen the ethnic anchor: `"Nigerian children's voices, Yoruba vocal inflection, West
African accent, Nigerian English"`. The Numbers.wav and You_Go.wav training data give the
model a strong Nigerian Pidgin and multilingual signal.

**If the output sounds too generic / Western pop:**
The Afrobeats model has high overlap with Western pop production. Counter this by being
more specific: add `"talking drum lead, no trap drums, no 808, African synth stabs"` to
explicitly distance the prompt from Western interpretations.

**If you want call-and-response structure:**
The training data is full of call-and-response patterns. Use `"call-and-response vocals,
children's group chorus, leader and response"` — this is one of the strongest signals in
the dataset.

**Resume from best checkpoint if needed:**
```bash
modal run binamodels_afrobeats_modal.py::train \
  --resume-from /mnt/output/lora_afrobeats/checkpoints/epoch_287
```

---

## Files

```
binamodels_afrobeats_modal.py        — Training script for this LoRA
Binadataset/dataset_afrobeats.json   — 20-song Afrobeats dataset
AFROBEATS_LORA.md                    — This file
```

Modal volume paths:
```
binamodels-dataset     /tensors_afrobeats/         — preprocessed tensors (20 songs)
binamodels-lora-output /lora_afrobeats/final        — best adapter (epoch 287)
binamodels-lora-output /lora_afrobeats/best         — same as /final
binamodels-lora-output /lora_afrobeats/logs/        — TensorBoard logs
binamodels-lora-output /lora_afrobeats/checkpoints/ — all epoch checkpoints
```
