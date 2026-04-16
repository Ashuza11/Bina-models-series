# BinaModels — Congolese Rhumba LoRA

Fine-tuned LoRA adapter for generating Congolese Rhumba children's educational music
using ACE-Step 1.5 SFT as the base model.

---

## Adapter

| Field | Value |
|-------|-------|
| Base model | ACE-Step 1.5 SFT |
| Adapter type | LoRA |
| Adapter size | 78.1 MiB |
| Saved path (Modal) | `/mnt/output/lora_rhumba/final` |
| Trigger tag | `rhumba_bina` |
| Trained by | BinaModels / albinomwigiri |
| Training date | 2026-03-25 |

---

## Dataset

| Field | Value |
|-------|-------|
| Genre | Congolese Rhumba |
| Total songs | 20 |
| AI-generated (with lyrics) | 14 |
| Real recordings (instrumental) | 6 |
| Languages | Lingala, French, English |
| Duration range | 68s – 501s |
| Normalization | -14 LUFS (LUFS normalization applied) |

### Songs

#### AI-generated (14 songs with lyrics)

| File | Topic | BPM | Key |
|------|-------|-----|-----|
| Benedictes_Market_Day.wav | Market / shopping | — | — |
| Bijous_Golden_Sun.wav | Sun / nature | — | — |
| Congo_Children_Games.wav | Traditional Congolese children's games | 112 | G major |
| Congo_Forest_Wildlife.wav | Congo forest wildlife | 118 | C# major |
| Dieudonns_Congo_River_Boat.wav | River / boat journey | — | — |
| Gloires_Fufu_Kitchen.wav | Food / cooking | — | — |
| Juniors_Lingala_Numbers.wav | Counting in Lingala | — | — |
| Lingala_Greetings_Song.wav | Lingala greetings | 100 | C major |
| Lingala_Shapes.wav | Shapes in Lingala | 118 | D major |
| Malembe_Dance1.wav | Dance (slow style) | — | — |
| Malembe_Dance2.wav | Dance (fast style) | — | — |
| Merveilles_Okapi_Dance.wav | Animals / Okapi | — | — |
| Pascalines_Gentle_Heart.wav | Kindness / values | — | — |
| Plamedi_Rain_Umbrella.wav | Weather / rain | — | — |

#### Real recordings (6 instrumentals)

| File | Duration | Notes |
|------|----------|-------|
| Bakake_Instrumental.wav | 338s | Long real Rhumba — high diversity |
| Congolese_Rumba_Beat.wav | 182s | — |
| P176_Rhumba_Instrumental_2023.wav | 501s | Longest song in dataset |
| Rhumba_beat_Instrumental_Zilizopendwa.wav | 413s | — |
| Tu_mas_decu_Instrumental.wav | 291s | — |
| Wendenda_Instrumental.wav | 298s | — |

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA L4 (24 GB VRAM, $0.80/hr) |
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
| Max audio duration | 510s |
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
| Total training time | 53m 52s |
| Starting loss (epoch 1) | 1.4063 |
| Final loss (epoch 300) | 0.7199 (single batch) |
| **Best MA5 loss** | **0.7452 at epoch 272** |
| Best single-batch loss | 0.6366 (epoch 162) |
| Peak VRAM | 4.9 GiB / 24 GiB (20%) |
| Trainable parameters | 40,894,464 (1.68% of 2.43B total) |
| Estimated cost | ~$0.72 (preprocess + train) |

### Loss Curve

```
Epoch   1:  1.4063   rapid learning — rhythm and guitar texture absorbed
Epoch  10:  1.0787   fast gains slowing down
Epoch  15:  0.8947   most easy patterns learned
Epoch  20:  0.8590   plateau begins
Epoch  30:  0.8092   slow grinding — checkpoint 1 saved
Epoch  60:  0.7860   plateau breaking — checkpoint 2 saved
Epoch  80:  0.7707   best-model tracking activated — first best
Epoch 100:  0.7797   MA5 best = 0.7682
Epoch 127:  0.7527   MA5 best = 0.7634
Epoch 134:  0.7342   MA5 best = 0.7561
Epoch 161:  0.7376   MA5 best = 0.7519
Epoch 178:  0.7563   MA5 best = 0.7475 ← held for 94 epochs
Epoch 272:  0.7595   MA5 best = 0.7452 ← FINAL BEST → saved to /final
Epoch 300:  0.7199   individual batch low (MA5 already past best)
```

**Shape:** Sharp drop (ep 1–15) → plateau (ep 20–80) → slow steady descent with
brief breakthroughs at epochs 100, 127, 134, 161, 178, and finally 272.
The final best at epoch 272 reflects the cosine LR tail making micro-corrections
at very low learning rate (~0.00001).

### Saved Checkpoints

| Epoch | Single-batch loss | MA5 | Note |
|-------|------------------|-----|------|
| 30 | 0.8092 | 0.8311 | scheduled |
| 60 | 0.7860 | 0.7906 | scheduled |
| 80 | 0.7707 | 0.7707 | first best |
| 90 | 0.7812 | 0.7912 | scheduled |
| 100 | 0.7797 | 0.7682 | best |
| 120 | 0.7732 | 0.7794 | scheduled |
| 127 | 0.7527 | 0.7634 | best |
| 134 | 0.7342 | 0.7561 | best |
| 150 | 0.7623 | 0.7757 | scheduled |
| 161 | 0.7376 | 0.7519 | best |
| 177 | 0.7289 | 0.7495 | best |
| 178 | 0.7563 | 0.7475 | best |
| 180 | 0.7434 | 0.7466 | scheduled |
| 210 | 0.7423 | 0.7504 | scheduled |
| 240 | 0.7660 | 0.7479 | scheduled |
| 270 | 0.7584 | 0.7519 | scheduled |
| **272** | **0.7595** | **0.7452** | **BEST — saved to /final** |
| 300 | 0.7199 | 0.7533 | last epoch |

---

## Observations and Lessons Learned

**The plateau at epochs 20–80 is a dataset characteristic, not a training bug.**
Even with a single genre (no cross-genre interference), the loss hits a wall around
0.83–0.78 for ~60 epochs. This is how diffusion model loss landscapes work — the model
needs many optimizer steps to find the gradient direction that breaks through.

**Real instrumentals create variance within the genre.**
The 6 real Rhumba recordings (182–501s) are acoustically very different from the
14 AI vocal songs. A 501s guitar instrumental and a 68s children's Lingala song are
both "Rhumba" but have different spectral profiles. This within-genre variance is
why the loss floor (0.7452) is higher than expected for a single-genre run.

**Rank 32 produces a lighter adapter than rank 64.**
78.1 MiB vs 156.1 MiB for the combined LoRA. Half the size, half the trainable
parameters (40.8M vs 81.7M), and slightly less VRAM at inference. Better for
serving in a production app.

**5 steps per epoch is very low.**
20 songs ÷ effective batch 4 = 5 gradient steps per epoch. Each epoch takes ~10s.
300 epochs = 1,500 total steps. This is the same total step count as Run 1 (combined,
100 epochs × 15 steps). More epochs with fewer songs per epoch means more passes
over the data, but the per-epoch signal is thin.

**"Epochs: 0 / 300" in the summary is a Side-Step display bug.** All 300 epochs
ran correctly. The adapter is saved and valid.

**`/final` = `/best` = epoch 272.** The training summary explicitly states:
"LoRA final = best MA5 (epoch 272, MA5: 0.7452)". Both paths point to the same weights.

---

## Inference

### Settings

```
Base model:   ACE-Step 1.5 SFT
LoRA path:    /mnt/output/lora_rhumba/best   (or /final — identical)
LoRA scale:   1.0
Steps:        50
Shift:        1.0
CFG scale:    7.0
```

### Test prompts

**Instrumental (genre texture test — no lyrics):**
```
rhumba_bina, Congolese Rhumba, Congolese sebene guitar, bass, conga,
clave rhythm, warm, groove, relaxed, 95 BPM, G major
```

**With African children's voices:**
```
rhumba_bina, Congolese Rhumba, Congolese sebene guitar, bass, conga,
African children's voices, educational, joyful, warm, 95 BPM, G major
```

**With Lingala lyrics (add in the lyrics field):**
```
[Verse 1]
Mbote bana, tosali naino
Biso na bino, tokosangana

[Chorus]
Elengi ya Congo, elengi ya biso
Tokobina, tokosepela

[Sebene]
(sebene guitar section)
```

### LoRA scale tuning guide

| Scale | Effect |
|-------|--------|
| 0.7 | Subtle Rhumba coloring — closer to base ACE-Step |
| 1.0 | Recommended starting point |
| 1.2 | Stronger Rhumba character, more sebene guitar presence |
| 1.5 | Maximum style pull — risk of artifacts if pushed too far |

### Gradio (testing on Modal)

```bash
modal serve binamodels_rhumba_modal.py
```

### Download adapter locally

```bash
modal volume get binamodels-lora-output /lora_rhumba ./lora_rhumba_local
```

The adapter directory contains:
```
lora_rhumba_local/
  final/
    adapter_config.json     — LoRA configuration
    adapter_model.safetensors — weights (78.1 MiB)
```

---

## What to Try Next

**If the instrumental sounds correct but vocals feel weak:**
Lower LoRA scale to 0.8 and add `"African children's voices, solo vocalist"` to the prompt.

**If there is still rhythm disorder:**
The real instrumentals (long, complex groove patterns) may be pulling the rhythm in multiple
directions. Try generating with a BPM constraint: `"95 BPM, 4/4 time signature, steady clave"`.

**If you want more Lingala character:**
Add `"Lingala lyrics, call and response"` to the caption and provide Lingala lyrics in the
lyrics field. The model has seen Lingala from Juniors_Lingala_Numbers, Lingala_Greetings_Song,
and Lingala_Shapes — it has a Lingala signal.

**If results are still unsatisfying — Run 3b options:**

| Option | Change | Expected effect |
|--------|--------|----------------|
| More epochs | Resume from epoch 272 checkpoint, add 200 more | Loss may break through 0.74 floor |
| Separate AI-only LoRA | Train on 14 AI vocal songs only | Stronger vocal/lyric structure, less instrumental noise |
| Rank 64 | Re-run with rank 64 | More capacity — may capture fine sebene guitar detail better |
| Higher LR | Try `2e-4` | Faster escape from plateau |

**Resume from best checkpoint:**
```bash
modal run binamodels_rhumba_modal.py::train \
  --resume-from /mnt/output/lora_rhumba/checkpoints/epoch_272
```

---

## Files

```
binamodels_rhumba_modal.py           — Training script for this LoRA
Binadataset/dataset_rhumba.json      — 20-song Rhumba dataset (genre split)
RHUMBA_LORA.md                       — This file
```

Modal volume paths:
```
binamodels-dataset   /tensors_rhumba/        — preprocessed tensors (20 songs)
binamodels-lora-output /lora_rhumba/final    — best adapter (epoch 272)
binamodels-lora-output /lora_rhumba/best     — same as /final
binamodels-lora-output /lora_rhumba/logs/    — TensorBoard logs
```
