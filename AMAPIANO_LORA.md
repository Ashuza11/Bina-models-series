# BinaModels — Amapiano LoRA

Fine-tuned LoRA adapter for generating Amapiano children's educational music
using ACE-Step 1.5 SFT as the base model.

---

## Adapter

| Field | Value |
|-------|-------|
| Base model | ACE-Step 1.5 SFT |
| Adapter type | LoRA |
| Adapter size | 78.1 MiB |
| Saved path (Modal) | `/mnt/output/lora_amapiano/final` |
| Trigger tag | `amapiano_bina` |
| Trained by | BinaModels / albinomwigiri |
| Training date | 2026-03-31 |

---

## Dataset

| Field | Value |
|-------|-------|
| Genre | Amapiano |
| Total songs | 20 |
| AI-generated (with lyrics, vocal) | 14 |
| Real recordings (instrumental) | 6 |
| BPM range | 102 – 114 (average: 111) |
| Max audio duration | 280s (suimm_amapiano_vibez.wav ~263s) |

### Songs

#### AI-generated (14 songs with lyrics)

| File | Topic | BPM | Key |
|------|-------|-----|-----|
| ayosABCjam.wav | Alphabet learning | 110 | C minor |
| efesweathersong.wav | Weather and nature | 109 | B major |
| familycercle.wav | African family and heritage | 105 | Eb major |
| fruits.wav | Fruit and nutrition | 110 | B major |
| kofiscountingstep.wav | Counting and numbers | 108 | C major |
| kwamesvillagebus.wav | Transport | 114 | C# minor |
| mannerspleasethankyou.wav | Manners and social skills | 110 | Bb minor |
| morningroutine.wav | Morning routine | 111 | F major |
| temisdancingbody.wav | Body movement and dance | 112 | F# minor |
| zolassafarifriends.wav | Nature and safari | 109 | C major |
| African_Instruments.wav | African musical instruments | 113 | B minor |
| Opposites_Song.wav | Opposites and vocabulary | 112 | Bb minor |
| Playground_Friends.wav | Friendship and sharing | 112 | Eb minor |
| Seasons_of_Africa.wav | African seasons | 112 | Bb minor |

#### Real recordings (6 instrumentals)

| File | Character | BPM | Key |
|------|-----------|-----|-----|
| artbybigvee_egytian_amapiano.wav | Egyptian-influenced, atmospheric | 113 | Eb minor |
| bertosystem_amapiano_song.wav | Bright piano stabs, club-ready | 114 | C minor |
| mixxmaster_tab_forca_do_tambor__instrumental_amapiano.wav | Brazilian-influenced, heavy log drums | 113 | F# minor |
| oibeats_soft_amapiano_beat.wav | Soft, chill, warm pads | 102 | B major |
| scoviniebeatz_poco_na_poco_scoviniebeatz.wav | Rolling piano melody, progressive | 112 | C# minor |
| suimm_amapiano_vibez.wav | Vibrant, uplifting, danceable | 113 | C major |

> **Note:** Unlike Afrobeats (all vocal) and Rhumba (long instrumentals), the Amapiano dataset
> is a clean split: 14 short AI vocal songs + 6 pure instrumental real recordings. The BPM
> cluster (102–114) is the tightest of all three genres, giving the model a very consistent
> rhythmic signal. Real instrumentals provide authentic log drum timbre and sub-bass groove
> that the AI songs cannot replicate.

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
| Max audio duration | 280s |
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
| Total training time | **38m 06s** |
| Starting loss (epoch 1) | 1.3412 |
| Final loss (epoch 300) | 0.6524 (single batch) |
| **Best MA5 loss** | **0.6570 at epoch 178** |
| Best single-batch loss | 0.5415 (epoch 228) |
| Peak VRAM | 4.9 GiB / 24 GiB (20%) |
| Trainable parameters | 40,894,464 (1.68% of 2.43B total) |
| Estimated cost | ~$0.52 (preprocess + train) |

> **Summary display bug:** The training summary printed mid-run shows `Loss: 1.3412 -> 0.7263`
> and `Epochs: 0 / 300`. Both are Side-Step display bugs caused by Modal log interleaving —
> all 300 epochs ran correctly. The authoritative final line at the bottom of the log confirms:
> `LoRA final = best MA5 (epoch 178, MA5: 0.6570)`. The adapter is valid.

### Loss Curve — 4 Phases

```
Epoch   1:  1.3412   fast start — log drum kick, piano chords absorbed
Epoch  10:  0.9568   rapid early gains slowing down
Epoch  20:  0.7756   most obvious patterns learned
Epoch  30:  0.7070   PLATEAU — same wall as all genres — checkpoint saved
Epoch  60:  0.7184   plateau grinding — checkpoint saved
Epoch  80:  0.6908   best-model tracking activated — first best recorded
Epoch 109:  0.6770   MA5 best = 0.6895 — first improvement after plateau
Epoch 127:  0.6603   MA5 best = 0.6836 — multi-step descent begins
Epoch 134:  0.6467   MA5 best = 0.6779 — biggest single-epoch drop
Epoch 136:  0.6580   MA5 best = 0.6768 — consecutive improvement
Epoch 177:  0.6228   MA5 best = 0.6598 — late breakthrough
Epoch 178:  0.6872   MA5 best = 0.6570  ← FINAL BEST → saved to /final
Epoch 228:  0.5415   lowest single-batch loss — but MA5 (0.6810) already past best
Epoch 300:  0.6524   final epoch (MA5 at 0.6772, already past best)
```

**Shape:** Very fast early drop (ep 1–20) → long plateau (ep 20–80) → multi-stage descent
with 5 successive best saves between ep 80–178 → MA5 plateau for remaining 122 epochs,
though individual batches continued reaching low values (down to 0.5415 at ep 228). The
model found its stable optimum at epoch 178.

### Best Model Saves (chronological)

| Epoch | Single-batch loss | MA5 | Note |
|-------|------------------|-----|------|
| 80 | 0.6908 | 0.6908 | best-model tracking activated, first best |
| 109 | 0.6770 | 0.6895 | new best |
| 127 | 0.6603 | 0.6836 | new best |
| 134 | 0.6467 | 0.6779 | new best — biggest jump |
| 136 | 0.6580 | 0.6768 | new best |
| 177 | 0.6228 | 0.6598 | new best |
| **178** | **0.6872** | **0.6570** | **BEST — saved to /final** |

### Saved Checkpoints

| Epoch | Single-batch loss | Note |
|-------|------------------|------|
| 30 | 0.7070 | scheduled |
| 60 | 0.7184 | scheduled |
| 90 | 0.7102 | scheduled |
| 120 | 0.6967 | scheduled |
| 150 | 0.6805 | scheduled |
| 180 | 0.6657 | scheduled |
| 210 | 0.6509 | scheduled |
| 240 | 0.6903 | scheduled |
| 270 | 0.6790 | scheduled |
| 300 | 0.6524 | scheduled (last) |

---

## Analysis and Lessons Learned

### Why Amapiano started higher than Afrobeats (1.3412 vs 1.2419)

Amapiano is a relatively recent South African genre (emerged ~2019) and is less globally
distributed than Nigerian Afrobeats, which is heavily represented on international streaming
platforms and likely more present in ACE-Step's training data. The base model had a weaker
prior for log drum patterns and Amapiano piano chord voicings, so it started from a less
informed position — hence the higher initial loss than Afrobeats (though lower than Rhumba's
1.4063, which is even more regionally specific).

### Why Amapiano reached its best at epoch 178 — much earlier than Afrobeats (ep 287)

The BPM cluster (102–114, avg 111) is the tightest of all three genres. Every song in the
dataset shares the same fundamental rhythmic signature: log drum kick, piano chords, sub-bass
groove. The model only had to lock onto one consistent distribution rather than navigate
acoustic diversity. Compare with Afrobeats (97–115 BPM, still tight) which needed 287 epochs
to converge — the Amapiano signal was cleaner and the model saturated it earlier.

This also means the 122 epochs after ep 178 were largely wasted compute. In a future run,
stopping at epoch 200 would likely yield the same adapter.

### Why Amapiano has the lowest final loss of all three genres (0.6570 vs 0.6821 vs 0.7452)

Three factors:
1. **Tight BPM spread** — all songs cluster at 111 BPM. The model doesn't have to hold
   multiple rhythmic templates simultaneously.
2. **Clean style split** — 14 vocal + 6 instrumental with consistent production. The log
   drum character in the real instrumentals reinforces the same kick pattern heard in all
   14 AI songs.
3. **Strong production signature** — the log drum + piano chord + sub-bass triangle is
   acoustically distinctive and repeatable. Once the model learns it, it can predict it
   reliably across all 20 songs.

### Why the training was 14 minutes faster than the other genres

Total time was 38m 06s vs 52m 28s (Afrobeats) and 53m 52s (Rhumba). All three runs used
the same 20 songs, same GPU, same batch settings. The difference is `MAX_DURATION`: this
run capped audio at 280s (longest song ~263s), while Rhumba used 420s. Shorter max duration
= smaller tensors per sample = faster epoch. Each of the 1,500 steps processed less data.

### The plateau (epochs 20–80) is consistent across all genres

All three LoRAs hit the same wall around epoch 20 and grind for ~60 epochs before best-model
tracking begins to capture improvement. This is a diffusion model constant — the scalar loss
metric cannot reflect the structural learning happening inside the model during this phase
(rhythm internalization, chord progression association, timbral mapping). It is not stalling.

### The post-178 single-batch lows (0.5415 at ep 228) do not translate to better MA5

After epoch 178, individual batches continued reaching very low values — the lowest being
0.5415 at epoch 228, which is the lowest single-batch loss in the entire run. However, the
5-epoch moving average never beat 0.6570 again. This is because the cosine LR scheduler
was close to floor by epoch 178, making micro-updates that could not sustain improvement
across consecutive epochs. Low single-batch loss without MA5 improvement means the model
is fitting individual chunks well but not generalizing more broadly. The ep 178 adapter
is the correct choice.

### `/final` = `/best` = epoch 178

The training log explicitly confirms: `LoRA final = best MA5 (epoch 178, MA5: 0.6570)`.
Both paths are identical. Use either.

---

## Inference

### Settings

```
Base model:   ACE-Step 1.5 SFT
LoRA path:    /mnt/output/lora_amapiano/best   (or /final — identical)
LoRA scale:   1.0
Steps:        50
Shift:        1.0
CFG scale:    7.0
```

### Test Prompts

**Upbeat educational — log drum and piano chords:**
```
amapiano_bina, Amapiano, log drum, piano chords, sub-bass, African child solo, children's
choir, educational, call-and-response, upbeat and energetic, 112 BPM, C major
```

**Chill instrumental feel:**
```
amapiano_bina, Amapiano, soft log drums, gentle melodic piano, warm pad chords,
smooth and laid-back groove, relaxed and airy, 102 BPM, B major
```

**High-energy dance:**
```
amapiano_bina, Amapiano, heavy log drums, driving piano bassline, deep sub-bass,
high energy, danceable, African child voice, loud group chorus, body movement theme,
114 BPM, C minor
```

**Nature and Africa theme:**
```
amapiano_bina, Amapiano, log drum groove, piano bassline, African child solo,
children's choir, nature and safari, adventurous and curious mood, 109 BPM, C major
```

**With lyrics — structure markers:**
```
[Verse 1]
A is for Ant, B is for Ball
Come and learn with me, stand up tall

[Chorus]
Log drum jumping, piano chords sing
Learning all the things that letters bring

[Verse 2]
C is for Cat and D is for Drum
Amapiano makes the classroom fun
```

### LoRA Scale Tuning Guide

| Scale | Effect |
|-------|--------|
| 0.7 | Subtle Amapiano coloring — closer to base ACE-Step |
| 1.0 | Recommended starting point |
| 1.2 | Stronger log drum presence, more pronounced piano chords |
| 1.5 | Maximum style pull — may over-saturate the log drum kick |

### Gradio (testing on Modal)

```bash
modal serve binamodels_amapiano_modal.py
```

### Download Adapter Locally

```bash
modal volume get binamodels-lora-output /lora_amapiano ./lora_amapiano_local
```

The adapter directory contains:
```
lora_amapiano_local/
  final/
    adapter_config.json           — LoRA configuration
    adapter_model.safetensors     — weights (78.1 MiB)
```

---

## Comparison: All Three LoRAs

| Metric | Rhumba | Afrobeats | Amapiano |
|--------|--------|-----------|----------|
| Start loss | 1.4063 | 1.2419 | 1.3412 |
| Best MA5 loss | 0.7452 (ep 272) | 0.6821 (ep 287) | **0.6570 (ep 178)** |
| Final ep 300 loss | 0.7199 | 0.6732 | **0.6524** |
| Best single-batch loss | — | 0.6077 (ep 244) | **0.5415 (ep 228)** |
| Total training time | 53m 52s | 52m 28s | **38m 06s** |
| Best epoch reached | 272 | 287 | **178** |
| Adapter size | 78.1 MiB | 78.1 MiB | 78.1 MiB |
| Real songs type | 6 Instrumental (long, up to 501s) | 6 Vocal (127–193s) | 6 Instrumental (tight BPM) |
| BPM spread | 53–163 BPM (very wide) | 97–115 BPM (tight) | **102–114 BPM (tightest)** |

Amapiano wins on every loss metric across all three genres. The tightest BPM spread and
most consistent production signature allowed the model to converge faster and more deeply
than either Afrobeats or Rhumba.

---

## What to Try Next

**If the log drum sounds weak:**
Add `"heavy log drum kick, prominent log drum, punchy Amapiano percussion"` — the 6 real
instrumental songs give the model a strong log drum prior. It responds well to explicit
percussion emphasis.

**If the piano chords sound generic:**
Be more specific: `"Amapiano piano voicing, jazzy chords, right-hand melody, left-hand
bass walk"`. The training songs have a variety of piano styles from jazz-influenced to
bright stabs.

**If the output lacks the sub-bass groove:**
Add `"deep sub-bass, bass line groove, rolling bass, Amapiano bass"` explicitly. The sub-bass
is a core Amapiano element present across all 20 songs.

**If vocals don't sound African:**
Strengthen with `"African child voice, South African vocal style, African children's
ensemble"`. The 14 AI vocal songs all use African child vocal characters.

**If you want to try beating the ep 178 best:**
Resume from epoch 178 with a lower LR (5e-5) for another 50–100 epochs:
```bash
modal run binamodels_amapiano_modal.py::train \
  --resume-from /mnt/output/lora_amapiano/best
```
Given the MA5 flatline after ep 178, this may not improve quality further — but worth
testing if you want to squeeze more out of the dataset.

---

## Files

```
binamodels_amapiano_modal.py         — Training script for this LoRA
Binadataset/dataset_amapiano.json    — 20-song Amapiano dataset
AMAPIANO_LORA.md                     — This file
```

Modal volume paths:
```
binamodels-dataset     /tensors_amapiano/          — preprocessed tensors (20 songs)
binamodels-lora-output /lora_amapiano/final         — best adapter (epoch 178)
binamodels-lora-output /lora_amapiano/best          — same as /final
binamodels-lora-output /lora_amapiano/logs/         — TensorBoard logs
binamodels-lora-output /lora_amapiano/checkpoints/  — all epoch checkpoints
```
