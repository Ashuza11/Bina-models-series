# BinaModels — ACE-Step 1.5 Fine-Tuning on African Children's Music

Fine-tuning [ACE-Step V1.5](https://github.com/ace-step/ACE-Step) with LoRA on a curated dataset of African children's educational music across three genres: **Afrobeats**, **Amapiano**, and **Congolese Rhumba**.

---

## Project Overview

**Goal:** Teach ACE-Step to generate African children's educational songs that are culturally authentic, pedagogically structured, and stylistically consistent across three major African music genres.

**Trigger tag used at inference:** `binamodels_african_children`

**Base model variant:** `sft` (ACE-Step 1.5 SFT — highest quality, 50-step inference, shift=1.0)

**Trainer:** [Side-Step](https://github.com/koda-dernet/Side-Step) — CLI-first LoRA trainer for ACE-Step

**Compute:** Modal.com — L4 GPU (24 GB VRAM, $0.80/hr), persistent volumes

---

## Dataset (v3)

### Location

```
Binadataset/
├── AI-generated_songs/
│   ├── Afrobeats/          14 songs with lyrics
│   ├── Amapiano/           14 songs with lyrics
│   └── Rhumbadrc/          14 songs with lyrics
├── Real_songs/
│   ├── Afrobeats/          6 songs with lyrics
│   ├── Amapiano/           6 instrumental songs
│   └── Rhumba/             6 instrumental songs
├── dataset.json            60 samples — full dataset (v3)
└── dataset_ai_only.json    27 samples — AI-only subset (v1, kept for reference)
```

### Summary Statistics

| | Afrobeats | Amapiano | Congolese Rhumba | Total |
|---|---|---|---|---|
| AI-generated (with lyrics) | 14 | 14 | 14 | **42** |
| Real recordings | 6 (lyrics) | 6 (instrumental) | 6 (instrumental) | **18** |
| **Total** | **20** | **20** | **20** | **60** |

- **Duration range:** 63s – 501s (avg ~130s)
- **Instrumental tracks:** 12 (all Real_songs Amapiano + Rhumba)
- **Tracks with lyrics:** 48
- **Languages:** English, Lingala, Swahili, Zulu, Amharic, Yoruba, Igbo, Ibibio, Hausa, Nigerian Pidgin

### Per-Song Inventory

#### Afrobeats (20 songs)

| File | Duration | Source | Topic |
|------|----------|--------|-------|
| calls.wav | 70s | AI | Obedience / call-and-response |
| Clean_Hands_Song.wav | 96s | AI | Hygiene — handwashing, brushing teeth |
| colours.wav | 105s | AI | Color learning |
| Community_Helpers.wav | 74s | AI | Community helpers (doctor, teacher, farmer) |
| Days_with_Toma.wav | 106s | AI | Days of the week |
| Feelings_with_Ayo.wav | 99s | AI | Emotions and feelings |
| Healthy_Foods_Dance.wav | 76s | AI | Healthy eating / food groups |
| Hello_Africa.wav | 89s | AI | African greetings (Swahili, Zulu, Amharic, Yoruba) |
| pray.wav | 87s | AI | Morning and bedtime prayer |
| read.wav | 69s | AI | Literacy / reading |
| Seven_Continents_Dance.wav | 108s | AI | Geography / seven continents |
| Shapes_with_Glo.wav | 105s | AI | Shapes (circle, square, triangle, star) |
| singalong.wav | 75s | AI | Obedience / group singing |
| sleep.wav | 115s | AI | Bedtime lullaby |
| Birthday.wav | 193s | Real | Birthday / twelve months |
| Hippopo.wav | 134s | Real | Hippo spelling chant |
| Numbers.wav | 168s | Real | Counting 1–10 multilingual |
| Parts_of_my_body.wav | 128s | Real | Body parts / movement |
| Rain_Rain.wav | 131s | Real | Weather / rain nursery rhyme |
| You Go.wav | 127s | Real | Moral values / Nigerian Pidgin |

#### Amapiano (20 songs)

| File | Duration | Source | Topic |
|------|----------|--------|-------|
| African_Instruments.wav | 155s | AI | African musical instruments (drum, mbira, kora, balafon) |
| ayosABCjam.wav | 66s | AI | Alphabet |
| efesweathersong.wav | 125s | AI | Weather |
| familycercle.wav | 85s | AI | Family and heritage |
| fruits.wav | 160s | AI | Fruits |
| kofiscountingstep.wav | 63s | AI | Counting / numbers |
| kwamesvillagebus.wav | 61s | AI | Transport / bus |
| mannerspleasethankyou.wav | 165s | AI | Manners / etiquette |
| morningroutine.wav | 168s | AI | Morning routine |
| Opposites_Song.wav | 138s | AI | Opposites (big/small, fast/slow, hot/cold) |
| Playground_Friends.wav | 165s | AI | Friendship and sharing |
| Seasons_of_Africa.wav | 124s | AI | African seasons (dry, rainy, harvest) |
| temisdancingbody.wav | 146s | AI | Body parts / dancing |
| zolassafarifriends.wav | 120s | AI | Safari / animals |
| artbybigvee_egytian_amapiano.wav | 195s | Real | Instrumental |
| bertosystem_amapiano_song.wav | 254s | Real | Instrumental |
| mixxmaster_tab_forca_do_tambor__instrumental_amapiano.wav | 187s | Real | Instrumental |
| oibeats_soft_amapiano_beat.wav | 174s | Real | Instrumental |
| scoviniebeatz_poco_na_poco_scoviniebeatz.wav | 249s | Real | Instrumental |
| suimm_amapiano_vibez.wav | 263s | Real | Instrumental |

#### Congolese Rhumba (20 songs)

| File | Duration | Source | Topic |
|------|----------|--------|-------|
| Benedictes_Market_Day.wav | 89s | AI | Market / shopping |
| Bijous_Golden_Sun.wav | 109s | AI | Sun / nature |
| Congo_Children_Games.wav | 102s | AI | Traditional Congolese children's games |
| Congo_Forest_Wildlife.wav | 135s | AI | Congo forest wildlife (gorilla, elephant, parrot) |
| Dieudonns_Congo_River_Boat.wav | 73s | AI | River / boat journey |
| Gloires_Fufu_Kitchen.wav | 68s | AI | Food / cooking |
| Juniors_Lingala_Numbers.wav | 85s | AI | Counting in Lingala |
| Lingala_Greetings_Song.wav | 105s | AI | Lingala greetings (mbote, nazali malamu) |
| Lingala_Shapes.wav | 105s | AI | Shapes in Lingala (mviringo, carre) |
| Malembe_Dance1.wav | 119s | AI | Dance (slow style) |
| Malembe_Dance2.wav | 139s | AI | Dance (fast style) |
| Merveilles_Okapi_Dance.wav | 133s | AI | Animals / Okapi |
| Pascalines_Gentle_Heart.wav | 78s | AI | Kindness / values |
| Plamedi_Rain_Umbrella.wav | 71s | AI | Weather / rain |
| Bakake_Instrumental.wav | 338s | Real | Instrumental |
| Congolese_Rumba_Beat.wav | 182s | Real | Instrumental |
| P176_Rhumba_Instrumental_2023.wav | 501s | Real | Instrumental |
| Rhumba_beat_Instrumental_ana_Rhumba-beat_Zilizopendwa.wav | 413s | Real | Instrumental |
| Tu_mas_decu_Instrumental.wav | 291s | Real | Instrumental |
| Wendenda_Instrumental.wav | 298s | Real | Instrumental |

### File Format

Each song consists of three files:

```
songname.wav           — audio (16-bit, 44.1 kHz mono or stereo)
songname.lyrics.txt    — lyrics with [Section] brackets
songname_bpm.csv       — BPM, key, and Camelot notation
```

**Lyrics format:**
```
[Intro]
...

[Verse 1]
...

[Chorus]
...
```
Instrumentals use `[Instrumental]` as the entire lyrics file content.

New Rhumba AI songs also use `[Call & Response]` and `[Sebene]` section markers.

**BPM CSV format:**
```
File,Artist,Title,BPM,Key,Camelot
songname.wav,,,120,C major,8B
```
Note: BPM files are named `songname_bpm.csv` (underscore). The BPM value in `dataset.json` is always sourced from this file — never from hashtags in lyrics.

### dataset.json Schema

```json
{
  "name": "BinaModels_AfroAmapiano_Rhumba_v3",
  "custom_tag": "binamodels_african_children",
  "tag_position": "end",
  "genre_ratio": 0,
  "samples": [
    {
      "id": "unique-uuid",
      "audio_path": "/absolute/path/to/songname.wav",
      "filename": "songname.wav",
      "caption": "Genre, instrument descriptors, mood, theme, BPM, Key",
      "genre": "Afrobeats",
      "lyrics": "formatted lyrics string",
      "raw_lyrics": "plain lyrics",
      "formatted_lyrics": "lyrics with [Section] markers",
      "bpm": 120,
      "keyscale": "C major",
      "timesignature": "4/4",
      "duration": 95.4,
      "language": "English",
      "is_instrumental": false,
      "custom_tag": null,
      "labeled": true,
      "prompt_override": null
    }
  ]
}
```

**Caption format used:** `Genre, instrument textures, specific sound descriptors, mood/energy, production characteristic, theme/feel, BPM, Key`

---

## Dataset Changelog

### v4 (2026-03-25) — Run 2 caption overhaul

**Root cause of Run 1 genre bleed:** The word "guitar" appeared in both Afrobeats and Rhumba captions, causing the model to mix them. 8 of 14 AI Amapiano songs were missing "log drum" — the genre's defining instrument — so the model had no consistent Amapiano signal.

**45 caption changes across all 60 songs:**

| Genre | Problem | Fix |
|-------|---------|-----|
| Afrobeats (20 songs) | `"highlife guitar stabs"` shared guitar vocabulary with Rhumba | Replaced with `"Afrobeats bass synth, synth chord stabs"` |
| Amapiano (8 AI songs) | Missing `log drum` — the genre's signature instrument | Added `"log drum, piano, sub-bass"` as first instruments |
| Rhumba (17 songs) | `"melodic guitar"` too generic — same word as Afrobeats | Renamed to `"Congolese sebene guitar"` throughout |
| All vocal songs | No voice register descriptor | Added `"African children's voices"` to all non-instrumental songs |

**Audio normalization added:** `--normalize lufs --target-lufs -14.0` added to preprocessing step (reduces loss variance from volume level differences between tracks).

### v3 (2026-03-16)

**Removed (3 songs too short for training — under 40s):**
- `teacher.wav` (34s) — all files deleted
- `rainbow.wav` (39s) — all files deleted
- `Ilovemyparents.wav` (38s) — all files deleted

**Removed from dataset.json (physical file already deleted):**
- `continents.wav` (47s, replaced by Seven_Continents_Dance.wav at 108s)

**Added 16 new AI-generated songs:**

| Song | Genre | Topic | Duration | BPM | Key |
|------|-------|-------|----------|-----|-----|
| Seven_Continents_Dance.wav | Afrobeats | Geography / continents | 108s | 104 | C major |
| Shapes_with_Glo.wav | Afrobeats | Shapes | 105s | 102 | B♭ major |
| Days_with_Toma.wav | Afrobeats | Days of the week | 106s | 100 | D major |
| Feelings_with_Ayo.wav | Afrobeats | Emotions | 99s | 101 | F major |
| Clean_Hands_Song.wav | Afrobeats | Hygiene | 96s | 100 | G major |
| Healthy_Foods_Dance.wav | Afrobeats | Healthy eating | 76s | 103 | C major |
| Hello_Africa.wav | Afrobeats | African greetings / multilingual | 89s | 99 | G major |
| Community_Helpers.wav | Afrobeats | Community helpers | 74s | 100 | C major |
| Seasons_of_Africa.wav | Amapiano | African seasons | 124s | 112 | B♭ minor |
| Opposites_Song.wav | Amapiano | Opposites vocabulary | 138s | 112 | B♭ minor |
| African_Instruments.wav | Amapiano | African musical instruments | 155s | 113 | B minor |
| Playground_Friends.wav | Amapiano | Friendship and sharing | 165s | 112 | E♭ minor |
| Lingala_Shapes.wav | Congolese Rhumba | Shapes in Lingala | 105s | 118 | D major |
| Congo_Children_Games.wav | Congolese Rhumba | Children's games | 102s | 112 | G major |
| Congo_Forest_Wildlife.wav | Congolese Rhumba | Congo forest / wildlife | 135s | 118 | C# major |
| Lingala_Greetings_Song.wav | Congolese Rhumba | Lingala greetings | 105s | 100 | C major |

**Other changes:**
- Renamed dataset folder: `Binadatasettest/` → `Binadataset/`
- Renamed all BPM files: `songname.bpm.csv` → `songname_bpm.csv` (47 files)
- Deleted 16 Zone.Identifier files from staging folder
- Updated `dataset.json` name field to `BinaModels_AfroAmapiano_Rhumba_v3`
- Updated all `audio_path` entries to reflect new folder name
- Updated `binamodels_modal.py` folder references

**No song splitting used.** Official ACE-Step docs recommend raising `--max-duration` instead. All 8 long real songs remain as single entries at `--max-duration 420`.

### v2 (2026-03-14)

- Added 10 AI Rhumbadrc songs
- Fixed all lyrics section headers to `[Section]` bracket format
- Added `[Instrumental]` lyrics files for 12 real instrumental songs
- Fixed Hippopo BPM (0 → 115, D major)
- Fixed 3 Rhumba BPM CSVs (.mp3 → .wav reference)
- Deleted 34 Zone.Identifier files

### v1 (initial)

- 45 samples: 27 AI-generated + 18 real recordings
- Genres: Afrobeats, Amapiano, Congolese Rhumba

---

## Training Setup

### Infrastructure

| Component | Choice | Reason |
|-----------|--------|--------|
| Compute | Modal.com (Team plan) | Persistent volumes — no re-downloading weights each session |
| GPU | L4 (24 GB VRAM, $0.80/hr) | Flash Attention 2, handles rank 64 + adamw8bit comfortably |
| Trainer | Side-Step | CLI-first, no Gradio UI, fixed timestep mode recommended |
| Base model | ACE-Step 1.5 SFT | Highest quality variant, 50-step inference, shift=1.0 |

### Training Parameters

```python
MODEL_VARIANT  = "sft"
LORA_RANK      = 64          # recommended default
LEARNING_RATE  = 1e-4
EPOCHS         = 100         # Side-Step: 50–100 epochs for 50+ songs
BATCH_SIZE     = 1
GRAD_ACCUM     = 4           # effective batch size = 4
OPTIMIZER      = "adamw8bit" # saves ~30% VRAM vs adamw
SAVE_EVERY     = 20          # checkpoint every 20 epochs
SAVE_BEST_AFTER = 30         # start best-model tracking after epoch 30
MAX_DURATION   = 510         # seconds — covers all songs including P176 (501s)
--timestep-mode continuous   # logit-normal sampling for SFT/base model
--cfg-ratio 0.15             # CFG dropout matching SFT pre-training
--offload-encoder            # saves ~3 GB VRAM
--gradient-checkpointing     # saves ~40% activation VRAM
```

> **Epoch note:** Side-Step official docs table: 50+ songs → 50–100 epochs. The ACE-Step 1.5 official tutorial suggests 500–800 epochs for 10–20 songs, which would be too aggressive for 60 songs. Start at 100 epochs and evaluate loss curve before extending.

### Modal Volumes

| Volume | Contents | Notes |
|--------|----------|-------|
| `binamodels-model-weights` | ACE-Step 1.5 weights (~8 GB) | Downloaded once, persistent |
| `binamodels-dataset` | WAVs + preprocessed tensors | Preprocessed once per dataset version |
| `binamodels-lora-output` | LoRA checkpoints + final adapter | Retrieve with `modal volume get` |

### Run Order

```bash
# First time only
pip install modal
modal setup                                            # authenticate

# Upload and prepare (once per dataset version)
modal run binamodels_modal.py::upload_dataset          # upload WAVs to volume
modal run binamodels_modal.py::download_models         # download ACE-Step weights (~8 GB)
modal run binamodels_modal.py::preprocess              # audio → tensors

# Training
modal run binamodels_modal.py::train                   # LoRA training (~1–2 hr at 100 epochs)

# Retrieve adapter
modal volume get binamodels-lora-output /lora ./lora_output_local
```

**Verify CLI flags before first run:**
```bash
modal run binamodels_modal.py::check_flags             # prints train.py --help
```

**Resume from checkpoint:**
```bash
modal run binamodels_modal.py::train --resume-from /mnt/output/lora/checkpoint-epoch-60
```

### Cost Estimates

| Step | Duration | Cost |
|------|----------|------|
| download_models (once) | ~30 min CPU | ~$0.05 |
| preprocess (once) | ~15 min L4 | ~$0.20 |
| train 100 epochs | ~1–1.5 hr L4 | ~$0.80–1.20 |
| **Total per run** | | **~$1.05–1.45** |

With $91 budget: approximately **60–85 full training runs**.

Upgrade to L40S ($1.95/hr, 48 GB VRAM) if OOM errors occur or faster iteration is needed.

### Dataset Strategy

Two JSON files are maintained for different training experiments:

| File | Samples | Purpose |
|------|---------|---------|
| `dataset.json` | 60 | Full dataset v3 — current main file |
| `dataset_ai_only.json` | 27 | AI-only subset v1 — kept for comparison experiments |

> Real recordings differ in production quality and acoustic environment — mixing may affect consistency. Use `dataset_ai_only.json` if you want the cleanest first baseline run.

### Loss Targets

| Signal | Meaning | Action |
|--------|---------|--------|
| Loss dropping steadily, < 0.3 by epoch 80–100 | Good convergence | Continue |
| Loss rising after a low point | Overfitting | Use the checkpoint before the rise |
| Loss flat after 30 epochs | Not learning | Lower LR to 5e-5, or check data |

### Inference After Training

1. Load ACE-Step in Gradio or via CLI
2. Set LoRA path to the downloaded adapter
3. Enable LoRA, scale = 1.0
4. Use trigger tag: `binamodels_african_children`
5. Set inference shift = 1.0 (matches `sft` model)
6. Quantization: OFF for training, can be ON for inference

---

## Training Runs

### Run 1 — 2026-03-25 (Baseline)

**Status:** Complete. Best adapter saved to `/mnt/output/lora/final` on `binamodels-lora-output` volume.

#### Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | v3 — 60 songs (20 Afrobeats, 20 Amapiano, 20 Rhumba) |
| Base model | ACE-Step 1.5 SFT |
| LoRA rank / alpha | 64 / 128 |
| Dropout | 0.1 |
| Learning rate | 1e-4 |
| Epochs | 100 |
| Batch size | 1 × grad_accum 4 = effective 4 |
| Optimizer | adamw8bit |
| Chunk duration | 60s |
| Timestep mode | continuous (logit-normal, SFT/base) |
| CFG ratio | 0.15 |
| Offload encoder | ON |
| Gradient checkpointing | ON |
| GPU | L4 24 GB |

#### Results

| Metric | Value |
|--------|-------|
| Total time | 37m 46s |
| Total optimizer steps | 1500 (15 steps/epoch × 100 epochs) |
| Starting loss (epoch 1) | 1.2273 |
| Final loss (epoch 100) | 0.7310 |
| Best MA5 loss | **0.7281 at epoch 89** |
| Best single-batch loss | 0.6183 (epoch 65) |
| Peak VRAM used | **5.2 GiB / 24 GiB (22%)** |
| Final adapter size | 156.1 MiB |
| Trainable parameters | 81,788,928 (3.30% of 2.47B total) |

#### Loss Curve Analysis

```
Epoch  1:  1.2273   rapid learning — model absorbs coarse patterns
Epoch 10:  0.7979   most of the easy gains absorbed
Epoch 20:  0.7749   first plateau begins
Epoch 30:  0.7750   barely moved — best-model tracking activates here
Epoch 42:  0.7357   breaks through plateau, slow descent begins
Epoch 61:  0.7327   still improving gradually
Epoch 69:  0.7315   continued slow improvement
Epoch 89:  0.7281   ← BEST checkpoint (saved as /mnt/output/lora/final)
Epoch 100: 0.7337   slightly worse — mild overfitting starting after ep89
```

**Shape:** Sharp drop → plateau at ~0.775 (epochs 15–30) → slow grind to 0.728.
The plateau breaking at epoch 42 and best not appearing until epoch 89 shows the model was still learning useful structure late in training.

#### Checkpoints Saved

| Epoch | Loss |
|-------|------|
| 20 | 0.7749 |
| 40 | 0.7264 |
| 60 | 0.7198 |
| 80 | 0.7444 |
| 89 | 0.7281 (best — copied to `/mnt/output/lora/final`) |
| 100 | 0.7310 |

#### Observations and Lessons Learned

- **22% VRAM usage** (5.2/24 GB) — massive headroom unused. Run 2 can push significantly harder.
- **Best at epoch 89, not 100** — mild overfitting started around epoch 90. The `--save-best` mechanism captured the right checkpoint.
- **Each epoch takes ~22 seconds** — consistent throughout, no slowdowns.
- **Bugs fixed before this run** (from a prior bad run):
  - Added `--timestep-mode continuous` (previously missing — would have defaulted to turbo's discrete schedule)
  - Fixed `sidestep preprocess` → `sidestep train --preprocess-only` (preprocess subcommand didn't exist)
  - Raised `MAX_DURATION 420 → 510` to cover P176_Rhumba (501s)
  - Fixed `timesignature "4" → "4/4"` in all 60 dataset.json samples
  - Added genre prefix tags (`afrobeats_bina`, `amapiano_bina`, `rhumba_bina`) to all 60 captions

#### Inference Settings for This Adapter

```
LoRA path:   /mnt/output/lora/final
LoRA scale:  1.0
Steps:       50
Shift:       1.0
CFG scale:   7.0
```

Test with `modal serve binamodels_modal.py` → open the Gradio URL printed in terminal.

---

### Run 2 — 2026-03-25 (Genre bleed fix + LUFS normalization)

**Status:** Queued.

**Changes from Run 1:**

| Parameter | Run 1 | Run 2 | Reason |
|-----------|-------|-------|--------|
| Dataset | v3 (stale captions) | v4 (45 captions fixed) | Guitar bleed, missing log drum, no voice descriptors |
| Audio normalization | none | `--normalize lufs -14 LUFS` | Reduces loss variance from volume differences |
| `--adaptive-timestep-ratio` | off | `0.3` | Biases 30% steps toward timbral detail (SFT-only) |
| `EPOCHS` | 100 | 150 | Loss 0.728 above target 0.4–0.5; needs more steps |
| `SAVE_BEST_AFTER` | 30 | 50 | Proportional to 150-epoch run |
| `LORA_RANK` | 64 | 64 | Research: 128 risks overfitting at 20 songs/genre |

#### Results

| Metric | Value |
|--------|-------|
| Total time | 57m 52s |
| Total optimizer steps | 2,250 (15 steps/epoch × 150 epochs) |
| Starting loss (epoch 1) | 1.2712 |
| Final loss (epoch 150) | 0.7475 |
| Best MA5 loss | **0.7061 at epoch 122** |
| Best single-batch loss | 0.5744 (epoch 118) |
| Peak VRAM used | 5.2 GiB / 24 GiB (22%) |
| Final adapter size | 156.1 MiB |
| Adaptive timestep | confirmed active (ratio=0.3) |
| LUFS normalization | confirmed (-14 LUFS, a few clipped samples — minor) |

#### Loss curve

```
Epoch  1:  1.2712   rapid learning begins
Epoch 10:  0.7769   fast gains done
Epoch 20:  0.7446   already below Run 1's ep20 (0.7749)
Epoch 30:  0.7518   plateau — same wall as Run 1
Epoch 60:  0.7130   breaks through, cleaner descent than Run 1
Epoch 83:  0.7163   still descending
Epoch 96:  0.7124   still improving
Epoch 122: 0.7061   ← BEST (saved as /mnt/output/lora/final)
Epoch 150: 0.7234   slight rise — cosine LR hit zero, training complete
```

**Key observation:** Best checkpoint at epoch 122 (vs ep89 in Run 1) because the cosine LR schedule completed fully — the LR decayed to ~0 by step 1800, allowing fine final adjustments. Run 1 stopped with the LR still mid-schedule.

#### Comparison with Run 1

| Metric | Run 1 | Run 2 | Delta |
|--------|-------|-------|-------|
| Best MA5 | 0.7281 | 0.7061 | −0.022 |
| Best epoch | 89/100 | 122/150 | later = more headroom used |
| Best batch loss | 0.6183 | 0.5744 | better floor |
| LR schedule | incomplete | fully completed | key improvement |

#### What's still not ideal

Loss 0.706 is still above the 0.4–0.5 target. The plateau at epochs 20–50 repeats across both runs — this is a dataset characteristic (3 genres with different sonic worlds create irreducible variance). The curve was still declining at epoch 124 when the LR reached zero, meaning the model had headroom that the schedule cut off.

#### Run 3 candidates

| Option | Change | Rationale |
|--------|--------|-----------|
| More epochs | 150 → 200 | Curve still declining when LR hit zero |
| Higher LR floor | `--cosine-eta-min-ratio 0.05` | LR decaying to 0 may stop too early |
| Separate Amapiano LoRA | Train genre individually | Amapiano still highest bleed risk |
| Rank 128 | If bleed persists after listening | More capacity for genre separation |

---

## Known Issues and Mitigations

| Issue | Severity | Mitigation |
|-------|----------|-----------|
| 8 real songs exceed 240s ACE-Step default max | Medium | `--max-duration 420` in preprocess and train |
| `P176_Rhumba_Instrumental_2023.wav` is 501s | Resolved | `MAX_DURATION=510` covers the full file |
| AI-generated vs real recording mixing | Medium | Use `dataset_ai_only.json` for first run; compare outputs |
| `calls.wav` and `singalong.wav` nearly identical lyrics | Low | Different phrasing and audio; acceptable |
| `Malembe_Dance1` and `Malembe_Dance2` identical lyrics | Low | Different BPM/style is the variation; acceptable |
| `Hippopo.wav` has no `_bpm.csv` | Resolved | BPM=115, D major hardcoded in dataset.json |
| Congo_Children_Games / Congo_Forest_Wildlife BPM discrepancy | Noted | Lyrics tagged #95BPM but CSV says 112/118 — CSV values used (authoritative) |

---

## Files in This Repository

```
binamodels_modal.py              — Combined LoRA (all 3 genres, 60 songs)
binamodels_afrobeats_modal.py    — Afrobeats-only LoRA (20 songs)
binamodels_amapiano_modal.py     — Amapiano-only LoRA (20 songs)
binamodels_rhumba_modal.py       — Congolese Rhumba-only LoRA (20 songs)
binamodels_finetune_colab.ipynb  — Original Colab notebook (kept for reference, superseded)
Binadataset/
  dataset.json                   — Full 60-song dataset v4 (ACE-Step format)
  dataset_afrobeats.json         — 20 Afrobeats songs (generated by split script)
  dataset_amapiano.json          — 20 Amapiano songs (generated by split script)
  dataset_rhumba.json            — 20 Rhumba songs (generated by split script)
  dataset_ai_only.json           — 27-song AI-only subset (v1, for comparison)
  split_dataset_by_genre.py      — Script: splits dataset.json into 3 genre files
  AI-generated_songs/            — AI-generated songs (42 total)
  Real_songs/                    — Real recordings (18 total)
```

---

## Separate Genre LoRAs — Strategy and Rationale

### Why separate LoRAs?

Run 2 (combined, 60 songs) confirmed a structural problem: 3 genres with fundamentally
different sonic worlds create irreducible loss variance. The model can't fully commit
to any one sound because every update it makes toward "Rhumba" slightly hurts "Amapiano"
and vice versa. The plateau at loss ~0.75 across both runs (epochs 20–50) is this
variance made visible.

Separate LoRAs give each genre a clean, dedicated signal:
- Each model sees only its 20 songs → lower loss target (0.3–0.4 achievable)
- No cross-genre gradient conflict
- No bleed — Rhumba guitar cannot contaminate Afrobeats because Afrobeats LoRA
  has never seen a Rhumba song

### Tradeoffs

#### During training

| Aspect | Combined LoRA (60 songs) | Separate LoRAs (20 songs each) |
|--------|--------------------------|-------------------------------|
| Genre bleed | High — 3 genres fighting each other | None — one genre per model |
| Loss target | 0.5–0.7 (high floor from variance) | 0.3–0.4 (lower floor, single genre) |
| Overfitting risk | Low (60 songs = more diversity) | Medium (20 songs = less diversity) |
| Training cost | ~$0.57 per run | ~$0.57 per genre × 3 = ~$1.70 total |
| Preprocessing | Once for all 60 songs | Once per genre (3 separate runs) |
| Epochs needed | 150 | 300 (fewer samples per epoch) |
| Time per run | ~57 min | ~37 min per genre |

#### During inference

| Aspect | Combined LoRA | Separate LoRAs |
|--------|--------------|----------------|
| Load count | 1 LoRA covers all genres | 1 LoRA at a time (ACE-Step limitation) |
| Genre switching | Single prompt change | Must reload LoRA path in Gradio UI |
| Genre quality | Blurred (3 genres averaged) | Cleaner, more authentic per genre |
| Mixed-genre songs | Possible (one LoRA does both) | Not possible simultaneously |
| Scale control | One scale setting | Can tune scale per genre independently |

**ACE-Step confirmed limitation:** You can only load one LoRA at a time.
Loading a new one replaces the previous. There is no adapter blending or stacking.
This is a known limitation the developers have acknowledged.

#### Will the output sound exactly like my training songs?

No — the model learns patterns, not specific songs. With 20 songs it will have:
- **Strong genre identity** — correct rhythm feel, instruments, texture
- **Moderate variation** — different from training songs, but stylistically within the genre
- **Less diversity than the base model** — outputs will stay closer to your dataset's style

With 60+ songs you get more diversity. With 20 songs you get stronger style specificity.
Both are valid depending on your goal.

---

## Language Support (Lingala, Yoruba, Zulu)

### What ACE-Step 1.5 supports

ACE-Step 1.5 claims 50+ language support via its language model component.
The officially documented list includes European, East Asian, South Asian, and Middle Eastern
languages, but does not explicitly name African languages.

### What we know from testing

| Language | Status | Notes |
|----------|--------|-------|
| **Lingala** | Works — user confirmed | Run 2 Rhumba outputs had recognizable Lingala character. The dataset's Lingala songs (Juniors_Lingala_Numbers, Lingala_Greetings_Song, etc.) gave the model exposure. |
| **Yoruba** | Likely partial | Present in Hello_Africa.wav (Afrobeats). ACE-Step may approximate via its LM — test with: `Orúkọ mi ni Bina, ẹ káàárọ̀` |
| **Zulu** | Likely partial | Present in Hello_Africa.wav. Short phrases in lyrics should work — extended Zulu paragraphs may show tokenization gaps. |
| **Nigerian Pidgin** | Works | English-based, well within model scope. You_Go.wav is full Pidgin. |
| **Swahili, Amharic, Igbo, Ibibio, Hausa** | Untested | Present in dataset but no explicit confirmation |

### Recommendation: use `vocal_language = "unknown"`

In ACE-Step's API/Gradio, set `vocal_language` to `"unknown"` (not `"en"`) when using
African languages. This triggers the model's auto-detection via chain-of-thought reasoning,
which handles non-standard languages better than forcing English tokenization.

### How to add Yoruba to Afrobeats (same approach as Lingala in Rhumba)

Your dataset already contains Hello_Africa.wav with greetings in Yoruba ("e kaaro"),
Swahili ("habari"), Zulu ("sawubona"), and Amharic. To reinforce Yoruba specifically:
1. Add simple, phonetically clear Yoruba phrases to the lyrics field of Afrobeats songs
2. Add `"Yoruba phrases"` or `"Yoruba greetings"` to those songs' captions
3. Re-run preprocessing (small caption change only, no re-upload needed)
4. Retrain the Afrobeats LoRA

Same principle applies to Zulu — if you want Zulu phrases in Amapiano (South African genre),
add them to a few Amapiano lyrics and caption with `"Zulu phrases"`.

---

## Separate LoRA Training Plan

Run one genre at a time. Each run is independent — no ordering dependency.
Recommended order: start with Rhumba (strongest signal from Run 2), then Afrobeats,
then Amapiano (most challenging).

### Step 0 — Prepare genre datasets (once, run locally)

```bash
cd /home/ashuza/2026-project/binamodels
python Binadataset/split_dataset_by_genre.py
# Creates: dataset_afrobeats.json, dataset_amapiano.json, dataset_rhumba.json
```

Then upload the updated dataset (the new JSON files need to be on the Modal volume):
```bash
modal run binamodels_modal.py::upload_dataset
```

---

### Run 3 — Rhumba LoRA (~$0.60, ~45 min)

**Start here** — Rhumba was already the best-sounding genre. A focused LoRA
should fix the rhythm disorder and make instrumentals sound authentic too.

```bash
# Preprocess (once)
modal run binamodels_rhumba_modal.py::preprocess

# Train
modal run binamodels_rhumba_modal.py::train

# Test in Gradio
modal serve binamodels_rhumba_modal.py
```

**Expected:** loss reaching 0.4–0.45. Sebene guitar groove should be clean.
Instrumental test first (no lyrics), then add Lingala lyrics.

**Inference settings:**
```
LoRA path:    /mnt/output/lora_rhumba/best
LoRA scale:   1.0
Trigger tag:  rhumba_bina
Steps: 50  Shift: 1.0  CFG: 7.0
```

**Test prompts:**
```
# Instrumental
rhumba_bina, Congolese Rhumba, Congolese sebene guitar, bass, conga,
clave rhythm, warm, groove, relaxed, 95 BPM, G major

# With children's voices + Lingala
rhumba_bina, Congolese Rhumba, Congolese sebene guitar, bass, conga,
African children's voices, educational, warm, joyful, 95 BPM, G major
```

---

### Run 4 — Afrobeats LoRA (~$0.57, ~42 min)

```bash
modal run binamodels_afrobeats_modal.py::preprocess
modal run binamodels_afrobeats_modal.py::train
modal serve binamodels_afrobeats_modal.py
```

**Expected:** loss reaching 0.35–0.45. Drums + bass synth pattern should be clean,
no sebene guitar bleeding in.

**Inference settings:**
```
LoRA path:    /mnt/output/lora_afrobeats/best
LoRA scale:   1.0
Trigger tag:  afrobeats_bina
Steps: 50  Shift: 1.0  CFG: 7.0
```

**Test prompts:**
```
# Energetic with voices
afrobeats_bina, Afrobeats, drums, bass, Afrobeats bass synth, synth chord stabs,
African children's voices, educational, joyful, energetic, 100 BPM, C major

# Instrumental check (should have NO guitar/sebene)
afrobeats_bina, Afrobeats, drums, bass, Afrobeats bass synth, shaker,
percussion, energetic, upbeat, 100 BPM, C major, instrumental
```

---

### Run 5 — Amapiano LoRA (~$0.57, ~42 min)

Most challenging. Run last — lessons from Rhumba and Afrobeats will inform
whether parameters need adjustment.

```bash
modal run binamodels_amapiano_modal.py::preprocess
modal run binamodels_amapiano_modal.py::train
modal serve binamodels_amapiano_modal.py
```

**Expected:** loss reaching 0.35–0.45. Log drum kick + piano chord groove
should be the dominant sound. If still messy, try increasing EPOCHS to 500.

**Inference settings:**
```
LoRA path:    /mnt/output/lora_amapiano/best
LoRA scale:   1.0
Trigger tag:  amapiano_bina
Steps: 50  Shift: 1.0  CFG: 7.0
```

**Test prompts:**
```
# Instrumental (critical test — log drum must be present)
amapiano_bina, Amapiano, log drum, piano, sub-bass, synth pads,
smooth, groove, 112 BPM, A minor, instrumental

# With voices
amapiano_bina, Amapiano, log drum, piano, sub-bass,
African children's voices, educational, playful, smooth, 112 BPM, A minor
```

---

### Cost summary for all 3 genre LoRAs

| Run | Genre | Preprocess | Train | Total |
|-----|-------|-----------|-------|-------|
| Run 3 | Rhumba | ~$0.10 | ~$0.50 | ~$0.60 |
| Run 4 | Afrobeats | ~$0.07 | ~$0.50 | ~$0.57 |
| Run 5 | Amapiano | ~$0.07 | ~$0.50 | ~$0.57 |
| **Total** | All genres | | | **~$1.74** |

Budget remaining after Runs 1+2 (~$1.30 spent): ~$89.70 → plenty of headroom.

---

## Inference with Separate LoRAs

### Switching LoRAs in the Gradio UI (no restart needed)

Each genre has its own Modal serve command and its own LoRA path. You can
switch between them **without restarting the server**:

1. Open the Gradio UI (`modal serve binamodels_rhumba_modal.py` prints the URL)
2. In the **Service Configuration** section → **LoRA Adapter** panel:
   - Enter the path in **LoRA Path** field
   - Click **Load LoRA**
3. To switch genre: enter the new path → click **Load LoRA** again
4. The old adapter is replaced immediately (takes ~1–2 seconds)

**INT8 quantization must be OFF** — LoRA is incompatible with INT8 quantization.
If you enabled it, re-initialize the service with quantization set to "None".

### LoRA paths for each genre

| Genre | LoRA path in Gradio |
|-------|-------------------|
| Congolese Rhumba | `/mnt/output/lora_rhumba/best` |
| Afrobeats | `/mnt/output/lora_afrobeats/best` |
| Amapiano | `/mnt/output/lora_amapiano/best` |

### Generating a full children's album (genre rotation workflow)

```
1. modal serve binamodels_rhumba_modal.py     # start server (any modal file works)

2. In Gradio:
   a. Load /mnt/output/lora_rhumba/best       → generate 2–3 Rhumba songs
   b. Load /mnt/output/lora_afrobeats/best    → generate 2–3 Afrobeats songs
   c. Load /mnt/output/lora_amapiano/best     → generate 2–3 Amapiano songs

3. No restart between genres — just update the LoRA path and click Load LoRA
```

### LoRA scale tuning per genre

Start at `1.0` for all genres. If a genre sounds too close to the base model
(not enough genre character), raise to `1.2–1.5`. If it sounds distorted or
artifacts appear, lower to `0.7–0.8`.

---
