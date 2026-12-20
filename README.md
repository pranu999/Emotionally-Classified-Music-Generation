# Emotionally Classified Music Generation (AI Audio)

A research-oriented deep learning & Digital Signal Processing (DSP) system that predicts continuous **Valence** and **Arousal** from audio (**Component A: MER**) and generates novel 5–15 second music clips conditioned on target emotions (**Component B: Conditional Music Generation**).

## Architecture Overview

Because no single public dataset provides both diverse, human-rated continuous-VA audio *and* large-scale clean generative training data, the system uses a **decoupled two-component architecture** connected via Russell’s normalized circumplex space $(V, A) \in [-1, 1]^2$:

- **Component A (Audio MER):** Trained on **DEAM** (1,802 excerpts/songs with static and 2 Hz dynamic VA ratings). Progression: Tabular Baseline → Compact 2D CNN → CRNN (CNN + BiGRU).
- **Component B (Conditional Generation):** Trained on **EMOPIA** (1,087 pop piano MIDI clips, CC BY-NC-SA 4.0) and rendered to clean `.wav` audio via **FluidSynth + SoundFont**. Progression: Conditional Piano-Roll CVAE baseline → optional Compact Conditional Transformer upgrade.
- **Closed-Loop Evaluation:** Generated audio can be re-scored by Component A alongside acoustic-proxy checks, intra-condition diversity metrics, and train-set memorization audits.

## Repository Structure

```text
Emotionally-Classified-Music-Generation/
├── configs/
│   └── default.yaml              # Paths, seed, DSP params, split ratios
├── data/                         # Git-ignored (raw/ and processed/ caches)
├── docs/figures/                 # Generated diagnostic & evaluation plots
├── notebooks/
│   └── week1_dsp_and_eda.ipynb   # Google Colab runner for Week 1
├── scripts/
│   ├── check_dataset.py          # Verify local DEAM & EMOPIA layout
│   └── prepare_deam.py           # Week 1 end-to-end preprocessing & caching CLI
├── src/
│   ├── utils/config.py           # YAML config loader & global seeding
│   ├── data/
│   │   ├── deam.py               # DEAM discovery, CSV cleanup, scale normalization
│   │   ├── splits.py             # Stratified song_id-level splits + leakage checks
│   │   └── emopia.py             # EMOPIA MIDI & quadrant label inspector
│   └── dsp/
│       ├── audio.py              # Safe loading, mono, resampling, peak norm, segmentation
│       ├── features.py           # STFT, Mel, Log-Mel (dB), tabular acoustic descriptors
│       ├── pipeline.py           # Idempotent disk caching -> .npy + manifest.csv
│       └── visualize.py          # Waveform/STFT/Mel/Log-Mel & VA circumplex plots
├── tests/
│   └── test_week1_pipeline.py    # Unit tests (leakage, DSP, caching, corruption handling)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start (Week 1)

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Place Datasets (Git-Ignored)

- **DEAM:** Download audio (1.3 GB) and annotations (4.7 MB) from [cvml.unige.ch/databases/DEAM](https://cvml.unige.ch/databases/DEAM/) and extract into `data/raw/deam/`.
- **EMOPIA (for Week 3):** Download MIDI archive from Zenodo (linked at [annahung31.github.io/EMOPIA](https://annahung31.github.io/EMOPIA/)) and extract into `data/raw/emopia/`.

### 3. Verify & Run Preprocessing

```bash
# Run unit tests (uses synthetic audio fixtures; no external dataset required)
pytest -v

# Check local dataset layout
python scripts/check_dataset.py --config configs/default.yaml

# Run Week 1 preprocessing & caching (add --max-songs 20 for a quick smoke test)
python scripts/prepare_deam.py --config configs/default.yaml
```

## Core DSP Math (Week 1)

- **Mono Mixing:** $x_{\text{mono}}[n] = \frac{1}{2}(x_L[n] + x_R[n])$ removes stereo variance while preserving musical content.
- **Resampling (`sr = 22,050 Hz`):** Nyquist limit of $11{,}025\text{ Hz}$ preserves musical fundamentals and primary harmonics while halving memory relative to `44.1 kHz`.
- **STFT:** Computes localized frequency spectra over Hann-windowed frames (`n_fft = 2048` $\approx 92.9\text{ ms}$, `hop_length = 512` $\approx 23.2\text{ ms}$).
- **Mel Filterbank:** Warps linear Hz to perceptual pitch bins via $m(f) = 2595 \log_{10}(1 + f / 700)$ (`n_mels = 128`).
- **Log-Mel Compression:** Converts power to decibels (`top_db = 80.0`), aligning amplitude dynamics with human hearing and stabilizing neural network gradients.
- **Scale Normalization:** Static DEAM ratings on $[1, 9]$ are mapped linearly to $[-1, 1]$ via $y_{\text{norm}} = (y - 5)/4$. Dynamic 2 Hz annotations (starting at `15 s`) are automatically averaged inside each segment window.

## Status

- [x] Architecture & 4-week plan approved
- [x] **Week 1:** DSP pipeline, DEAM loader, leakage-free splits, caching, visualizations, unit tests, Colab notebook
- [ ] **Week 2:** Component A — MER baseline, 2D CNN, CRNN, evaluation & error analysis
- [ ] **Week 3:** Component B — Conditional CVAE baseline (+ optional Transformer), FluidSynth synthesis, evaluation
- [ ] **Week 4:** Gradio interactive app, end-to-end integration, documentation & demo video
