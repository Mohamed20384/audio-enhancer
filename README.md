# Audio Enhancer

A local, CapCut-style audio enhancer for voice recordings and videos. It has the
same three controls, plus an intensity slider:

* **Normalize loudness**: ITU-R BS.1770 integrated loudness to a LUFS target
  (default −23 LUFS), with a true-peak limiter (default −1 dBTP).
* **Enhance voice**: pretrained AI speech restoration (ClearerVoice-Studio
  **MossFormer2_SR_48K**) plus adaptive voice EQ, de-esser and gentle compression.
  Intensity 0–100 %.
* **Reduce noise**: pretrained AI noise suppression (**DeepFilterNet3**, or
  **MossFormer2_SE_48K** for stronger results). Strength 0–100 %.

Everything runs on your machine. No paid APIs and no cloud processing; the
models are downloaded once into `models/`. Input files are only ever read.

![Demo: a noisy voice clip is loaded, enhanced, then compared A/B](docs/demo.gif)

*Demo: 15 s of real speech with fan, traffic and keyboard noise mixed in at +3 dB SNR.
One click: SNR 7.7 → 29.2 dB, DNSMOS overall 1.63 → 2.65, in 58 s on a laptop CPU.*

![Audio Enhancer with the A/B timeline after processing the test video](docs/app_screenshot.png)

---

## Quick start (PowerShell)

```powershell
git clone https://github.com/Mohamed20384/audio-enhancer.git
cd audio-enhancer
.\setup.ps1            # once: venv + CPU PyTorch + dependencies + models (~640 MB of models)
.\run_app.ps1          # opens http://localhost:8501
```

Command line, with the same pipeline and the same report:

```powershell
.\.venv\Scripts\python.exe enhance_cli.py "C:\path\to\video.mp4"
.\.venv\Scripts\python.exe enhance_cli.py "C:\path\to\voice.wav" --intensity 75 --noise-strength 100 --target-lufs -14
.\.venv\Scripts\python.exe enhance_cli.py --help
```

Requirements: Windows 10/11, Python 3.11 (`py -3.11`), FFmpeg on PATH
(`winget install Gyan.FFmpeg`). The project, its venv, the pip cache and the
model caches all live in this folder, so nothing large is written to the
system drive.

### Optional: NVIDIA GPU (CUDA)

```powershell
.\setup.ps1 -Gpu       # replaces the CPU build of PyTorch with the CUDA 12.8 build (~3 GB download)
```

The app and CLI use the GPU automatically when `torch.cuda.is_available()`.
Tested on an RTX 3050 Ti Laptop GPU: the full pipeline drops from 233 s to 35 s
for a 65 s video (see *Performance*). Go back to CPU with `.\setup.ps1`.

---

## How it works

```
input (any audio/video, read-only)
  └─ FFmpeg decode (native rate) ─ channel check (dual-mono → process once)
      └─ resample once → 48 kHz (soxr VHQ)          all models are 48 kHz
          ├─ Reduce Noise   DeepFilterNet3  (strength → attenuation limit)
          ├─ Enhance Voice  MossFormer2_SR_48K restoration (speech-gated, equal-power blend)
          │                 → adaptive tonal EQ → de-esser → compressor (+ pause-noise expander)
          │                 loudness-neutral: output LUFS = input LUFS
          ├─ Normalize      BS.1770 gain → 4× oversampled true-peak lookahead limiter
          └─ export         WAV 24-bit/48 kHz, MP3 320 kb/s, video copy (video stream not re-encoded)
analysis + report: same speech/pause frames for both versions, DNSMOS on loudness-matched copies
```

Design rules the pipeline follows:

* **One resample.** Everything after decoding runs at 48 kHz. Outputs are 48 kHz
  (the video standard).
* **No time shift anywhere.** DeepFilterNet runs with its delay compensation, EQ
  is linear-phase FIR with the delay removed, crossovers are zero-phase, and the
  limiter is an offline lookahead limiter with no latency. Output length equals
  input length, so A/V sync is untouched and blending never comb-filters. Tests
  check this with cross-correlation.
* **Mono and stereo.** Identical L/R (typical voice-over, including the test
  video) is processed once and written back as stereo. Real stereo is processed
  per channel.
* **Intensity 0 % or a disabled stage is an exact bypass** (tested).
* **Enhance Voice never changes loudness**, so it can't sound "better" by being
  louder. Only Normalize changes the level.

### Model choices (what was evaluated)

| Candidate | What it is | Verdict |
|---|---|---|
| **DeepFilterNet3** (`deepfilternet` 0.5.6) | 48 kHz full-band deep-filtering denoiser | **Default noise reduction.** ~25× faster than real time on CPU, very natural, and its official `atten_lim_db` gives a clean strength control. |
| **MossFormer2_SE_48K** (ClearerVoice) | 48 kHz transformer mask enhancer | Optional "stronger" denoiser. Slower; strength is a time-aligned wet/dry mix. |
| **MossFormer2_SR_48K** (ClearerVoice) | speech super-resolution (MossFormer2 + HiFi-GAN-style generator) | **Core of Enhance Voice.** Regenerates the dull or missing high band that makes voices sound muffled. Keeps the original below its cutoff, so the voice itself isn't re-synthesised. |
| FRCRN_SE_16K, MossFormerGAN_SE_16K | 16 kHz enhancers | Not used: they would throw away everything above 8 kHz. |
| Running every model at once | | Not done: stacking two denoisers stacks their artefacts. One denoiser plus one restoration model is the useful combination. |

Verified against the installed sources rather than the README. Some things
needed fixing:

* `deepfilternet` 0.5.6 imports `torchaudio.backend.common`, which is deprecated
  and removed in newer torchaudio. `enhancer/compat.py` provides a shim. It also
  silences DeepFilterNet's `git` calls ("fatal: not a git repository").
* ClearVoice's in-memory path (`ClearVoice(...)(numpy_array)`) has two problems:
  it runs without `torch.no_grad()`, and it crashes for single-channel input under
  20 s (`outputs.squeeze()` → 1-D indexing error). The official decoding loop also
  butts 4 s windows together, which left audible clicks at the joins (one is
  visible at 9.5 s in its output). `voice_enhancement.py` uses the official model
  classes, configs and weights with its own overlap-add (raised-cosine crossfades)
  under `inference_mode`.
* `ClearVoice(...)` resolves checkpoints relative to the current directory. The
  model classes are built with an absolute `models/clearvoice/<name>` path instead.
* The SR repo on Hugging Face also contains a 1.6 GB training state
  (`do_03925000`) that inference never reads. Only the files listed in
  `last_best_checkpoint` are downloaded.
* The restoration model also synthesises faint hiss in pauses (+19 dB above
  8 kHz measured on the test video). The generated band is therefore weighted by
  a speech-presence curve.
* DeepFilterNet's bundled `dnsmos_v2.py` scores OVRL with the BAK polynomial.
  `enhancer/dnsmos.py` ports Microsoft's official `dnsmos_local.py` instead.

### Enhance Voice in detail

1. **AI restoration.** MossFormer2_SR_48K generates a full-band version. The
   input is kept below the model's own detected bandwidth (99 % energy point,
   clamped to 4–12 kHz) and the generated band is used above it. The mix is
   equal-power (`sin/cos` of intensity) and only applied where the input holds
   speech.
2. **Adaptive tonal EQ.** It measures the speech LTAS in ⅓-octave bands and
   compares it with a reference long-term speech spectrum. It then corrects by at
   most ±6 dB × intensity. Bands without real signal are never boosted, and
   nothing below 300 Hz is boosted; boom can only be cut. A 65 Hz zero-phase
   high-pass removes rumble.
3. **De-esser.** Split-band at 5.5 kHz. It only reduces sibilants louder than the
   recording's own typical sibilance (max 6 dB × intensity).
4. **Compressor.** Soft knee, 1.0–2.5:1, threshold relative to the measured speech
   level, gain reduction capped at 3–8 dB. A matching downward expansion below
   the speech range keeps pause noise where it was.

Intensity: **0 %** original, **25 %** light, **50 %** moderate (default),
**75 %** strong, **100 %** maximum.

---

## Using the app

1. **Open a recording.** Upload one, or paste a path under *Use a file on this
   PC* (better for big videos: nothing is copied). It shows duration, sample
   rate, channels, codec, bitrate, loudness and true peak, and lets you preview
   the original.
2. **Adjust** in the right-hand panel: the three toggles, LUFS presets
   (−23 broadcast, −16 podcast, −14 YouTube/TikTok/Reels, or custom), intensity
   and strength. *Advanced* has the true-peak ceiling, channel mode, DNSMOS and
   per-stage WAVs.
3. **Enhance audio.** A progress bar shows each stage. The AI restoration result
   is cached for the session, so changing only intensity or loudness afterwards
   re-runs in seconds.
4. **Compare in the A/B timeline.** Both waveforms share one playhead.
   *Original* / *Enhanced* (or keys A / B) switch versions without losing the
   position. Space plays and pauses, clicking seeks, and *Match loudness* plays
   both at the same LUFS so volume can't pass for quality.
5. **Read the measurements** (grouped into level-independent quality vs level),
   the plain-language findings, spectrograms and the applied EQ.
6. **Export** a WAV (24-bit, 48 kHz) or MP3 (320 kb/s), or click **Create
   enhanced video**. That makes a copy whose video stream is bit-identical to the
   source (verified with a packet MD5) and replaces only the audio (AAC 256 kb/s;
   Opus for WebM).

Every run writes a job folder in `outputs\` containing the extracted original
audio, the enhanced files, `report.md`, `report.json` and `comparison.png`.

---

## Measurements and the report

| Measure | How | Level-independent? |
|---|---|---|
| Integrated loudness, LRA | pyloudnorm (BS.1770-4, EBU Tech 3342) | no |
| True peak | 4× polyphase oversampling | no |
| RMS, speech level | frame energy, speech frames from an adaptive VAD | no |
| Noise floor | minimum statistics (calibrated, ±1 dB on test noise), ignores digital silence | no |
| **SNR estimate** | speech level − noise floor | **yes** |
| **Noise in pauses** | RMS of the *same* pause frames in both files, relative to speech | **yes** |
| **Tonal ratios** | low-mid, presence, high band, effective bandwidth | **yes** |
| **DNSMOS P.835** (SIG/BAK/OVRL) + P.808 | Microsoft's ONNX models, on copies normalised to −26 LUFS | **yes** |

Judge quality only by the level-independent rows. DNSMOS runs at 16 kHz, so it
is blind above 8 kHz and can't rate the restored high band. Listen with *Match
loudness* on.

To compare several settings on one file (shared cache, so restoration runs once):

```powershell
.\.venv\Scripts\python.exe tools\evaluate_settings.py "C:\path\to\file.mp4" --prefix myclip
```

---

## Results on the demo clip (noisy speech)

The GIF above. A 15 s clip of real speech, with synthetic fan + traffic + keyboard
noise mixed in at +3 dB SNR, processed with the default settings (noise 70 %,
voice 50 %, AI restoration on, −23 LUFS), CPU only:

| Metric | Noisy input | Enhanced | Change |
|---|---:|---:|---:|
| SNR estimate (speech − noise) | 7.7 dB | 29.2 dB | **+21.5** |
| Noise floor | −36.6 dBFS | −50.0 dBFS | −13.3 |
| DNSMOS OVRL (overall) | 1.63 | 2.65 | **+1.03** |
| DNSMOS SIG (speech) | 2.71 | 3.30 | +0.59 |
| DNSMOS BAK (background) | 1.71 | 3.33 | +1.62 |
| SI-SDR vs. the clean speech | 3.0 dB | 9.1 dB | +6.1 |
| Integrated loudness | −30.9 LUFS | −23.0 LUFS | on target |

Processing: 57.6 s for 15 s of audio (noise reduction 2.6 s, AI restoration 54.6 s)
on a Ryzen 5 5600H.

## Results on the test video

`Best Free Python Course - Cisco Python Essentials.mp4`: a 65 s vertical short
(608×1080, 60 fps). Audio is AAC 44.1 kHz stereo at 191 kb/s.

**What the analysis found in the original:**

* **Voice:** one male voice-over (F0 ≈ 105–130 Hz). L/R are identical (dual
  mono, correlation 0.9999997).
* **Editing:** jump-cut throughout. Gaps are about 20 ms of digital silence, so
  there are almost no real pauses.
* **Level:** −18.9 LUFS, −5.5 dBTP, LRA 4.0 LU, no clipping.
* **Noise:** clean. Estimated SNR is about 52 dB. A faint tonal whine at
  4.34 kHz and its harmonic at 8.7 kHz sit in the noise floor.
* **Tone, the real problems:**
  * boxy 400–500 Hz (+14 dB re 1 kHz, against about +6 dB for typical speech);
  * a presence dip at 2–3 kHz with a peak at 4 kHz;
  * a dull top end: −20 dB at 8 kHz, −26 dB at 10 kHz, almost nothing above
    10 kHz. This is the muffled sound.

**Default settings** (Normalize −23 LUFS, Enhance Voice 50 % with AI
restoration, Reduce Noise 70 % DeepFilterNet3). Full report:
`outputs\cisco_final\report.md`.

| Level-independent measure | Original | Enhanced | Change |
|---|---:|---:|---:|
| DNSMOS SIG (speech quality) | 3.33 | 3.42 | +0.09 |
| DNSMOS BAK (background) | 3.73 | 3.77 | +0.05 |
| DNSMOS OVRL (overall) | 2.91 | 3.01 | +0.09 |
| DNSMOS P.808 | 3.94 | 3.95 | +0.01 |
| Low-mid "boxiness" (250–600 Hz vs 1–4 kHz) | 13.2 dB | 10.8 dB | −2.5 |
| Presence (2–5 kHz vs 0.3–1 kHz) | −16.0 dB | −14.1 dB | +1.9 |
| High band (5–12 kHz vs 0.3–4 kHz) | −21.9 dB | −18.8 dB | +3.1 |
| Effective bandwidth | 9.8 kHz | 12.5 kHz | +2.7 kHz |
| SNR estimate | 52.0 dB | 50.5 dB | −1.5 |
| Noise in pauses rel. to speech | −36.6 dB | −35.2 dB | +1.3 |

| Level (shows normalisation worked, not quality) | Original | Enhanced |
|---|---:|---:|
| Integrated loudness | −18.9 LUFS | −23.0 LUFS |
| True peak | −5.5 dBTP | −8.0 dBTP |
| Loudness range | 4.0 LU | 3.2 LU |
| Clipped samples | 0 | 0 |

The video copy has video packets bit-identical to the source and the same
duration (65.237 s).

**Settings sweep** (`outputs\cisco2_settings_comparison.md`; every variant is in
its own `outputs\cisco2_*` folder for listening):

| Variant | SIG | BAK | OVRL | SNR dB | Pause−speech dB | Low-mid dB | Presence dB | HF dB | Bandwidth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 3.33 | 3.73 | 2.91 | 52.0 | −36.6 | 13.2 | −16.0 | −21.9 | 9.8 kHz |
| normalize only | 3.33 | 3.73 | 2.91 | 51.9 | −36.4 | 13.2 | −16.0 | −21.9 | 9.8 kHz |
| + reduce noise 70 % | 3.33 | 3.75 | 2.92 | 52.3 | −36.8 | 13.2 | −16.0 | −21.8 | 9.8 kHz |
| + enhance 50 %, no AI | 3.38 | 3.77 | 2.97 | 50.7 | −35.7 | 10.7 | −14.1 | −20.8 | 10.0 kHz |
| + enhance 25 % (AI) | 3.38 | 3.79 | 2.98 | 51.6 | −36.4 | 12.0 | −15.0 | −20.3 | 10.7 kHz |
| **+ enhance 50 % (AI), default** | 3.42 | 3.77 | 3.01 | 50.5 | −35.2 | 10.8 | −14.1 | −18.8 | 12.5 kHz |
| + enhance 75 % (AI) | 3.44 | 3.76 | 3.02 | 49.8 | −34.3 | 9.7 | −13.5 | −18.1 | 13.3 kHz |
| + enhance 100 % (AI) | 3.46 | 3.78 | 3.05 | 48.9 | −33.5 | 8.5 | −12.9 | −17.8 | 15.4 kHz |

**Honest reading:**

* The gain on this recording comes from **Enhance Voice**: less boxiness, more
  presence and a restored top end. DNSMOS speech quality rises steadily with
  intensity. The rise is small (+0.09 OVRL at 50 %, +0.14 at 100 %), and DNSMOS
  can't see the restored band above 8 kHz.
* **Reduce Noise has little to do here.** The recording is already clean
  (≈52 dB SNR) and its gaps are digital silence. 70 % and 100 % measure the same.
  DeepFilterNet keeps the real voice intact (correlation 0.99999, −0.2 dB) and it
  does what it should on noisy input (tests: >10 dB less noise, strength
  monotonic).
* **The cost of brightening:** boosting the high band also lifts the room tone
  there. Pause noise rises 1.3 dB relative to speech at 50 % and 3.1 dB at 100 %.
  Two fixes limit this: the restoration is speech-gated, and the compressor has a
  matching pause expander. Before those fixes it was +19 dB above 8 kHz.
* **Not verified by ear.** These are measurements. Listen with *Match loudness*
  on before you rely on any setting; 50 % is a balanced default and 75–100 %
  suits muffled recordings.

---

## Performance

Measured on this PC: AMD Ryzen 5 5600H (6 cores), 14 GB RAM, PyTorch 2.7.1 CPU.
Test video: 65 s.

| Stage | Time for 65 s | vs real time |
|---|---:|---:|
| Decode + resample | 0.3 s | — |
| Reduce Noise, DeepFilterNet3 | 2.4–4.1 s | ~16–27× faster |
| Reduce Noise, MossFormer2 SE 48K | 21 s | ~3× faster |
| Enhance Voice with AI restoration (MossFormer2 SR 48K) | 210–224 s | **~3.4× slower** |
| Enhance Voice, re-run with only intensity changed (cached) | ~4 s | — |
| Enhance Voice without AI restoration | ~2 s | — |
| Loudness + limiter, export | ~5 s | — |
| Analysis incl. DNSMOS (both versions) | 16–20 s | — |

The AI restoration dominates on CPU. Options:

* untick *AI restoration* (DSP voice chain only; DNSMOS showed about half the
  improvement at 50 %);
* use the session cache: the first run is slow, and re-runs with other
  intensities and loudness targets are fast;
* install the CUDA build (`.\setup.ps1 -Gpu`) for an NVIDIA GPU.

**GPU (verified):** RTX 3050 Ti Laptop (4 GB), PyTorch 2.7.1+cu128, same test
video. The whole pipeline takes **35 s** (0.54× real time, i.e. faster than
playback) against 233 s on CPU. AI restoration drops from 224 s to 28 s (8×).
The 10 s restoration windows fit in 4 GB of VRAM, and the scores are identical
to the CPU run (DNSMOS OVRL 3.01). `.\setup.ps1 -Gpu` switches the project to
this build; the 3.3 GB wheel is already in `.cache\pip`, so it is not downloaded
again.

Noise reduction on a noise-added copy of the test voice (`tools\noise_robustness_test.py`,
30 s excerpt, results in `outputs\noise_test\results.md`):

| Noise added | Input SNR | Noisy | DeepFilterNet3 70 % | DeepFilterNet3 100 % | MossFormer2 SE 100 % |
|---|---:|---:|---:|---:|---:|
| fan | +10 dB | 10.0 / 1.82 | 14.8 / 2.33 | 14.8 / 2.44 | 15.2 / 2.55 |
| fan | 0 dB | 0.0 / 1.09 | 7.3 / 2.22 | 7.3 / 2.21 | 7.6 / 2.31 |
| traffic | +10 dB | 10.0 / 2.58 | 20.4 / 2.79 | 20.5 / 2.82 | 20.8 / 2.96 |
| traffic | 0 dB | 0.0 / 2.58 | 13.4 / 2.69 | 13.7 / 2.80 | 13.1 / 2.93 |
| keyboard | +10 dB | 10.0 / 2.75 | 26.7 / 2.82 | 27.1 / 2.86 | 28.5 / 2.80 |
| keyboard | 0 dB | 0.0 / 2.38 | 20.9 / 2.76 | 22.5 / 2.81 | 24.1 / 2.70 |
| fan + traffic + keyboard | +10 dB | 10.0 / 2.20 | 16.5 / 2.55 | 16.4 / 2.58 | 17.3 / 2.56 |
| fan + traffic + keyboard | 0 dB | 0.0 / 1.69 | 9.1 / 2.23 | 9.1 / 2.35 | 9.7 / 2.40 |

Each cell is SI-SDR in dB against the clean original / DNSMOS OVRL. The clean
excerpt scores OVRL 2.86 (the voice itself is the limit).

At 100 % the background gets cleaner (higher BAK), but speech-quality SIG drops
in heavy noise: at 0 dB fan noise, SIG is 2.58 at 100 % against 2.92 at 70 %.
That is why 70 % is the default. Processing a 30 s clip takes about 1 s with
DeepFilterNet3 and about 9 s with MossFormer2 SE.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest                 # everything (≈1 min on CPU)
.\.venv\Scripts\python.exe -m pytest -m "not slow"   # skip the AI restoration tests
```

`tests/test_dsp.py` covers:

* lossless crossover, zero-phase FIR EQ and overlap-add weights;
* limiter ceiling and transparency, and normalisation accuracy at −23, −16 and
  −14 LUFS (plus the warning when a target would need distortion);
* noise-floor calibration, including under continuous speech and with digital
  silence;
* compressor and de-esser bypass, and pause noise preserved under compression;
* EQ bounds and alignment, the pure-gain-shows-no-quality-change check, and
  DNSMOS ranking.

`tests/test_pipeline.py` covers:

* DeepFilterNet alignment, noise reduction and strength monotonicity;
* exact bypass of the whole pipeline;
* video remux (bit-identical video stream, same duration);
* AI restoration keeping the low band, and not adding hiss in pauses.

`tools/ui_smoke_test.py` drives the running app in Chrome via Playwright. Install
it in a separate venv: `py -3.11 -m venv .cache\uitest-venv; .cache\uitest-venv\Scripts\pip install playwright`.

---

## Project layout

```
AudioEnhancer/
├── app.py                    Streamlit UI (CapCut-style editor + inspector)
├── enhance_cli.py            command line
├── setup.ps1 / run_app.ps1   install / start (PowerShell)
├── requirements.txt
├── enhancer/
│   ├── config.py             paths, caches kept in the project
│   ├── compat.py             DeepFilterNet ↔ torchaudio shim
│   ├── audio_loader.py       FFmpeg probe/decode, WAV/MP3 writers
│   ├── audio_analyzer.py     measurements, noise floor, before/after compare
│   ├── dnsmos.py             DNSMOS P.835 / P.808 (official port)
│   ├── noise_reduction.py    DeepFilterNet3, MossFormer2_SE_48K
│   ├── voice_enhancement.py  MossFormer2_SR_48K restoration + voice chain
│   ├── audio_equalizer.py    adaptive tonal EQ (linear-phase)
│   ├── audio_compressor.py   compressor (+ pause expander), de-esser
│   ├── loudness_normalizer.py BS.1770 loudness, true peak, limiter
│   ├── video_processor.py    remux with stream-copied video + verification
│   ├── model_store.py        model download / loading
│   ├── report.py             report.md / report.json / comparison.png
│   ├── pipeline.py           orchestration, settings, cache
│   └── download_models.py    pre-download all models
├── ui/player.py              synchronized A/B timeline component
├── tools/                    evaluate_settings.py, ui_smoke_test.py
├── tests/                    pytest suites
├── models/                   DeepFilterNet3, ClearVoice checkpoints, DNSMOS (downloaded)
├── uploads/                  copies of uploaded files
└── outputs/                  one folder per run
```

## Troubleshooting

* **`ffmpeg` not found**: run `winget install Gyan.FFmpeg`, then open a new PowerShell.
* **"Reached X LUFS instead of Y"**: the recording's peaks leave no room under
  the true-peak ceiling. Raise Enhance Voice (more compression), lower the
  target, or accept the warning.
* **Hugging Face "unauthenticated requests" warning** on first download: harmless.
* **numpy**: `deepfilternet` and `clearvoice` both require `numpy<2`. Don't upgrade it.
* **packaging**: `deepfilternet` pins `packaging<24`, which is why pytest is pinned to 8.3.5.

## License

MIT, see [LICENSE](LICENSE). The pretrained models keep their own licenses:
DeepFilterNet (MIT / Apache-2.0), ClearerVoice-Studio MossFormer2 (Apache-2.0) and
DNSMOS (Microsoft DNS Challenge, see its repository). Folders such as `outputs/` mentioned above are created locally
when you run the tool and are not part of the repository.
