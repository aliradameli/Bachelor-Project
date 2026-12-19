# Phase Aberration Correction Network: Chat Summary

## 1. Goal

Train a neural network for **phase aberration correction** on simulated sonographic RF data.

- **Input:** multi-channel RF data (originally 64 channels; the actual k-Wave setup has **32 channels**, so the output is a **32-vector**).
- **Output:** a vector of **normalized per-channel delays**.
- **Aberration sources:** dermis, "substance" (adipose and fibroglandular tissue), and an early-stage tumor.
- **Question asked:** should layers be added step by step (curriculum), or is there a better approach?

## 2. Prior work (web search)

No general pretrained model (like YOLO) exists for this task. Related published work:

- **Sharifzadeh et al. (Concordia):** CNN estimating the aberration profile from B-mode images; an aberration-to-aberration method that trains without ground truth; released dataset, code, and trained model at code.sonography.ai.
- **Xing et al.:** complex-valued CNN on IQ data predicting the aberration function, then re-beamforming with it.
- **Transcranial work:** a 2-D study trained on 3,595 simulated skull segments to estimate skull thickness and speed of sound from RF channel data. TUSNet outputs an 80-dimensional phase correction vector, trained in stages (encoder first, then the phase decoder).
- **Sound-speed estimation from channel data (k-Wave simulated training):** known to suffer a large sim-to-in-vivo domain shift.
- **Curriculum learning** appears in ultrasound beamforming, but as a coarse-to-fine loss schedule. No paper was found that does a layer-by-layer anatomical curriculum for aberration correction, so it is an **untested hypothesis**, not a known-bad idea.

## 3. Architecture recommendation

- Use a **CNN**, not a plain dense network. The aberration signal lives in relationships between neighboring channels, and a dense net on flattened (channel × time) input would be huge and overfit.
- Treat the input as a (channel × time) image with 2 feature maps (RF plus envelope, or I/Q).
- Stride or pool along time only; collapse time; finish with a dense layer of N outputs and `tanh`.
- Feed receive-focused or windowed data around the arrival.
- Optional: complex-valued CNN on IQ (harder to implement); smoothness penalty on neighboring outputs; a coherence-based physics loss.
- Sanity-check against a small dense-net baseline.

## 4. Training plan

**Phase 0 (baseline, do first):** train on all conditions mixed for the same total steps and data. This is the control.

**Curriculum with replay** (same network, optimizer, and total steps; halve the learning rate at each stage start):

| Stage | Content | Mix |
|---|---|---|
| 1 | Homogeneous medium plus random phase screen | 100% new |
| 2 | Dermis + fat | 70% new, 30% stage 1 |
| 3 | + fibroglandular | 60% new, 25% stage 2, 15% stage 1 |
| 4 | + tumor (include tumor-free samples) | 50% new, rest split across earlier stages |
| 5 | Final mixed fine-tuning at low learning rate | full distribution |

- Move on by validation plateau (early stopping).
- Randomize speeds, thicknesses, noise, and speckle in every stage.
- Report validation loss per condition to see forgetting.
- Smoother alternative: one continuous run whose sampling probability gradually shifts from easy to hard conditions.
- Keep the curriculum only if it clearly beats the baseline across several random seeds.

**Labels:** per-channel delay = travel time through the true speed map minus the time at the assumed constant speed (e.g., 1540 m/s); subtract the mean; normalize to a fixed range such as [-1, 1].

**Evaluation:** delay RMSE per condition, plus image-domain metrics after correction (coherence, resolution, contrast). Test on held-out media, with some parameters slightly outside the training range. Sim-to-real gap is the main risk.

## 5. The user's k-Wave setup (from the notebook)

A one-way **beacon** experiment, not pulse-echo:

- **Grid:** 2D, dx = dy = 10 µm, 4096 × 5120 points (41 × 51 mm), PML outside.
- **Medium (`BreastMap`):** flat layers with uniform-random mean speed/density within literature ranges plus 2.5 m/s per-pixel Gaussian noise. Epidermis (~0.1 mm, 1645 m/s), dermis (~1.9 mm, 1595 m/s), adipose (85% of remaining depth for BI-RADS "B", 1440 m/s), fibroglandular (rest, 1540 m/s). 1-3 irregular tumors (1548 ± 100 m/s with speckle texture) are always placed in the adipose region.
- **Beacon:** a 200 µm square (2000 m/s, 1500 kg/m³) at x = 2048, y = 4608 (about 46 mm deep), driven by a single-pixel point source emitting a 1-cycle, unwindowed 5 MHz sine.
- **Array:** 32 elements on the skin surface, each 30 pixels (300 µm) with a 2-pixel kerf (pitch 320 µm, aperture 10.24 mm). The 30 pixel traces per element are averaged into one RF trace per element, giving `rf_data` of shape (Nt, 32).
- **Solver:** k-Wave CUDA; the notebook shows no simulation outputs yet.

## 6. Issues found in the notebook (to fix)

1. **`T_END` (30 µs) is likely too short.** The one-way travel time to 46 mm is about 31.5-32 µs, so the wave may never reach the array. Compute it per case from the geometry.
2. **"No tumours" in the markdown contradicts `build()`,** which always calls `addTumors()` (at least 1 tumor); partial builds also leave zeros in the maps. Tumor-free curriculum stages need a background fill.
3. **Almost no aberration without a tumor.** Flat layers with uncorrelated pixel noise give only a wrong average speed. Add spatially correlated speed fluctuations (about 1-5 mm correlation length) and/or wavy interfaces, and randomize the beacon position.
4. **CFL:** `makeTime(c=1540)` ignores the tumor's maximum speed (up to about 2188 m/s), giving an effective CFL of about 0.71. Likely stable, but suspect it if noise or blow-ups appear; clipping the texture would also be more physical.
5. **Cost:** about 21M grid points and about 9,200 time steps per run. Coarser grid and cropped domain help (section 8).
6. Minor: `MAX_T1_RADIUS_M` is 5 mm but its comment says 10 mm; the beacon comment says 3/4 depth while the code uses 9/10.

## 7. Training-set size

No published number exists for this problem. Starting points (stage-by-stage new samples): about 5-10k, 10-20k, 15-30k, and 20-40k for stages 1-4; stage 5 reuses data. About 50-100k total was the original suggestion, which the user said is not feasible with k-Wave.

- A "sample" is one multi-channel RF window with its delay label, not one simulation.
- Keep samples from the same medium in the same split.
- Check sufficiency with learning curves (25%, 50%, 100% of data). If training loss is far below validation loss, add more medium variety, not just more samples.
- The tumor stage needs the most diversity, with 30-40% tumor-free samples.

## 8. Reducing the cost of data generation

Speedups are estimates; benchmark a few cases first.

1. **Shrink each simulation (about 30-100× cheaper):**
   - dx = 20 µm (15 px element + 1 px kerf) is about 8× cheaper; dx = 40 µm (7 + 1 px) is about 64× cheaper but only about 3.6 points per wavelength at 10 MHz, so use a windowed pulse and validate against a 10 µm result.
   - Crop the domain laterally to about 20-25 mm plus PML.
   - Move the beacon shallower (about 15-30 mm).
   - Set `T_END` per case from the geometry.
   - Choose grid and PML sizes with small prime factors.
2. **Multiple beacons per run (about 3-5×, nearly free):** the wave equation is linear, so give each beacon its own firing delay and gate a separate window. Drop the 2000 m/s block (verify on one case) so beacons don't scatter each other.
3. **Reciprocity (optional):** simulate each of the 32 elements as a source and record the field on a grid of candidate beacon points, giving channel data for any beacon position in that region. It pays off only for more than about 30 beacon positions per medium.
4. **Cheap surrogate data for pre-training:** fast marching (e.g., scikit-fmm) on the SoS maps gives travel times to all elements in under a second; synthesize channel data by placing the pulse at those delays plus noise. Pre-train on tens of thousands, then fine-tune on true k-Wave data. Labels are measured arrival minus the analytic 1540 m/s straight-line time, with the mean removed.
5. **Free augmentation:** mirror the medium (reverses channel order and labels), add a random smooth phase screen at the array (add the same delays to the labels), vary noise, gain, and bandpass. Never validate or test on augmented data.
6. **Ask less of the data:** feed a short window (about 2 µs, downsampled to about 40 MHz), normalize per sample, use a small CNN, and optionally predict about 6-10 smooth basis coefficients instead of 32 free delays.

**Realistic target (a guess, not a published number):** about 2-5k true k-Wave samples (from roughly 500-1,500 runs with multiple beacons each), plus tens of thousands of surrogate samples for pre-training, plus augmentation. Split train/validation/test by medium.

## 9. Suggested next step

Write a dataset-generation script that:

- randomizes stage (with and without tumor), layer parameters, correlated speed texture, and beacon position;
- uses the coarser grid, cropped domain, and per-case `T_END`;
- fires multiple beacons per run;
- saves downsampled windowed RF plus mean-removed normalized delay labels.
