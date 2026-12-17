# Research Proposal: Deep Learning for Phase Aberration Estimation and Correction in Ultrasound Imaging

## 1. Abstract / Executive Summary

Phase aberration, caused by spatial variations in the speed of sound within biological tissues (e.g., fat, muscle, fascia, and connective tissue layers), is a primary physical limitation degrading the spatial resolution, contrast, and diagnostic reliability of medical ultrasound imaging. Conventional delay-and-sum (DAS) beamformers assume a uniform speed of sound ($c_0 = 1540\text{ m/s}$), leading to misaligned wavefronts, broadened mainlobes, elevated sidelobes, and reduced speckle coherence.

This research proposes a **supervised deep learning framework** to estimate true element-wise phase aberration profiles directly from raw, backscattered radio-frequency (RF) echo data obtained via plane-wave transmission. By establishing a rigorously paired acoustic simulation pipeline—combining **beacon-only emissions** in homogeneous and heterogeneous media for exact ground-truth delay extraction with **plane-wave echo acquisitions** in the same heterogeneous media for realistic network inputs—we eliminate the need for physical point sources or iterative optimization during inference. Once trained, the neural network will predict arrival time delays for 32- and 64-element linear transducer arrays in real time, enabling adaptive beamforming that restores image quality in challenging acoustic environments.

---

## 2. Background & Motivation

### 2.1 The Physics of Phase Aberration
In pulse-echo ultrasound, acoustic waves propagate from a transducer array into the tissue, scatter off microscopic impedance inhomogeneities, and return to the array. When the sound speed $c(\mathbf{r})$ varies spatially, the acoustic travel time $t$ from a point $\mathbf{r}_s$ to transducer element $i$ located at $\mathbf{r}_i$ deviates from the homogeneous model:

$$t_{\text{het}}(\mathbf{r}_s, \mathbf{r}_i) = \int_{\gamma_i} \frac{ds}{c(\mathbf{r})} \neq \frac{\|\mathbf{r}_s - \mathbf{r}_i\|}{c_0} = t_{\text{hom}}(\mathbf{r}_s, \mathbf{r}_i)$$

where $\gamma_i$ represents the acoustic ray path (accounting for refraction under Fermat's principle). The resulting **phase aberration (arrival time error)** at element $i$ is defined as:

$$\Delta t_i = t_{\text{het}}(\mathbf{r}_s, \mathbf{r}_i) - t_{\text{hom}}(\mathbf{r}_s, \mathbf{r}_i)$$

In clinical scenarios (such as abdominal, breast, or transcranial imaging), these delays routinely reach $20\text{--}100\text{ ns}$ or more, which represents a significant fraction of—or even exceeds—an acoustic cycle at diagnostic frequencies ($2\text{--}10\text{ MHz}$).

### 2.2 Limitations of Existing Correction Methods
Traditional phase aberration correction techniques generally fall into two categories:
1. **Cross-Correlation Based Methods (e.g., Flax & O'Donnell):** Estimate relative delays between adjacent channels. While effective for moderate aberrations, they suffer from phase wrapping, low signal-to-noise ratio (SNR) degradation, and error accumulation across the aperture.
2. **Image-Quality Optimization / Coherence-Based Methods (e.g., maximizing speckle brightness or short-lag spatial coherence):** Require iterative forward/backward evaluations or expensive matrix decompositions, rendering them computationally prohibitive for high-frame-rate plane-wave imaging.

### 2.3 Deep Learning Opportunity
Recent advances in scientific machine learning demonstrate that deep neural networks can learn inverse acoustic mappings directly from raw channel data. By framing aberration estimation as a supervised regression problem—mapping plane-wave RF echoes directly to beacon-derived ground-truth delays—a trained network can perform single-pass, real-time estimation without relying on iterative heuristics or unrealistic physical beacons at test time.

---

## 3. Research Objectives

1. **Develop a Paired Acoustic Simulation Pipeline:** Implement a reproducible simulation framework for both **32-element** and **64-element** linear transducer arrays that generates strictly paired data: raw plane-wave backscattered RF echoes and exact ground-truth arrival time delays derived from point-source (beacon) emissions.
2. **Build a Diverse Aberrating Tissue Library:** Model a wide range of physiologically realistic heterogeneous speed-of-sound maps (including layered tissue, near-field phase screens, and randomized 2D spatial fluctuations) to ensure generalization.
3. **Design and Train a Deep Neural Network:** Architect and optimize a neural network tailored for multi-channel temporal RF signals to accurately predict element-wise arrival delays $\Delta \hat{t}_i$.
4. **Quantitatively Validate Estimation Accuracy and Image Quality:** Benchmark delay estimation error and evaluate downstream improvements in reconstructed B-mode ultrasound images using standard contrast, resolution, and coherence metrics against uncorrected DAS beamforming.

---

## 4. Methodology: Training Data Generation Pipeline

A core innovation of this proposal is the **two-step paired simulation strategy**. For every unique tissue realization $k \in \{1, \dots, K\}$, two separate acoustic simulations are conducted using the exact same spatial geometry and speed-of-sound map $c^{(k)}(\mathbf{r})$, using a 32- or 64-element linear transducer array.

```
Tissue Realization k: Heterogeneous Map c_het(r) + Homogeneous Reference c_0
 │
 ├──► [Step 1: Ground Truth Generation]
 │      ├── Beacon-only emission (no plane wave) in Homogeneous medium ──► RF_beacon_hom
 │      ├── Beacon-only emission (no plane wave) in Heterogeneous medium ──► RF_beacon_het
 │      └── Cross-Correlation / Peak Tracking ──► Target Delays Y = [Δt_1, Δt_2, ..., Δt_N]
 │
 └──► [Step 2: Input Data Generation]
        ├── Remove beacon from Heterogeneous medium
        ├── Plane-wave transmit (0° or steered) with N-element array
        └── Record backscattered RF echoes ──► Network Input X (Dimensions: N × T)
```

### 4.1 Step 1: Ground Truth Generation (Target Output $Y$)
To isolate the exact, unambiguous acoustic travel-time distortion introduced by the aberrating medium without interference from diffuse scattering or transmit focusing errors:
* **Source Configuration:** A single isotropic point source (beacon) is placed at a known target coordinate $\mathbf{r}_b$ inside the imaging domain. **No plane wave is transmitted** by the array.
* **Paired Acoustic Runs:**
  1. **Homogeneous Reference Run:** The beacon emits a broadband pulse inside a uniform medium with constant speed of sound $c_0 = 1540\text{ m/s}$. The received RF signals on the $N$ transducer elements ($N = 32$ or $64$) are recorded as $s_{\text{hom}}(i, t)$.
  2. **Heterogeneous Run:** The identical beacon emits the same pulse inside the heterogeneous medium defined by $c^{(k)}(\mathbf{r})$. The received RF signals are recorded as $s_{\text{het}}(i, t)$.
* **Exact Delay Extraction:** For each transducer element $i \in \{1, \dots, N\}$, the phase aberration $\Delta t_i$ is computed by finding the temporal shift that maximizes the normalized cross-correlation (with sub-sample parabolic or spline interpolation) between the heterogeneous and homogeneous beacon waveforms:

$$\Delta t_i = \arg\max_{\tau} \int s_{\text{het}}(i, t + \tau)\, s_{\text{hom}}(i, t)\, dt$$

*(Optionally, a constant mean delay $\bar{\Delta t} = \frac{1}{N}\sum_{i=1}^N \Delta t_i$ can be subtracted to remove global piston shifts, focusing the network purely on relative phase distortions across the aperture.)*

The resulting vector $Y^{(k)} = [\Delta t_1, \Delta t_2, \dots, \Delta t_N]^T \in \mathbb{R}^N$ serves as the **ground-truth target**.

### 4.2 Step 2: Input Data Generation (Network Input $X$)
To simulate realistic clinical acquisition where no physical beacon is available inside the body:
* **Beacon Removal:** The point source at $\mathbf{r}_b$ is removed completely from the simulation grid.
* **Medium Preservation:** The exact same heterogeneous speed-of-sound map $c^{(k)}(\mathbf{r})$ and embedded point/diffuse acoustic scatterers are retained.
* **Plane-Wave Transmission:** The 32- or 64-element linear array fires an unfocused plane wave into the medium.
* **Backscattered Echo Recording:** All $N$ elements operate in receive mode to capture the backscattered RF echo signals over the temporal sampling window $T$. This forms the raw 2D channel data matrix $X^{(k)} \in \mathbb{R}^{N \times T}$, which serves as the **network input**.

### 4.3 Tissue Realization & Parameter Space
To prevent overfitting and promote robust generalization, the dataset will span diverse acoustic scenarios:
* **Array Configurations:** Separate experiments/models evaluated for $N = 32$ and $N = 64$ elements.
* **Aberrator Profiles:**
  * *Near-field phase screens* (Gaussian-filtered random delay layers mimicking subcutaneous fat).
  * *Layered anatomical phantoms* (varying thickness and inclination angles of fat/muscle layers with $c \in [1400, 1650]\text{ m/s}$).
  * *2D spatially varying velocity maps* (smooth random fields generated via Perlin noise or Gaussian random processes).
* **Data Augmentation:** Addition of realistic electronic thermal noise (white Gaussian noise at varying SNR levels, e.g., $10\text{--}30\text{ dB}$), amplitude jitter, and horizontal array flipping (with corresponding reversed delay vectors).

---

## 5. Deep Learning Architecture & Training Strategy

### 5.1 Input Preprocessing
Raw RF channel data $X^{(k)} \in \mathbb{R}^{N \times T}$ exhibits high dynamic range and rapid carrier oscillations. Preprocessing steps will include:
* **Bandpass Filtering:** Suppressing out-of-band simulation artifacts and high-frequency noise.
* **Normalization:** Per-sample zero-mean, unit-variance normalization (or RMS scaling) to ensure invariance to overall echo amplitude.
* **Time-Windowing / Alignment:** Optional cropping or geometric delay alignment around the region of interest to reduce redundant background samples while preserving relative wavefront curvature.

### 5.2 Candidate Network Architectures
Because the input consists of multi-channel 1D time-series waveforms with strong spatial correlation across adjacent transducer elements $i$:
* **2D Convolutional Neural Network (CNN) / ResNet:** Treats the channel-time matrix $(N \times T)$ as a single-channel image (or 2-channel with I/Q or Hilbert envelope components). Anisotropic convolutional kernels capture both temporal phase shifts and inter-element wavefront continuity.
* **1D/2D Hybrid Encoder with Global Context:** Combines local temporal feature extraction per channel with cross-channel attention or dilated convolutions so every element can observe global wavefront curvature across the full 32- or 64-element aperture.
* **Output Layer:** A regression head producing the continuous $N$-dimensional delay vector $\hat{Y} \in \mathbb{R}^N$.

### 5.3 Loss Function Design
A composite loss function will be investigated to balance point-wise delay accuracy with physical smoothness:

$$\mathcal{L}(Y, \hat{Y}) = \mathcal{L}_{\text{MSE}}(Y, \hat{Y}) + \lambda_1 \mathcal{L}_{\text{grad}}(Y, \hat{Y}) + \lambda_2 \mathcal{L}_{\text{zero-mean}}(\hat{Y})$$

* **$\mathcal{L}_{\text{MSE}}$ (or Huber/L1 Loss):** $\frac{1}{N} \sum_{i=1}^N (\Delta t_i - \Delta \hat{t}_i)^2$ directly minimizes arrival time error.
* **$\mathcal{L}_{\text{grad}}$ (Gradient / Smoothness Penalty):** Penalizes discrepancies in adjacent-element delay differences $\left[(\Delta t_{i+1} - \Delta t_i) - (\Delta \hat{t}_{i+1} - \Delta \hat{t}_i)\right]^2$, encouraging physically coherent wavefront profiles.
* **$\mathcal{L}_{\text{zero-mean}}$:** Optional constraint penalizing global piston offset if relative aberration is targeted.

### 5.4 Training Protocol
* **Dataset Split:** $70\%$ Training, $15\%$ Validation, $15\%$ Held-out Test Set (strictly split by *tissue realization* to prevent data leakage).
* **Optimizer:** AdamW with an initial learning rate (e.g., $10^{-3}$) and cosine annealing or ReduceLROnPlateau scheduler.
* **Regularization:** Weight decay, dropout in fully connected layers, and early stopping monitored on validation RMSE.

---

## 6. Evaluation & Validation Plan

Performance will be assessed at two distinct levels:

### 6.1 Delay Estimation Metrics (Direct Output)
* **Root Mean Square Error (RMSE):** In nanoseconds ($\text{ns}$) and wavelengths ($\lambda$) across the $N$ elements.
* **Mean Absolute Error (MAE):** Robust measure of typical element-wise error.
* **Pearson Correlation Coefficient ($r$):** Measures how accurately the *shape* of the aberration profile is recovered independently of scaling.

### 6.2 Downstream Ultrasound Image Quality Metrics
Predicted delays $\hat{Y}$ will be applied inside a Delay-and-Sum (DAS) beamformer to reconstruct B-mode images of the heterogeneous medium, and compared against **uncorrected DAS** (baseline) and **ground-truth beacon-corrected DAS** (oracle upper bound):
* **Lateral Resolution:** Full Width at Half Maximum (FWHM) of reconstructed point scatterers.
* **Contrast Ratio (CR) & Contrast-to-Noise Ratio (CNR):** Measured using embedded anechoic or hyperechoic cystic targets.
* **Generalized Contrast-to-Noise Ratio (gCNR):** Threshold-independent overlap metric for lesion detectability.
* **Speckle Coherence / Lag-One Coherence (LOC):** Measures improvement in spatial wavefront coherence across receive channels.

---

## 7. Potential Challenges & Risk Mitigation

| Challenge | Description | Mitigation Strategy |
| :--- | :--- | :--- |
| **Refraction & Multipath Effects** | Strong heterogeneities can cause secondary echoes or distorted beacon pulses, making single-delay extraction ambiguous. | Use robust cross-correlation with envelope/window gating on the direct ballistic arrival; filter out invalid extreme realizations during QC. |
| **Domain Shift (Sim-to-Real)** | Networks trained solely on noise-free simulations may degrade on experimental phantom or in vivo data. | Inject realistic colored/thermal noise, transducer bandwidth constraints, and attenuation during training; plan future fine-tuning on phantom data. |
| **Computational Cost of Data Generation** | Running full-wave 2D/3D acoustic simulations (e.g., k-Wave) for thousands of realizations can be slow. | Leverage GPU-accelerated acoustic solvers, optimize grid spacing (minimum points per wavelength), and parallelize runs across compute nodes. |


## 8. Expected Outcomes & Impact

Successfully completing this research will deliver:
1. An open, reproducible **paired simulation framework** demonstrating how beacon-derived ground truth can supervise plane-wave aberration estimation.
2. A **trained deep learning estimator** capable of predicting element-wise phase aberrations for 32- and 64-element arrays in milliseconds.
3. Quantitative evidence demonstrating improved spatial resolution and contrast in aberrated ultrasound imagery, laying the foundation for real-time adaptive beamforming in clinical and point-of-care ultrasound systems.