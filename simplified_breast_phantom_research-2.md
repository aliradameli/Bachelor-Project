# Simplified Acoustic Reference for a 2D Homogeneous Layered Breast Phantom

## 1. Scope and Modeling Objective

This document defines a simplified two-dimensional acoustic breast phantom for ultrasound simulation. The phantom represents the breast as a small number of homogeneous tissue regions and an optional invasive ductal carcinoma (IDC) inclusion.

The objective is to retain the acoustic differences between the principal tissue compartments while avoiding unnecessary anatomical complexity. The model is therefore **layered and homogeneous**, not a detailed anatomical reconstruction.

The computational domain is a Cartesian grid of dimensions \((N_x,N_y)\), with lateral and axial sampling intervals \(dx\) and \(dy\). Its axial depth is

\[
D=N_y\,dy.
\]

For the current model, the maximum depth is **60 mm**. The depth is measured from the anterior skin surface. The domain represents breast tissue only and does not extend into the chest wall or thorax.

### 1.1 Included regions

The phantom contains exactly four background tissue regions and one optional pathological inclusion:

1. **Epidermis** — homogeneous outer skin layer.
2. **Dermis** — homogeneous inner skin layer beneath the epidermis.
3. **Adipose tissue** — one homogeneous fat compartment beneath the skin.
4. **Fibroglandular tissue** — one homogeneous compartment beneath/within the adipose region.
5. **IDC tumor** — an optional inclusion located entirely inside the fibroglandular compartment.

The tumor is not a fifth background layer; it is an inclusion that replaces the background acoustic properties within its own mask.

### 1.2 Explicit exclusions

The following structures and effects are outside the scope of this phantom and must not be generated:

- Cooper's ligaments, fibrous septa, connective-tissue strands, and collagen fibers.
- Fat lobules or subdivisions of the adipose compartment.
- Lactiferous ducts, branching ducts, blood vessels, and terminal ductal lobular units (TDLUs).
- Lobules or any internal anatomical subdivisions of fibroglandular tissue.
- Internal macro-scale tissue texture or spatially varying background acoustic properties in the homogeneous baseline (an optional heterogeneous experimental mode is specified separately in Section 6.1).
- Retromammary fat as a separate layer or compartment.
- Retromammary fascia, pectoral muscles, ribs, intercostal muscles, pleura, lungs, and all other chest-wall or intrathoracic structures.
- Gel standoff or an external coupling-medium region in the breast tissue map.
- DCIS, fibroadenoma, cysts, microcalcifications, peritumoral halos, and desmoplastic infiltration.
- Acoustic attenuation and shear-wave elasticity.

No fibers, strands, ducts, vessels, lobules, or other internal anatomical patterns may appear in either the adipose or fibroglandular compartment.

---

## 2. Tissue Geometry and Layer Construction

### 2.1 Layer order

Along the axial direction, the background anatomy is represented in the following order:

\[
\text{Epidermis}
\rightarrow
\text{Dermis}
\rightarrow
\text{Adipose}
\rightarrow
\text{Fibroglandular}.
\]

The epidermis and dermis are modeled as separate homogeneous skin layers. Beneath the dermis, the model contains one adipose compartment and one fibroglandular compartment. The fibroglandular compartment occupies the remaining modeled breast region according to the selected geometry and composition.

There is no separate posterior fat layer. The posterior boundary of the computational domain is simply the end of the modeled breast region.

### 2.2 Layer boundaries

The layer boundaries may vary smoothly in the lateral direction to avoid an unrealistically flat, perfectly horizontal geometry. Such variation applies only to the **shape and position of the interfaces**. It must not create internal texture or spatial variation in the acoustic properties of a tissue compartment.

The layer order must remain valid at every lateral position:

- Epidermis remains outside the dermis.
- Dermis remains between epidermis and adipose.
- Adipose and fibroglandular regions remain distinct.
- No layer may have zero or negative thickness.
- The tumor must remain entirely within the fibroglandular mask.

In the homogeneous baseline, any geometric variation should be low-frequency and controlled by explicit parameters; it must not be implemented using a Gaussian random field applied to the acoustic property maps. An optional macro-scale heterogeneous mode is specified separately in Section 6.1 and must remain disabled for homogeneous-baseline experiments.

### 2.3 Skin thickness

The supplied literature summary reports the following approximate skin thicknesses:

| Skin component | Reported thickness | Evidence/source |
|---|---:|---|
| Epidermis | \(0.104 \pm 0.019\) mm | Wang et al. (2025) |
| Dermis | \(1.85 \pm 0.52\) mm | Wang et al. (2025) |

These values are reference measurements, not mandatory fixed values for every realization. The epidermis is substantially thinner than the dermis and may be sub-pixel at common ultrasound simulation grid spacings. If it cannot be represented by at least one grid cell, the implementation must document the chosen numerical treatment rather than silently increasing its physical thickness.

### 2.4 Domain depth

The current model is limited to a maximum axial depth of 60 mm. A 40 mm domain may be used for a shallower/compressed geometry, while a 60 mm domain provides the maximum supported depth in this specification.

The 80 mm and 100 mm depth classes from the source research are not part of this version of the model.

---

## 3. Acoustic Tissue Properties

### 3.1 Baseline acoustic parameters

The following values are the baseline values reported in the supplied research summary. They are suitable as initial modeling values, but their evidence provenance and measurement conditions must be retained in the implementation documentation.

| Region | Speed of sound, \(c\) (m/s) | Density, \(\rho\) (kg/m³) | Approx. impedance, \(Z=\rho c\) (MRayl) | Reference |
|---|---:|---:|---:|---|
| Epidermis | \(\approx 1645\)* | \(\approx 1150\)* | \(\approx 1.89\)* | Moran et al. (1995), acoustic proxy; thickness from Wang et al. (2025) |
| Dermis | \(\approx 1595\)* | \(\approx 1100\)* | \(\approx 1.75\)* | Moran et al. (1995), acoustic proxy; thickness from Wang et al. (2025) |
| Adipose tissue | \(1440.2 \pm 20.9\) | \(911 \pm 53\) | \(\approx 1.31\) | Li et al. (2022); Pawlowska et al. (2022) |
| Fibroglandular tissue | \(1540 \pm 15\) | \(1041 \pm 45.3\) | \(\approx 1.60\) | Li et al. (2022); Pawlowska et al. (2022) |
| IDC tumor | \(1548 \pm 10.3\) | \(945 \pm 20\) | \(\approx 1.47\) | Li et al. (2022); density traceable in that compilation to Sanchez et al. (2017) |

\* The epidermal and dermal acoustic values are proxy/legacy values in the supplied reference, not a directly comparable modern in-vivo parameter set. They should be treated as provisional. Do not imply that their evidence quality is equivalent to the Li et al. (2022) bulk-tissue values.

The impedance values are derived from \(Z=\rho c\). If \(c\) is in m/s and \(\rho\) is in kg/m³, \(Z\) is in Rayl; divide by \(10^6\) to express it in MRayl.

### 3.2 Homogeneity rule

Within each phantom realization, each tissue region receives one constant sound-speed value and one constant density value. In the simplest deterministic configuration, the tabulated means are used directly.

If a later experiment samples tissue properties from reported distributions, one value must be sampled per tissue compartment per realization and then applied uniformly throughout that compartment. Pixel-wise sampling is not permitted in this homogeneous model.

### 3.3 Conflicting IDC density measurements

The supplied research identifies a disagreement between the IDC density value compiled by Li et al. (2022), approximately \(945 \pm 20\) kg/m³, and the \(1070\) kg/m³ value reported by Pawlowska et al. (2022).

This disagreement must remain explicit. Do not select a higher tumor density merely to force positive impedance contrast with fibroglandular tissue. For a baseline reproducing the Li et al. parameter set, use the Li-reported value and document its provenance. If the alternative Pawlowska value is tested, treat it as a separate sensitivity-analysis configuration rather than blending the two sources.

Likewise, do not assume that IDC must always have higher sound speed, density, or impedance than the surrounding fibroglandular tissue.

### 3.4 Measurement consistency

Values obtained under different measurement conditions (for example, ex-vivo measurements and in-vivo measurements) should not be mixed without an explicit justification. The Li et al. (2022) values can serve as a consistent baseline set for the bulk tissue compartments, while in-vivo measurements such as Bezek et al. (2025) and Anzola et al. (2025) may be used as external validation references where the measured quantities and modalities are comparable.

Manufactured tissue-mimicking materials must not be substituted for native human tissue properties without a separate material-specific model [2].

---

## 4. Early-Stage IDC Tumor Geometry and Modeling

### 4.1 Pathology and stage scope

IDC is the only lesion type included in this phantom. The model may contain zero, one, or multiple IDC inclusions. DCIS, fibroadenoma, cysts, and other benign or malignant lesion classes remain excluded.

For a strictly T1-focused simulation, the maximum invasive tumor dimension is 20 mm. The T1 size categories are:

- T1mi: no greater than 1 mm.
- T1a: greater than 1 mm and no greater than 5 mm.
- T1b: greater than 5 mm and no greater than 10 mm.
- T1c: greater than 10 mm and no greater than 20 mm.

These are staging categories, not population prevalence weights. A size distribution must be selected according to the intended cohort and stage definition.

### 4.2 Tumor location and depth

The supplied UST research reports that 95% of malignant masses (74/78) were located at or adjacent to the fat–glandular interface (FGI) [P]. This is a cohort observation about lesion localization; it is not evidence that every tumor must cross the interface.

The same research reports a sonographic tumor-to-skin distance of \(8.6\pm4.4\) mm (\(n=130\)) and a tumor-to-nipple distance of \(41.1\pm30.0\) mm [P]. For a depth-sampling experiment, the tumor-to-skin distance may be modeled using a left-truncated normal distribution:

\[
d_{\mathrm{skin}}\sim\mathcal{N}(8.6\ \mathrm{mm},(4.4\ \mathrm{mm})^2),
\]

subject to the geometric constraints that the complete lesion remains at least 3 mm below the skin and above the posterior exclusion boundary \(z=D-t_{\mathrm{rm}}\). Here, \(t_{\mathrm{rm}}\) denotes the chosen posterior reserve, if one is defined by the experiment. Do not scale lesion depth proportionally with total breast depth \(D\); the supplied research attributes larger breast dimensions primarily to expansion of the deep posterior lesion-free region [A].

**Compatibility with this simplified phantom:** the baseline geometric rule in this document remains that every IDC mask is fully contained within the fibroglandular compartment. Therefore, the reported 95% FGI localization is retained as a clinical placement statistic, but it must not be implemented by allowing the tumor mask to enter adipose tissue. If a future version explicitly models interface-crossing lesions, that is a separate geometry change and must be documented as such. A tumor-center sampling rule and a complete-mask containment rule must not be conflated.

### 4.3 Tumor size distribution

The supplied research distinguishes screening-detected and symptomatic malignant cohorts [P]/[A]:

| Cohort | Reported diameter information | Interpretation |
|---|---:|---|
| Screening-detected malignant lesions | Mean approximately 13–16 mm; reported range 5–36 mm | Cohort-level distribution; includes lesions larger than T1 |
| Symptomatic malignant lesions | \(31\pm16\) mm | Not representative of a T1-only cohort |

A truncated log-normal distribution is proposed for screening-detected malignant diameters, with its parameters fitted to the selected cohort data rather than guessed. The reported 5–36 mm range must not be silently converted into a T1 range.

For **strict T1 simulations**, use the screening-derived distribution only after conditioning/truncating it to the interval \((0,20]\) mm and report the resulting distribution after truncation. Do not claim that its post-truncation mean remains 13–16 mm unless that is verified by recalculation. For simulations representing the broader screening-detected malignant cohort, the reported 5–36 mm range may be retained, but such a cohort is not T1-only. The symptomatic-cohort value should be used only when that cohort is intentionally modeled.

The supplied research notes that 20.6% of IDCs in Gity et al. (2021) exceeded 20 mm. This supports avoiding a universal 20 mm cap for all IDC simulations, but it does not remove the 20 mm staging limit for a strictly T1 phantom [P].

### 4.4 Non-elliptical contour generator

Generate lesion contours in polar coordinates before applying depth-to-lateral anisotropy scaling \(\eta\) and random orientation \(\psi\). The supplied Generator A formulation is:

\[
r(\theta)=R_0\left[1+\sum_{k=2}^{K}\alpha k^{-p}u_k\cos(k\theta+\phi_k)\right]
+R_0\sum_{j=1}^{n_{\mathrm{sp}}}h_j
\exp\left(-\frac{\Delta\theta_j^2}{2w^2}\right).
\]

where:

- \(u_k\sim U(0.5,1)\),
- \(\phi_k\sim U(0,2\pi)\),
- \(h_j=h\,U(0.5,1)\),
- spicule angles \(\theta_j\sim U(0,2\pi)\),
- \(\Delta\theta_j\) is the wrapped angular distance from \(\theta\) to \(\theta_j\),
- \(R_0\) is the reference radius.

The contour must satisfy \(r(\theta)\geq0.2R_0\) and must be checked for self-intersection after rasterization. Apply \(\eta\) and \(\psi\) as geometric transformations after generating the polar contour. Generator A is the selected approach for this simplified model.

The supplied Generator B, a stiffness-biased growth process seeded at a TDLU and shaped around Cooper's septa, is **excluded** because TDLUs and Cooper's ligaments are not represented in this phantom.

### 4.5 Morphology calibration targets

The supplied research proposes solidity \(A/A_{\mathrm{convex}}\), rather than perimeter-sensitive convexity, as the calibration metric [C]. Its reported clinical benchmarks are:

| Morphology class | Supplied generator settings | Reported/target solidity |
|---|---|---:|
| Irregular carcinoma, no spicules | \(\alpha\in[0.25,0.35]\), \(p=1.0\), \(K=10\) | 0.928–0.961 |
| Spiculated IDC | \(\alpha=0.10\), \(K=10\), \(n_{\mathrm{sp}}=8\), \(h=0.35\), \(w=0.12\) | \(0.884\pm0.027\) |

The supplied research also lists smooth/oval cyst and lobulated fibroadenoma calibration settings. Those classes are not reproduced here because cysts and fibroadenomas are outside the pathology scope of this phantom. The values above are calibration targets, not guaranteed outputs of a particular rasterizer; validate them using the actual pixel grid and contour implementation. The original clinical datasets and parameter definitions should be checked before treating these values as validated population targets.

### 4.6 Tumor acoustic assignment

The tumor is assigned its own constant \(c\) and \(\rho\) values. These replace the background fibroglandular values only inside the tumor mask. No peritumoral halo, desmoplastic region, collagen-rich rim, microcalcification, or surrounding transition compartment is generated.

### 4.7 Multiple tumors and placement reporting

Multiple tumors may be generated if requested. Tumor masks must not overlap. Every tumor must satisfy the selected containment rule within the fibroglandular region and remain inside the modeled breast domain. The implementation should record the requested count, successfully placed count, placement attempts, and whether placement was fully successful. It must not silently report the requested count when fewer tumors were actually placed.

---

## 5. BI-RADS Composition Control

### 5.1 Area-fraction targets

BI-RADS composition is represented by the global area fraction of the two main breast compartments: adipose and fibroglandular tissue.

| BI-RADS composition | Target adipose area fraction | Target fibroglandular area fraction |
|---|---:|---:|
| A — Almost entirely fatty | 95% | 5% |
| B — Scattered fibroglandular | 85% | 15% |
| C — Heterogeneously dense | 66% | 34% |
| D — Extremely dense | 40% | 60% |

These values are approximate modeling targets based on the supplied reference summary. They are not universal patient-specific measurements.

### 5.2 Application to the simplified phantom

BI-RADS controls only the relative area of the adipose and fibroglandular compartments. It must not create additional tissue classes or internal anatomical structures.

The epidermis and dermis are skin layers and should not be counted as adipose or fibroglandular area when calculating the BI-RADS target fraction. Tumor pixels should also be excluded from the background composition calculation or assigned to their host fibroglandular compartment for that calculation; the chosen convention must be stated and used consistently.

Because the geometry is discretized, the achieved area fraction may differ slightly from the target. The implementation should report both the requested target and the achieved fraction, together with the absolute error.

### 5.3 Interpretation

BI-RADS composition is a geometric composition control in this model. It is not a model of internal glandular anatomy, fibrous tissue distribution, or spatially varying acoustic texture.

The in-vivo bulk sound-speed values reported by Bezek et al. (2025) may be used as external validation references, but a simple area-weighted average of the two tissue sound speeds should not be assumed to reproduce a clinical path-averaged measurement exactly. Measurement modality and averaging method matter.

---

## 6. Tissue Heterogeneity, Micro-Scale Scatterers, and Ultrasound Noise

This section distinguishes two different spatial scales and a separate signal-noise stage:

1. **Macro-scale parenchymal heterogeneity:** spatially correlated variations in the tissue-property maps.
2. **Micro-scale pulse-echo scatterers:** sub-wavelength point scatterers used to synthesize speckle in RF/ultrasound signals.
3. **Electronic/additive signal noise:** noise added to simulated RF data or images, not to the phantom tissue maps.

### 6.1 Macro-scale parenchymal heterogeneity (optional mode)

The supplied research proposes independent zero-mean Gaussian random fields \(\delta c(x)\) and \(\delta\rho(x)\) over the adipose and fibroglandular masks [P]. Their isotropic Gaussian covariance kernel is:

\[
C(r)=\sigma^2\exp\left(-\frac{r^2}{2\ell^2}\right),
\qquad \ell=0.21\ \mathrm{mm}.
\]

The supplied standard deviations are:

| Tissue | \(\sigma_c\) (m/s) | \(\sigma_\rho\) (kg/m³) | Constraint in supplied formulation |
|---|---:|---:|---|
| Adipose | 28.8 | 18.22 | Truncate each field at \(\pm0.9\sigma\) |
| Fibroglandular | 30.4 | 20.82 | Clamp resulting properties to the source Table 2 minimum–maximum bounds |

The fields are independent of one another and are applied only inside their corresponding tissue masks. The perturbed maps would be formed as \(c(x)=c_0+\delta c(x)\) and \(\rho(x)=\rho_0+\delta\rho(x)\), subject to the stated clipping rules. The exact numerical minimum–maximum bounds for fibroglandular properties must be taken from the cited source table; they must not be invented from the mean and standard deviation.

The apparent spatial scale depends on grid spacing. At \(dx=0.20\) mm, \(\ell\approx1\) pixel; at \(dx=0.05\) mm, \(\ell\approx4.2\) pixels. Thus, the same physical correlation length appears nearly pixel-scale at the coarser grid and more spatially resolved at the finer grid.

**Compatibility warning:** enabling these Gaussian random fields makes adipose and fibroglandular acoustic-property maps spatially heterogeneous. This is incompatible with the strict homogeneous-compartment baseline defined in Sections 1–3. Therefore, macro-scale heterogeneity must be an explicit optional experimental mode, disabled in the homogeneous baseline. Do not describe a realization with these fields enabled as strictly homogeneous.

### 6.2 Micro-scale pulse-echo scatterers

For full-wave pulse-echo simulations, the supplied research proposes populating solid tissue compartments with sub-wavelength point scatterers at approximate spatial density:

\[
n_s\approx\frac{2}{\lambda^2},
\qquad \lambda=\frac{c}{f},
\]

where \(c\) is the local background sound speed, \(f\) is the selected center frequency, and \(\lambda\) is the corresponding wavelength. For a grid cell with area \(A_p=dx\,dy\), a Poisson count can be used:

\[
N_p\sim\operatorname{Poisson}(n_s A_p).
\]

The scatterer locations are sampled within their host cells. The supplied formulation assigns a random scatterer amplitude and a \(\pm3\%\) random perturbation in scatterer mass density:

\[
\rho_s=\rho_{\mathrm{host}}(1+\epsilon),
\qquad \epsilon\sim U(-0.03,0.03).
\]

The perturbation belongs to the scatterer representation used by the wave/signal simulator. It must not overwrite the homogeneous host-tissue density map. Store at least the scatterer coordinates, amplitude, density perturbation (or scatterer density), host label, and frequency/wavelength convention separately from the base tissue maps.

The supplied research excludes scatterers from simple cyst interiors to preserve anechoic cyst appearance. Cysts are not part of the current phantom, so this exclusion rule is not otherwise active. Scatterers may be generated in the represented solid tissue compartments, including the IDC inclusion, if that is the intended signal-scattering assumption.

The density rule \(2/\lambda^2\) is an approximate modeling prescription, not a universal biological scatterer density. The implementation must document its units, frequency, wavelength convention, and whether the density is interpreted per unit area in the 2D model.

### 6.3 Separation of scatterers from acoustic maps

Micro-scale scatterers must be stored separately. Their generation must not modify:

- `sos_map`
- `rho_map`
- `label_map`

This separation preserves the base tissue segmentation and material properties while allowing the later pulse-echo solver to use discrete scatterers. Repeated builds with the same seed should reproduce the same scatterer realization.

### 6.4 Additive electronic noise

Additive Gaussian noise or other receiver/electronic noise is not part of phantom geometry or tissue-property generation. If required, add it as a separate stage after RF signal synthesis (or at a clearly specified acquisition stage). Its amplitude/SNR, distribution, and insertion point must be explicit. It must never modify the tissue geometry, segmentation, base sound-speed map, or base density map.

### 6.5 Modeling-mode summary

| Mode | Changes `sos_map` / `rho_map`? | Creates discrete scatterers? | Intended use |
|---|---|---|---|
| Homogeneous baseline | No spatial variation within each tissue | Optional | Baseline phantom and controlled comparisons |
| Macro-scale heterogeneity | Yes, via correlated \(\delta c\) and \(\delta\rho\) fields | Optional | Texture/heterogeneity sensitivity experiments |
| Micro-scale speckle | No | Yes | Full-wave pulse-echo speckle synthesis |
| Additive signal noise | No | No | Receiver/acquisition noise after signal synthesis |

Macro-scale random fields and micro-scale point scatterers are not interchangeable. The former perturb spatial material-property maps; the latter provide discrete scattering sources for pulse-echo simulation.

---

## 7. Numerical Representation and Validation

### 7.1 Map dimensions and axes

All tissue maps have shape \((N_x,N_y)\):

- Axis 0: lateral position.
- Axis 1: axial depth.
- \(dx\): lateral grid spacing.
- \(dy\): axial grid spacing.
- \(D=N_y\,dy\): total modeled depth.

The segmentation map must distinguish the epidermis, dermis, adipose tissue, fibroglandular tissue, and IDC tumor using separate labels. The two skin layers must not be merged if they are intended to have different acoustic properties.

### 7.2 Required validation checks

Before passing the phantom to a wave-propagation solver, verify:

1. The map dimensions match \((N_x,N_y)\).
2. The axial domain depth does not exceed 60 mm.
3. The four background tissue regions are the only background tissue labels.
4. No labels or structures exist for ligaments, ducts, vessels, lobules, retromammary fat, chest wall, ribs, or muscle.
5. Every pixel in the breast domain belongs to one valid background region or to an allowed IDC inclusion.
6. Epidermis, dermis, adipose, and fibroglandular layers preserve their intended order.
7. Every layer has positive thickness wherever it is present.
8. Every tumor is fully contained within the fibroglandular mask.
9. Tumors do not overlap.
10. Tumor masks do not intersect the skin layers, adipose region, or posterior boundary.
11. The requested and achieved BI-RADS adipose area fractions are reported.
12. Micro-scale scatterers, if generated, are stored separately and do not change the base acoustic or segmentation maps.
13. Macro-scale Gaussian fields, if enabled, are applied only in the explicitly selected heterogeneous mode and obey the stated clipping/bounds.
14. Additive signal noise, if used, is applied after signal synthesis and never modifies phantom maps.
15. Repeating a build with the same seed produces identical geometry, maps, tumor masks, macro fields (if enabled), and scatterer realization.

### 7.3 Noise

Additive Gaussian noise is not part of phantom construction. If required, it must be applied separately to a simulated signal or image using a standalone signal-processing utility. It must never modify the tissue geometry, segmentation, sound-speed map, or density map.

---

## 8. Final Modeling Specification

The final phantom is a 2D, breast-only, homogeneous layered acoustic model with:

- Two separate homogeneous skin layers: epidermis and dermis.
- One homogeneous adipose compartment.
- One homogeneous fibroglandular compartment.
- Optional IDC tumor inclusion(s), with explicit and potentially irregular contours.
- BI-RADS A–D composition control through adipose/fibroglandular area fractions.
- Early-stage IDC geometry using cohort-aware size/depth sampling and non-elliptical polar/Fourier contours.
- Optional micro-scale point scatterers stored independently for pulse-echo speckle synthesis.
- Optional macro-scale Gaussian-field heterogeneity as a separate, non-homogeneous experimental mode.
- Optional additive receiver noise applied only to synthesized signals.
- A maximum modeled depth of 60 mm.
- No macro-scale Gaussian random-field heterogeneity in the homogeneous baseline; this is available only as a separate optional experimental mode.
- No internal anatomical fibers, strands, ducts, vessels, lobules, or other substructures.
- No separate retromammary fat compartment and no chest-wall or thoracic structures.

The governing principle is to keep the background tissue compartments spatially homogeneous while allowing controlled variation in layer geometry, BI-RADS composition, and the geometry of the IDC inclusion(s).

---

## 9. References

The references below are retained because they support the tissue properties, skin thickness, tumor characteristics, BI-RADS composition, morphology, or scatterer modeling discussed in this simplified specification. References from the original research that concern excluded structures or excluded lesion classes are not included as modeling requirements.

1. **Anzola, M. L., Alberico, D., Yip, J., Wiskin, J., Malik, B., Dinu, R., Curpen, B., Oelze, M. L., & Czarnota, G. J. (2025).** Quantitative volumetric analysis using 3D ultrasound tomography for breast mass characterization. *Tomography*, 11(10), 111. https://doi.org/10.3390/tomography11100111

2. **Aldehani, W., Jawali, A., Savaridas, S. L., Huang, Z., & Manfredi, L. (2025).** Tissue-mimicking materials for breast ultrasound elastography phantoms: a systematic review. *Polymers*, 17(4), 521. https://doi.org/10.3390/polym17040521

3. **Bezek, C. D., Farkas, M., Schweizer, D., Kubik-Huch, R. A., & Goksel, O. (2025).** Breast density assessment via quantitative sound-speed measurement using conventional ultrasound transducers. *European Radiology*, 35(3), 1490–1501. https://doi.org/10.1007/s00330-024-11335-w

4. **Gity, M., Jafari, M., Olfatbakhsh, A., Rezaei Kalantari, K., Hashemi, E., & Sari, F. (2021).** Assessment of ultrasound features and BI-RADS categories of malignant breast masses in women ≤ 40. *Archives of Iranian Medicine*, 24(5), 383–389. https://doi.org/10.34172/aim.2021.55

5. **Li, F., Villa, U., Park, S., & Anastasio, M. A. (2022).** 3-D stochastic numerical breast phantoms for enabling virtual imaging trials of ultrasound computed tomography. *IEEE Transactions on Ultrasonics, Ferroelectrics, and Frequency Control*, 69(1), 135–146.

6. **Littrup, P. J., Duric, N., Sak, M., et al. (2021).** The fat–glandular interface and breast tumor locations. *Journal of Breast Imaging*. https://doi.org/10.1093/jbi/wbab032

7. **Moran, et al. (1995).** Legacy source for epidermal and dermal acoustic proxy values, as cited in the supplied research summary. Full bibliographic details should be verified before formal publication.

8. **Pan, H., Shi, C., Zhang, Y., & Zhong, Z. (2024).** Artificial intelligence-based classification of breast nodules: a quantitative morphological analysis of ultrasound images. *Quantitative Imaging in Medicine and Surgery*, 14(5), 3381–3392. https://doi.org/10.21037/qims-23-1652

9. **Pawlowska, A., Zolek, N., & Litniewski, J. (2022).** Simulations of acoustic wave propagation in the breast with tumors using a modified VICTRE phantom. *IEEE International Ultrasonics Symposium (IUS)*.

10. **Sanchez, et al. (2017).** Source of the IDC density value inherited by the Li et al. (2022) compilation, as identified in the supplied research summary. Full bibliographic details should be verified before formal publication.

11. **Shao, S., Yao, M., Li, C., Li, X., Wang, J., Chen, J., Zheng, Y., & Wu, R. (2023).** Ultrasound features for prediction of long-term outcomes of women with primary breast cancer < 20 mm. *Frontiers in Oncology*, 13, 1103397. https://doi.org/10.3389/fonc.2023.1103397

12. **Wang, Y., Tian, M., Guo, R., Du, F., Qiu, L., & Tang, Y. (2025).** Quantification of normal skin thickness using very high-frequency ultrasound: a clinical study in Chinese adults. *Quantitative Imaging in Medicine and Surgery*, 15(6), 5218–5231. https://doi.org/10.21037/qims-2024-2637

13. **Zhang, Q., Zhang, Q., Liu, T., Bao, T., Li, Q., & Yang, Y. (2022).** Development and external validation of a simple-to-use dynamic nomogram for predicting breast malignancy based on ultrasound morphometric features. *Frontiers in Oncology*, 12, 868164. https://doi.org/10.3389/fonc.2022.868164

### Reference-use note

The numerical values in this document are transcribed from the research summary supplied for this modeling task. Before using them in a thesis, publication, or quantitative validation study, verify each value against the original paper, including its measurement modality, sample population, temperature, and whether the value is measured directly or inherited from another source. In particular, verify the legacy skin acoustic proxies and the provenance of the IDC density value. The simplified architecture is a modeling decision; it should not be presented as a claim that real breast tissue lacks the excluded anatomical structures.
