"""BreastMap: simplified 2D homogeneous layered acoustic breast phantom.

Implements the specification in ``simplified_breast_phantom_research.md``:

    Epidermis -> Dermis -> Adipose -> Fibroglandular (+ optional IDC inclusions)

* Every tissue compartment is spatially homogeneous (one c, one rho each).
* Only the *interfaces* vary laterally (low-frequency, explicit-parameter sinusoids,
  never a Gaussian random field on the property maps).
* BI-RADS A-D is a global adipose/fibroglandular AREA-FRACTION target.
* IDC tumors are star-shaped polar/Fourier contours, fully inside the
  fibroglandular compartment (1-pixel margin from every non-glandular
  neighbour and from the domain boundary).
* Micro-scale scatterers are stored separately and never touch the maps.

Conventions
-----------
Maps have shape (Nx, Ny); axis 0 = lateral (dx), axis 1 = depth (dy).
Pixel (i, j) is centred at (i*dx, j*dy). Row j = 0 is the anterior skin surface.
Composition convention: skin pixels are excluded; IDC pixels count as their host
(fibroglandular) compartment.
"""

import warnings

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from grid_utils import GridUnits

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
EPIDERMIS = 1
DERMIS = 2
ADIPOSE = 3
FIBROGLANDULAR = 4
IDC = 5

LABEL_NAMES = {
    EPIDERMIS: "epidermis",
    DERMIS: "dermis",
    ADIPOSE: "adipose",
    FIBROGLANDULAR: "fibroglandular",
    IDC: "idc",
}


def add_gaussian_noise(signal, noise_fraction=None, snr_db=None, seed=None):
    """Standalone additive white Gaussian noise for a SIMULATED signal / image.

    Per spec Sec. 7.3 noise is never part of phantom construction: this function
    works on an array you pass in and never touches any BreastMap map.

    Exactly one of ``noise_fraction`` / ``snr_db`` must be given:
      * ``noise_fraction``: sigma = noise_fraction * mean(|signal|)  ("noise level as a
        fraction of the average signal value", as used by Zhang, Vishnevskiy & Goksel,
        arXiv:2006.10166, who sample 2-20 %);
      * ``snr_db``: sigma = sqrt(mean(signal^2) / 10^(snr_db/10)).
    Returns a noisy copy (float64).
    """
    if (noise_fraction is None) == (snr_db is None):
        raise ValueError("give exactly one of noise_fraction or snr_db")
    sig = np.asarray(signal, dtype=np.float64)
    if noise_fraction is not None:
        if noise_fraction < 0:
            raise ValueError("noise_fraction must be >= 0")
        sigma = float(noise_fraction) * float(np.mean(np.abs(sig)))
    else:
        sigma = float(np.sqrt(np.mean(sig ** 2) / 10.0 ** (snr_db / 10.0)))
    return sig + np.random.default_rng(seed).normal(0.0, sigma, sig.shape)


class BreastMap(GridUnits):
    """2D homogeneous layered breast phantom (see module docstring)."""

    # ----------------------------------------------------------------------- #
    # Constants from the research document
    # ----------------------------------------------------------------------- #
    MAX_DEPTH_M = 60e-3

    # (speed of sound [m/s], density [kg/m^3]); tabulated means, Sec. 3.1.
    # Skin values are provisional proxy values (Moran et al. 1995).
    PROPERTIES = {
        EPIDERMIS: (1645.0, 1150.0),
        DERMIS: (1595.0, 1100.0),
        ADIPOSE: (1440.2, 911.0),
        FIBROGLANDULAR: (1540.0, 1041.0),
        IDC: (1548.0, 945.0),  # Li et al. (2022) baseline density
    }
    # Per-compartment 1-sigma uncertainty (c [m/s], rho [kg/m^3]).
    # Bulk tissue: Li et al. (2022) as tabulated in the spec (Sec. 3.1).
    # The research document gives only approximate skin values, so a 2% modelling
    # variance is applied to both skin c and rho. This is an explicit assumption,
    # not a measured skin-property uncertainty.
    # The IDC density sigma (20) is used for both density sources (Pawlowska gives none).
    # One value per compartment per realization (spec Sec. 3.2), drawn from a normal
    # truncated at +/- PROPERTY_TRUNCATION_SIGMA; c and rho are drawn independently.
    PROPERTY_STD = {
        EPIDERMIS: (32.9, 23.0),
        DERMIS: (31.9, 22.0),
        ADIPOSE: (20.9, 53.0),
        FIBROGLANDULAR: (15.0, 45.3),
        IDC: (10.3, 20.0),
    }
    PROPERTY_TRUNCATION_SIGMA = 2.0

    # Sec. 3.3: the conflicting IDC density is a separate sensitivity configuration.
    IDC_DENSITY_SOURCES = {"li": 945.0, "pawlowska": 1070.0}

    # Skin thickness (Wang et al. 2025), Sec. 2.3
    EPIDERMIS_THICKNESS_UM = 104.0
    DERMIS_THICKNESS_M = 1.85e-3

    # Explicit low-frequency interface-variation parameters (Sec. 2.2).
    # These are modelling choices (peak lateral excursion of an interface).
    DERMIS_VARIATION_M = 0.15e-3
    INTERFACE_VARIATION_M = 3.0e-3

    # Sec. 5.1: BI-RADS -> (adipose fraction, fibroglandular fraction)
    BIRADS_TARGETS = {
        "A": (0.95, 0.05),
        "B": (0.85, 0.15),
        "C": (0.66, 0.34),
        "D": (0.40, 0.60),
    }

    # Sec. 4.3: T1 staging limit (max invasive dimension 20 mm).
    T1_MIN_DIAMETER_M = 1e-3
    T1_MAX_DIAMETER_M = 20e-3

    # Tumor-size sampling models. The "size" is the TRUE extent of the ground-truth
    # mask (pathology-like). B-mode ultrasound tends to UNDERestimate T1 size
    # versus pathology (companion research, Sec. 1.4), so a clinician measuring
    # the mask on a simulated B-mode image may read a smaller value.
    #
    # 'bc_cancer_2023': screening-programme data (BC Cancer Breast Screening
    #   Program 2023 report; invasive cancers with known size), restricted to the
    #   T1 bins (<= 20 mm) and renormalised; the >20 mm bin (n = 5983) is dropped.
    #   Within a bin the size is drawn uniformly (an assumption: only bin counts are
    #   published). Bin edges follow the report's integer-mm labels
    #   (<=5, 6-10, 11-15, 16-20 mm). It is COHORT-SPECIFIC (screening); never mix
    #   with symptomatic cohorts. It cannot be re-binned to T1a/b/c.
    # 'uniform_t1': uniform over (1 mm, 20 mm]; neutral placeholder, no clinical claim.
    TUMOR_SIZE_BINS_BC_CANCER_2023 = (
        ((1e-3, 5e-3), 2362),
        ((5e-3, 10e-3), 6732),
        ((10e-3, 15e-3), 7685),
        ((15e-3, 20e-3), 4225),
    )
    TUMOR_SIZE_MODELS = ("bc_cancer_2023", "uniform_t1")

    # Tumor location modes (Sec. 4.2 of the spec + companion research Sec. 3).
    # 'interior' (default): spec rule, tumor fully inside fibroglandular tissue with a
    #   1-pixel margin to adipose and to the domain boundary. This is a MODELLING
    #   SIMPLIFICATION. Littrup et al. (2021, UST) report that cancers mostly arise
    #   at the fat-glandular interface (FGI).
    # 'fgi_adjacent' (optional, separate labelled configuration): tumor still lies
    #   entirely inside the fibroglandular mask, but is pushed against the
    #   adipose/fibroglandular interface (it touches adipose). Margin to the
    #   domain boundary is kept. Such tumors are flagged in ``tumors[i]``.
    TUMOR_LOCATION_MODES = ("interior", "fgi_adjacent")

    # Compartment that hosts the tumors. DEFAULT = 'adipose' (user requirement).
    # NOTE: the research spec (Sec. 4.2) puts IDC inside fibroglandular tissue;
    # 'fibroglandular' restores that rule. 'fgi_adjacent' exists only for
    # the fibroglandular host.
    TUMOR_HOSTS = ("adipose", "fibroglandular")

    # ------------------------------------------------------------------ #
    # Tumor micro-structure: speckle (scatterers) and noise. All of this lives in
    # the SCATTERER representation only; sos/rho/label maps stay homogeneous.
    # Evidence (companion literature search, Dec 2026; none of the studies is
    # stratified by T1/early stage, so the numbers are for breast cancer in general):
    #  * Kwon et al., Diagnostics 2024;14(4):419 (AI-QUS pilot, 23 malignant, median size
    #    20.5 mm): effective scatterer concentration ESC, in scatterers / wavelength^2,
    #    malignant median 2.6 (IQR 1.987-3.733) vs benign 2.396 (p = 0.16, n.s.). The same
    #    unit as the spec's n_s = 2/lambda^2 background rule. ESC is drawn per tumor,
    #    uniformly between the two quartiles (assumption: only quartiles are published).
    #  * Liao, Tsui & Yeh, J Med Biol Eng 2010;30(5):307-312: malignant tumors have LOWER
    #    Nakagami parameters than benign ones (more heterogeneous scattering).
    #    Shankar et al., IEEE TUFFC 2001;48(2):569-580: Nakagami m ~ effective number of
    #    scatterers. Tuthill, Sperry & Parker, Ultrason Imaging 1988;10:81-89: Rayleigh
    #    statistics need >= 5 random scatterers per pulse width (envelope SNR 1.91); fewer
    #    or clustered scatterers give pre-Rayleigh / non-Rayleigh statistics.
    #    Piotrzkowska-Wroblewska et al., arXiv:1901.03818: effective number of scatterers
    #    ENS = N (1 - theta), theta = clustering level.
    #  * Zhang, Vishnevskiy & Goksel, arXiv:2006.10166: scatterer amplitudes drawn from a
    #    Gaussian; additive Gaussian noise at 2-20 % of the mean signal; >= 100 scatterers
    #    per mm^2 suggested for fully developed speckle.
    #  * Nam, Zagzebski & Hall, Ultrason Imaging 2013;35(2):146-161: in-vivo IDC average
    #    backscatter coefficient ~0.005 1/(cm sr) (5-8 MHz, 6 IDCs, masses 0.5-1.8 cm),
    #    "very low" for most carcinomas. Osapoetra et al. (PMC7358267): malignant tumor-core
    #    MBF 2.4 +/- 0.5 dB vs benign 4.4 +/- 0.6 dB. NOT host-relative, so the default
    #    tumor backscatter gain is 0 dB (user-adjustable).
    #  * Scatterer SIZE is deliberately not modelled: reported effective scatterer
    #    diameters disagree in direction (Sadeghi-Naini, Sci Rep 2017;7:13638: 111.1 um
    #    malignant vs 102.6 um benign; Kwon 2024: 83.8 vs 91.5 um), and the spec uses
    #    sub-wavelength point scatterers.
    # "Porosity" (void fraction of the tumor interior) has NO published value for T1 IDC.
    # It is modelled as a Boolean model of sub-resolution voids that remove scatterers
    # (clustering -> lower effective m); its range and void radius below are explicit,
    # UNSOURCED modelling assumptions. The effective concentration (ESC) is conserved:
    # scatterers are generated at ESC / (1 - porosity) and the ones inside voids dropped.
    TUMOR_ESC_RANGE = (1.987, 3.733)        # scatterers / lambda^2 (Kwon 2024 malignant IQR)
    TUMOR_POROSITY_RANGE = (0.0, 0.3)       # ASSUMPTION (unsourced)
    TUMOR_VOID_RADIUS_WAVELENGTHS = 1.0     # ASSUMPTION (unsourced)
    TUMOR_BACKSCATTER_GAIN_DB = 0.0         # no host-relative value found
    NOISE_FRACTION_RANGE = (0.02, 0.20)     # Zhang et al., arXiv:2006.10166

    # Default weights over the contour families of the radial generator. Geometric
    # defaults, NOT clinically calibrated: companion research finds malignant masses
    # mostly irregular/lobulated (low solidity), with spiculation a minority feature.
    DEFAULT_CONTOUR_KIND_WEIGHTS = {
        "smooth": 0.10,
        "lobulated": 0.35,
        "irregular": 0.40,
        "spiculated": 0.15,
    }
    MAX_PLACEMENT_ATTEMPTS = 200
    FOURIER_ORDER = 8          # K in the radial model
    MAX_FOURIER_SUM = 0.45     # sum|a_k| cap -> radius stays >= 0.55 R0 (> 0)

    # ----------------------------------------------------------------------- #
    # Construction
    # ----------------------------------------------------------------------- #
    def __init__(self, Nx, Ny, dx, dy, rndseed, max_num_tumors=3):
        if int(Nx) <= 0 or int(Ny) <= 0:
            raise ValueError("Nx and Ny must be positive integers")
        if dx <= 0 or dy <= 0:
            raise ValueError("dx and dy must be positive")
        if int(max_num_tumors) < 0:
            raise ValueError("max_num_tumors must be >= 0")

        self.Nx = int(Nx)
        self.Ny = int(Ny)
        self.dx = float(dx)
        self.dy = float(dy)
        self.rndseed = rndseed
        self.max_num_tumors = int(max_num_tumors)

        self.depth = self.Ny * self.dy
        if self.depth > self.MAX_DEPTH_M * (1 + 1e-9):
            raise ValueError(
                f"Axial depth {self.depth * 1e3:.2f} mm exceeds the "
                f"{self.MAX_DEPTH_M * 1e3:.0f} mm maximum of this model"
            )

        # Configuration (changeable through the chainable setters below)
        self.birads = "B"
        self.idc_density_source = "li"
        self.scatterers_enabled = True
        self.scatterer_frequency_hz = 5e6   # placeholder; documented in applySpeckle
        self.num_tumors = None              # None -> random in [0, max_num_tumors]
        self.tumor_host = "fibroglandular"
        self.min_num_tumors = 1             # default random count is drawn in [min, max]
        self.tumor_esc_range = tuple(self.TUMOR_ESC_RANGE)
        self.tumor_porosity_range = tuple(self.TUMOR_POROSITY_RANGE)
        self.tumor_void_radius_wavelengths = self.TUMOR_VOID_RADIUS_WAVELENGTHS
        self.tumor_backscatter_gain_db = self.TUMOR_BACKSCATTER_GAIN_DB
        self.property_uncertainty = True    # sample c, rho per compartment from the seed
        self.tumor_size_model = "bc_cancer_2023"
        self.tumor_location_mode = "interior"
        self.tumor_solidity_range = None    # None -> no solidity constraint
        self.contour_kind_weights = dict(self.DEFAULT_CONTOUR_KIND_WEIGHTS)

        self._reset()

    # ----------------------------------------------------------------------- #
    # Chainable configuration
    # ----------------------------------------------------------------------- #
    def setBirads(self, category):
        category = str(category).upper()
        if category not in self.BIRADS_TARGETS:
            raise ValueError("BI-RADS category must be one of 'A', 'B', 'C', 'D'")
        self.birads = category
        return self

    def setIdcDensitySource(self, source):
        source = str(source).lower()
        if source not in self.IDC_DENSITY_SOURCES:
            raise ValueError(f"IDC density source must be one of {list(self.IDC_DENSITY_SOURCES)}")
        self.idc_density_source = source
        return self

    def setTumorHost(self, host):
        """Compartment in which tumors are placed: 'fibroglandular' (default) or 'adipose'."""
        if host not in self.TUMOR_HOSTS:
            raise ValueError(f"tumor host must be one of {self.TUMOR_HOSTS}")
        self.tumor_host = host
        return self

    def setPropertyUncertainty(self, enabled=True):
        """True: each compartment's c and rho are drawn once from the seed (see
        PROPERTY_STD). False: use the tabulated means."""
        self.property_uncertainty = bool(enabled)
        return self

    def setMinNumTumors(self, n):
        """Lower bound of the random tumor count (default 1; 0 allows tumor-free cases)."""
        n = int(n)
        if n < 0:
            raise ValueError("n must be >= 0")
        self.min_num_tumors = n
        return self

    def setNumTumors(self, n=None):
        """Fix the number of tumors used by build()/addTumors(); None = random 0..max."""
        if n is not None:
            n = int(n)
            if n < 0 or n > self.max_num_tumors:
                raise ValueError(f"n must be in [0, max_num_tumors={self.max_num_tumors}]")
        self.num_tumors = n
        return self

    def setTumorSizeModel(self, model):
        if model not in self.TUMOR_SIZE_MODELS:
            raise ValueError(f"tumor size model must be one of {self.TUMOR_SIZE_MODELS}")
        self.tumor_size_model = model
        return self

    def setTumorLocationMode(self, mode):
        if mode not in self.TUMOR_LOCATION_MODES:
            raise ValueError(f"tumor location mode must be one of {self.TUMOR_LOCATION_MODES}")
        self.tumor_location_mode = mode
        return self

    def setTumorSolidityRange(self, solidity_range=None):
        """Reject generated contours whose analytic solidity (area / convex-hull area)
        is outside (lo, hi). No verified numeric malignant-solidity target exists yet
        in the supplied research, so the default is no constraint."""
        if solidity_range is not None:
            lo, hi = float(solidity_range[0]), float(solidity_range[1])
            if not (0.0 < lo <= hi <= 1.0):
                raise ValueError("solidity range must satisfy 0 < lo <= hi <= 1")
            solidity_range = (lo, hi)
        self.tumor_solidity_range = solidity_range
        return self

    def setContourKindWeights(self, weights):
        """Weights over {'smooth','lobulated','irregular','spiculated'} (missing -> 0)."""
        kinds = self.DEFAULT_CONTOUR_KIND_WEIGHTS
        if not set(weights) <= set(kinds):
            raise ValueError(f"contour kinds must be among {list(kinds)}")
        w = {k: float(weights.get(k, 0.0)) for k in kinds}
        if min(w.values()) < 0 or sum(w.values()) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        self.contour_kind_weights = w
        return self

    def configureTumorSpeckle(self, esc_range=None, porosity=None,
                              backscatter_gain_db=None, void_radius_wavelengths=None):
        """Tune the tumor scatterer model (see the constants block for the evidence).

        esc_range: (lo, hi) effective scatterer concentration in scatterers/lambda^2.
        porosity: scalar or (lo, hi) void fraction in [0, 0.95); drawn per tumor.
        backscatter_gain_db: scatterer amplitude gain of the tumor vs. background.
        void_radius_wavelengths: radius of the sub-resolution voids, in wavelengths.
        """
        if esc_range is not None:
            lo, hi = float(esc_range[0]), float(esc_range[1])
            if not (0 < lo <= hi):
                raise ValueError("esc_range must satisfy 0 < lo <= hi")
            self.tumor_esc_range = (lo, hi)
        if porosity is not None:
            lo, hi = (porosity, porosity) if np.isscalar(porosity) else (porosity[0], porosity[1])
            lo, hi = float(lo), float(hi)
            if not (0.0 <= lo <= hi < 0.95):
                raise ValueError("porosity must satisfy 0 <= lo <= hi < 0.95")
            self.tumor_porosity_range = (lo, hi)
        if backscatter_gain_db is not None:
            self.tumor_backscatter_gain_db = float(backscatter_gain_db)
        if void_radius_wavelengths is not None:
            if void_radius_wavelengths <= 0:
                raise ValueError("void_radius_wavelengths must be positive")
            self.tumor_void_radius_wavelengths = float(void_radius_wavelengths)
        return self

    def configureSpeckle(self, enabled=True, frequency_hz=None):
        self.scatterers_enabled = bool(enabled)
        if frequency_hz is not None:
            if frequency_hz <= 0:
                raise ValueError("frequency_hz must be positive")
            self.scatterer_frequency_hz = float(frequency_hz)
        return self

    # ----------------------------------------------------------------------- #
    # State reset (re-seeds everything -> identical rebuilds)
    # ----------------------------------------------------------------------- #
    def _reset(self):
        # Independent, reproducible streams so that e.g. the tumor count never
        # changes the layer geometry or the scatterer realization.
        s_geom, s_tumor, s_speckle, s_props, s_noise = np.random.SeedSequence(self.rndseed).spawn(5)
        self._rng_geom = np.random.default_rng(s_geom)
        self._rng_tumor = np.random.default_rng(s_tumor)
        self._rng_speckle = np.random.default_rng(s_speckle)
        rng_props = np.random.default_rng(s_props)
        # Noise PARAMETERS for this case (the noise itself is added by add_gaussian_noise,
        # never to the phantom): level drawn from the 2-20 % range of Zhang et al.
        rng_noise = np.random.default_rng(s_noise)
        self.noise_fraction = float(rng_noise.uniform(*self.NOISE_FRACTION_RANGE))
        self.noise_seed = int(rng_noise.integers(0, 2 ** 32 - 1))
        # standardised (truncated-normal) draws; actual values = mean + sigma * z
        self._prop_z = {lab: (self._trunc_normal(rng_props), self._trunc_normal(rng_props))
                        for lab in sorted(LABEL_NAMES)}

        shape = (self.Nx, self.Ny)
        self.label_map = np.zeros(shape, dtype=np.int8)
        self.sos_map = np.zeros(shape, dtype=np.float64)
        self.rho_map = np.zeros(shape, dtype=np.float64)

        # Low-frequency interface shape functions in [-1, 1], drawn once
        self._dermis_profile = self._smooth_profile(self._rng_geom)
        self._interface_profile = self._smooth_profile(self._rng_geom)

        self._n_epi = None
        self._dermis_bottom = None       # first row below the dermis, per column
        self._fg_interface = None        # first fibroglandular row, per column
        self._fg_mask = None             # background FG mask (before tumors)
        self._adipose_mask = None        # adipose region ABOVE the FG boundary (geometric)
        self._fg_painted = False         # True once addFibroglandular() has labelled FG
        self._tumor_host_label = None

        self.skin_report = {}
        self.composition = None
        self.tumors = []
        self.tumor_masks = []
        self.tumor_report = {"requested": 0, "placed": 0, "fully_successful": True}
        self.scatterers = None
        self.speckle_report = None
        return self

    def _smooth_profile(self, rng, n_modes=3):
        """Low-frequency lateral profile, normalised to max |value| = 1."""
        x = np.linspace(0.0, 1.0, self.Nx)
        prof = np.zeros(self.Nx)
        for k in range(1, n_modes + 1):
            prof += rng.uniform(0.5, 1.0) / k * np.sin(np.pi * k * x + rng.uniform(0, 2 * np.pi))
        peak = np.abs(prof).max()
        return prof / peak if peak > 0 else prof

    # ----------------------------------------------------------------------- #
    # Helpers
    # ----------------------------------------------------------------------- #
    @classmethod
    def _trunc_normal(cls, rng):
        k = cls.PROPERTY_TRUNCATION_SIGMA
        while True:
            z = float(rng.standard_normal())
            if abs(z) <= k:
                return z

    def _mean_props(self, label):
        c, rho = self.PROPERTIES[label]
        if label == IDC:
            rho = self.IDC_DENSITY_SOURCES[self.idc_density_source]
        return c, rho

    def _props(self, label):
        """(c, rho) of a compartment for this realization (constant over the compartment)."""
        c, rho = self._mean_props(label)
        if self.property_uncertainty:
            c_std, rho_std = self.PROPERTY_STD[label]
            zc, zr = self._prop_z[label]
            c = c + c_std * zc
            if rho_std is not None:
                rho = rho + rho_std * zr
        return c, rho

    def propertyReport(self):
        """Mean, sigma and the value used in this realization, per compartment."""
        out = {}
        for lab, name in LABEL_NAMES.items():
            c0, r0 = self._mean_props(lab)
            c, r = self._props(lab)
            out[name] = {"c_mean": c0, "c_std": self.PROPERTY_STD[lab][0], "c_used": c,
                         "rho_mean": r0, "rho_std": self.PROPERTY_STD[lab][1], "rho_used": r}
        return out

    def _assign(self, mask, label):
        c, rho = self._props(label)
        self.label_map[mask] = label
        self.sos_map[mask] = c
        self.rho_map[mask] = rho

    def _rows(self):
        return np.arange(self.Ny)[None, :]

    # ----------------------------------------------------------------------- #
    # Build pipeline
    # ----------------------------------------------------------------------- #
    def build(self):
        self._reset()
        return (
            self.addEpidermis()
                .addDermis()
                .addSubstance()
                .addFibroglandular()
                .addTumors()
                .applySpeckle()
        )

    # -- skin ---------------------------------------------------------------- #
    def addEpidermis(self):
        """Homogeneous epidermis at the anterior surface (row 0 downward).

        Numerical treatment: the physical thickness (104 um) is normally
        sub-pixel. It is then rendered as exactly ONE grid row, and both the
        physical and rendered thicknesses are recorded in ``skin_report`` and a
        warning is issued, so the enlargement is never silent.
        """
        n = self.microns2pixels(self.EPIDERMIS_THICKNESS_UM)
        subpixel = n < 1
        n = max(n, 1)
        if n >= self.Ny - 3:
            raise ValueError("Ny is too small to hold the skin layers, adipose and fibroglandular tissue")

        mask = np.zeros((self.Nx, self.Ny), dtype=bool)
        mask[:, :n] = True
        self._assign(mask, EPIDERMIS)
        self._n_epi = n

        self.skin_report["epidermis"] = {
            "physical_thickness_m": self.microns2meters(self.EPIDERMIS_THICKNESS_UM),
            "rendered_thickness_m": n * self.dy,
            "rows": n,
            "subpixel": subpixel,
            "treatment": "rendered as 1 grid row" if subpixel else "rounded to nearest whole rows",
        }
        if subpixel:
            warnings.warn(
                f"Epidermis ({self.EPIDERMIS_THICKNESS_UM:.0f} um) is thinner than one grid "
                f"row (dy = {self.dy * 1e6:.1f} um); it is rendered as one row "
                f"({n * self.dy * 1e6:.1f} um). See BreastMap.skin_report.",
                stacklevel=2,
            )
        return self

    def addDermis(self):
        """Homogeneous dermis below the epidermis; thickness varies smoothly."""
        if self._n_epi is None:
            raise RuntimeError("addEpidermis() must be called before addDermis()")

        t_m = self.DERMIS_THICKNESS_M + self.DERMIS_VARIATION_M * self._dermis_profile
        t_px = np.maximum(1, np.rint(t_m / self.dy).astype(int))
        bottom = self._n_epi + t_px                       # exclusive end row, per column
        if bottom.max() > self.Ny - 2:
            raise ValueError("Ny is too small: no room left for adipose and fibroglandular tissue")

        mask = (self._rows() >= self._n_epi) & (self._rows() < bottom[:, None])
        self._assign(mask, DERMIS)
        self._dermis_bottom = bottom

        self.skin_report["dermis"] = {
            "reference_thickness_m": self.DERMIS_THICKNESS_M,
            "min_rendered_thickness_m": float(t_px.min() * self.dy),
            "max_rendered_thickness_m": float(t_px.max() * self.dy),
        }
        return self

    # -- breast tissue -------------------------------------------------------- #
    def addSubstance(self):
        """Fill everything below the dermis with the homogeneous adipose compartment."""
        if self._dermis_bottom is None:
            raise RuntimeError("addDermis() must be called before addSubstance()")
        mask = self._rows() >= self._dermis_bottom[:, None]
        self._assign(mask, ADIPOSE)
        return self

    def _compute_fg_interface(self):
        """Adipose/fibroglandular boundary from the BI-RADS area target (no painting).

        The boundary is ``y0 + shape(x)`` (low-frequency shape, explicit amplitude);
        ``y0`` is found by bisection so that the fibroglandular share of
        (adipose + fibroglandular) area matches the target. Each compartment keeps
        >= 1 row in every column. Sets ``_fg_interface`` (first FG row per column),
        ``_fg_mask`` (region at/below the boundary) and ``_adipose_mask`` (adipose region
        above the boundary). Called by addFibroglandular() and, if FG is not painted, by
        addTumors(), so tumors can still be kept above the boundary.
        """
        if self._fg_interface is not None:
            return
        if self._dermis_bottom is None:
            raise RuntimeError("addDermis() must be called first")

        target_fg = self.BIRADS_TARGETS[self.birads][1]
        bottom = self._dermis_bottom
        lo = bottom + 1                      # >= 1 adipose row
        hi = self.Ny - 1                     # >= 1 fibroglandular row
        total = float((self.Ny - bottom).sum())

        mean_fg_rows = target_fg * total / self.Nx
        mean_adip_rows = (1.0 - target_fg) * total / self.Nx
        amp_px = max(0.0, min(self.INTERFACE_VARIATION_M / self.dy,
                              0.4 * mean_fg_rows, 0.4 * mean_adip_rows))
        shape = amp_px * self._interface_profile

        def interface(y0):
            return np.clip(np.rint(y0 + shape), lo, hi).astype(int)

        def fg_fraction(y0):
            return (self.Ny - interface(y0)).sum() / total

        y_lo = float(lo.min()) - amp_px - 1.0
        y_hi = float(hi) + amp_px + 1.0
        best_y0, best_err = None, np.inf
        for _ in range(80):
            mid = 0.5 * (y_lo + y_hi)
            f = fg_fraction(mid)
            err = abs(f - target_fg)
            if err < best_err:
                best_y0, best_err = mid, err
            if f > target_fg:
                y_lo = mid       # too much glandular tissue -> move interface deeper
            else:
                y_hi = mid

        iface = interface(best_y0)
        rows = self._rows()
        self._fg_interface = iface
        self._fg_mask = rows >= iface[:, None]
        self._adipose_mask = (rows >= bottom[:, None]) & (rows < iface[:, None])

    def addFibroglandular(self):
        """Label the region below the adipose/fibroglandular boundary as fibroglandular.

        OPTIONAL: if this step is left out of the pipeline, adipose (addSubstance) fills
        everything below the dermis down to the end of the image, and addTumors() still
        uses the same BI-RADS boundary as the depth limit for the tumors.
        """
        if self._dermis_bottom is None or not (self.label_map == ADIPOSE).any():
            raise RuntimeError("addSubstance() must be called before addFibroglandular()")
        self._compute_fg_interface()
        self._assign(self._fg_mask, FIBROGLANDULAR)
        self._fg_painted = True
        self.composition = self.compositionReport()
        return self

    # -- tumors --------------------------------------------------------------- #
    def addTumors(self, num_tumors=None):
        """Place IDC inclusions inside the host compartment.

        Host: ``tumor_host`` ('adipose' by default, or 'fibroglandular').
        Count: ``num_tumors`` argument, else ``self.num_tumors`` (setNumTumors), else a
        uniform random integer in {min_num_tumors, ..., max_num_tumors} (default 1..max,
        so every case has at least one tumor).
        If the sampled size cannot be placed for the first tumor, progressively smaller
        sizes (down to 1 mm) are tried so that at least one tumor is placed whenever room
        exists; this is flagged by ``size_fallback``.
        Location: ``tumor_location_mode`` ('interior' default; 'fgi_adjacent' only for the
        fibroglandular host). Size: ``tumor_size_model``. Tumors never overlap and stay at
        least 1 pixel apart. Requested vs. placed counts are in ``tumor_report``.
        """
        if self._dermis_bottom is None or not (self.label_map == ADIPOSE).any():
            raise RuntimeError("addSubstance() must be called before addTumors()")
        self._compute_fg_interface()    # tumor depth limit; no FG labels are painted here

        rng = self._rng_tumor
        if num_tumors is None:
            num_tumors = self.num_tumors
        if num_tumors is None:
            lo_n = min(self.min_num_tumors, self.max_num_tumors)
            requested = int(rng.integers(lo_n, self.max_num_tumors + 1))
        else:
            requested = int(num_tumors)
            if requested < 0 or requested > self.max_num_tumors:
                raise ValueError(f"num_tumors must be in [0, max_num_tumors={self.max_num_tumors}]")

        mode = self.tumor_location_mode
        host = self.tumor_host
        if host == "adipose" and mode != "interior":
            raise ValueError("tumor_location_mode 'fgi_adjacent' requires tumor_host='fibroglandular'")
        if host == "fibroglandular" and not self._fg_painted:
            raise ValueError("tumor_host='fibroglandular' requires addFibroglandular() in the pipeline")
        host_label = ADIPOSE if host == "adipose" else FIBROGLANDULAR
        # adipose host: only the adipose ABOVE the fat/gland boundary (never deeper than it)
        host_mask = self._adipose_mask if host == "adipose" else self._fg_mask
        other = self._fg_mask if host == "adipose" else (self.label_map == ADIPOSE)

        struct = np.ones((3, 3), dtype=bool)
        if mode == "interior":
            # host pixels with a 1-pixel margin to other compartments, skin and domain edge
            allowed = ndimage.binary_erosion(host_mask, structure=struct, border_value=0)
            centers = np.argwhere(allowed)
        else:
            # host pixels, only the outermost ring of the domain excluded
            allowed = host_mask.copy()
            allowed[0, :] = allowed[-1, :] = False
            allowed[:, 0] = allowed[:, -1] = False
            centers = None
        blocked = np.zeros((self.Nx, self.Ny), dtype=bool)   # placed tumors, grown by 1 px
        attempts = [0]

        def attempt(max_dim, fallback=False):
            """One placement try for a tumor of the given max dimension; True on success."""
            attempts[0] += 1
            contour = self._sample_contour(rng, max_dim)
            if not self._solidity_ok(contour):
                return False
            tmpl = self._tumor_template(contour)
            if mode == "interior":
                cx, cy = (int(v) for v in centers[rng.integers(0, len(centers))])
                bounds = self._fit_template(tmpl, cx, cy, allowed, blocked)
                hit = None if bounds is None else (cx, cy, bounds)
            else:
                hit = self._place_fgi(tmpl, rng, allowed, blocked, other)
            if hit is None:
                return False

            cx, cy, (i0, i1, j0, j1) = hit
            mask = np.zeros((self.Nx, self.Ny), dtype=bool)
            mask[i0:i1, j0:j1] = tmpl[0]
            np.logical_or(blocked, ndimage.binary_dilation(mask, structure=struct), out=blocked)
            self._assign(mask, IDC)
            self._tumor_host_label = host_label
            self.tumor_masks.append(mask)
            ii, jj = np.nonzero(mask)
            self.tumors.append({
                "index": len(self.tumors),
                "center_pixel": (cx, cy),
                "center_m": (float(cx * self.dx), float(cy * self.dy)),
                "target_max_dimension_m": float(max_dim),
                "extent_m": (float((ii.max() - ii.min() + 1) * self.dx),
                             float((jj.max() - jj.min() + 1) * self.dy)),
                "area_m2": float(mask.sum() * self.dx * self.dy),
                "host": host,
                "location_mode": mode,
                # touches the OTHER breast compartment (adipose/fibroglandular interface)
                "touches_fgi": bool((ndimage.binary_dilation(mask, structure=struct) & other).any()),
                # distance from the skin surface (row 0) to the nearest tumor pixel row
                "tumor_to_skin_distance_m": float(jj.min() * self.dy),
                # distance from the dermis/adipose boundary to the nearest tumor pixel
                "tumor_to_dermis_distance_m": float((jj - self._dermis_bottom[ii]).min() * self.dy),
                "size_model": self.tumor_size_model,
                "size_fallback": bool(fallback),
                "size_convention": "true mask extent (pathology-like), not B-mode size",
                "solidity": contour["solidity"],
                "circularity": contour["circularity"],
                "contour": contour,
            })
            return True

        can_place = bool(allowed.any())
        for _ in range(requested if can_place else 0):
            for _try in range(self.MAX_PLACEMENT_ATTEMPTS):
                if attempt(self._sample_tumor_size(rng)):
                    break

        # Guarantee: if at least one tumor was requested but none fit, retry smaller sizes.
        size_fallback = False
        if requested >= 1 and can_place and not self.tumors:
            size = 0.5 * self.T1_MAX_DIAMETER_M
            while not self.tumors and size >= 0.5 * self.T1_MIN_DIAMETER_M:
                size = max(size, self.T1_MIN_DIAMETER_M)
                for _try in range(100):
                    if attempt(size, fallback=True):
                        size_fallback = True
                        break
                if size <= self.T1_MIN_DIAMETER_M:
                    break
                size *= 0.5

        self.tumor_report = {
            "requested": requested,
            "placed": len(self.tumors),
            "fully_successful": len(self.tumors) == requested,
            "placement_attempts": attempts[0],
            "size_fallback": size_fallback,
            "host": host,
            "location_mode": mode,
            "size_model": self.tumor_size_model,
        }
        if len(self.tumors) < requested:
            warnings.warn(
                f"Placed {len(self.tumors)} of {requested} requested tumors "
                f"(no valid position found). See BreastMap.tumor_report.",
                stacklevel=2,
            )
        return self

    def _sample_tumor_size(self, rng):
        """Maximum tumor dimension in metres (T1: <= 20 mm)."""
        if self.tumor_size_model == "uniform_t1":
            return float(rng.uniform(self.T1_MIN_DIAMETER_M, self.T1_MAX_DIAMETER_M))
        bins = self.TUMOR_SIZE_BINS_BC_CANCER_2023
        w = np.array([n for _, n in bins], dtype=float)
        k = int(rng.choice(len(bins), p=w / w.sum()))
        lo, hi = bins[k][0]
        return float(rng.uniform(lo, hi))

    def _solidity_ok(self, contour):
        if self.tumor_solidity_range is None:
            return True
        lo, hi = self.tumor_solidity_range
        return lo <= contour["solidity"] <= hi

    def _sample_contour(self, rng, max_dim_m):
        """Random polar/Fourier radial contour, rescaled so its extent <= max_dim_m.

        r(theta) = R0 [ 1 + sum_k a_k cos(k theta + phi_k) + sum_j hr_j exp(-d_j^2 / 2 w_j^2) ]
        with spicule heights hr_j relative to R0. sum|a_k| is capped so the base
        radius stays positive; the contour is star-shaped, hence never self-intersects.
        Also records analytic solidity (area / convex-hull area) and circularity
        (4 pi A / P^2) of the continuous contour; these are descriptors / optional
        rejection criteria, not clinically calibrated targets.
        """
        K = self.FOURIER_ORDER
        kinds = list(self.contour_kind_weights)
        p = np.array([self.contour_kind_weights[k] for k in kinds], dtype=float)
        kind = kinds[int(rng.choice(len(kinds), p=p / p.sum()))]
        a = np.zeros(K - 1)              # a[k-2] for k = 2..K
        spicules = []
        if kind == "smooth":
            a[0:2] = rng.uniform(0.0, 0.08, 2)
        elif kind == "lobulated":
            a[1:5] = rng.uniform(0.04, 0.12, 4)          # k = 3..6
        elif kind == "irregular":
            a[:] = rng.uniform(0.0, 0.20, K - 1)
        else:  # spiculated
            a[0:2] = rng.uniform(0.0, 0.05, 2)
            for _ in range(int(rng.integers(4, 11))):
                spicules.append((float(rng.uniform(0.2, 0.6)),
                                 float(rng.uniform(0, 2 * np.pi)),
                                 float(rng.uniform(0.04, 0.10))))
        phi = rng.uniform(0, 2 * np.pi, K - 1)
        s = np.abs(a).sum()
        if s > self.MAX_FOURIER_SUM:
            a *= self.MAX_FOURIER_SUM / s

        contour = {"kind": kind, "a": a, "phi": phi, "spicules": spicules, "K": K}
        dense = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
        r_rel = self._radial(dense, contour)
        r_max = r_rel.max()
        contour["R0_m"] = float(0.5 * max_dim_m / r_max)
        contour["r_max_rel"] = float(r_max)

        r = contour["R0_m"] * r_rel
        pts = np.column_stack((r * np.cos(dense), r * np.sin(dense)))
        nxt = np.roll(pts, -1, axis=0)
        area = 0.5 * abs(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))
        perim = np.sum(np.hypot(*(nxt - pts).T))
        hull_area = ConvexHull(pts).volume          # 2D "volume" = area
        contour["solidity"] = float(area / hull_area)
        contour["circularity"] = float(4 * np.pi * area / perim ** 2)
        return contour

    @staticmethod
    def _radial(theta, contour):
        r = np.ones_like(theta)
        for idx, k in enumerate(range(2, contour["K"] + 1)):
            r += contour["a"][idx] * np.cos(k * theta + contour["phi"][idx])
        for h, t, w in contour["spicules"]:
            d = (theta - t + np.pi) % (2 * np.pi) - np.pi
            r += h * np.exp(-d ** 2 / (2 * w ** 2))
        return r

    def _tumor_template(self, contour):
        """Rasterise the contour once, centred on a pixel (translation invariant)."""
        r_phys = contour["R0_m"] * contour["r_max_rel"]
        hw_i = int(np.ceil(r_phys / self.dx)) + 1
        hw_j = int(np.ceil(r_phys / self.dy)) + 1
        ii, jj = np.meshgrid(np.arange(-hw_i, hw_i + 1), np.arange(-hw_j, hw_j + 1), indexing="ij")
        X = ii * self.dx
        Y = jj * self.dy
        theta = np.arctan2(Y, X)
        wmask = np.hypot(X, Y) <= contour["R0_m"] * self._radial(theta, contour)
        return wmask, hw_i, hw_j

    def _fit_template(self, tmpl, cx, cy, allowed, occupied):
        """Window bounds if the template centred at (cx, cy) fits, else None."""
        wmask, hw_i, hw_j = tmpl
        i0, i1 = cx - hw_i, cx + hw_i + 1
        j0, j1 = cy - hw_j, cy + hw_j + 1
        if i0 < 0 or j0 < 0 or i1 > self.Nx or j1 > self.Ny:
            return None
        if not allowed[i0:i1, j0:j1][wmask].all():
            return None
        if occupied[i0:i1, j0:j1][wmask].any():
            return None
        return i0, i1, j0, j1

    def _place_fgi(self, tmpl, rng, allowed, occupied, adipose):
        """Pick a column, slide the tumor down from the interface until it first fits
        inside the fibroglandular mask, and require that it then touches adipose."""
        wmask, hw_i, hw_j = tmpl
        cols = np.nonzero(allowed.any(axis=1))[0]
        cx = int(cols[rng.integers(0, len(cols))])
        start = int(self._fg_interface[cx])
        stop = min(start + 2 * hw_j + 3, self.Ny - 2)
        for cy in range(start, stop + 1):
            bounds = self._fit_template(tmpl, cx, cy, allowed, occupied)
            if bounds is None:
                continue
            i0, i1, j0, j1 = bounds
            mask = np.zeros((self.Nx, self.Ny), dtype=bool)
            mask[i0:i1, j0:j1] = wmask
            touches = (ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool)) & adipose).any()
            return (cx, cy, bounds) if touches else None
        return None

    # -- scatterers ----------------------------------------------------------- #
    def _pixel_scatterers(self, counts, rng):
        """Scatterer positions (m) from per-pixel counts; uniform within each pixel."""
        flat_idx = np.repeat(np.arange(self.Nx * self.Ny), counts.ravel())
        ix, iy = np.unravel_index(flat_idx, (self.Nx, self.Ny))
        n = flat_idx.size
        x = (ix + rng.uniform(-0.5, 0.5, n)) * self.dx
        y = (iy + rng.uniform(-0.5, 0.5, n)) * self.dy
        return ix, iy, x, y

    def applySpeckle(self):
        """Generate micro-scale point scatterers for pulse-echo speckle (optional).

        Background (Sec. 6.1): n_s = 2 / lambda^2 per unit area, lambda = c_local / f,
        f = ``scatterer_frequency_hz`` (default 5 MHz, a placeholder: use
        ``configureSpeckle``). Poisson count per pixel, uniform position inside the
        pixel, unit-variance Gaussian amplitude.

        Tumor interior (see the evidence block of the class constants): for each tumor
          * effective concentration ESC ~ U(tumor_esc_range) scatterers / lambda^2;
          * porosity phi ~ U(tumor_porosity_range): scatterers are generated at
            ESC / (1 - phi) / lambda^2 and those falling inside random sub-resolution
            voids (Boolean model of discs, radius ``tumor_void_radius_wavelengths`` * lambda,
            covering a fraction phi of the area) are removed, so the expected effective
            concentration stays ESC but the scatterers are clustered (lower Nakagami m);
          * amplitudes ~ N(0, 1) scaled by ``tumor_backscatter_gain_db``.

        Results go ONLY to ``self.scatterers`` / ``self.speckle_report``; sos_map, rho_map
        and label_map are never modified. Noise is not added here: use
        ``add_gaussian_noise`` (or ``noisy``) on the simulated signal.
        """
        if not self.scatterers_enabled:
            self.scatterers = None
            self.speckle_report = None
            return self

        rng = self._rng_speckle
        f = self.scatterer_frequency_hz
        pix_area = self.dx * self.dy
        is_tumor = self.label_map == IDC

        # --- background (everything that is not tumor) ---
        lam = self.sos_map / f
        expected = np.where(is_tumor, 0.0, 2.0 / lam ** 2 * pix_area)
        ix, iy, x, y = self._pixel_scatterers(rng.poisson(expected), rng)
        parts = [(ix, iy, x, y, rng.standard_normal(x.size), np.full(x.size, -1, dtype=np.int32))]

        # --- tumors ---
        gain = 10.0 ** (self.tumor_backscatter_gain_db / 20.0)
        tumor_reports = []
        for k, m in enumerate(self.tumor_masks):
            lam_t = float(self.sos_map[m][0]) / f
            esc = float(rng.uniform(*self.tumor_esc_range))
            phi = float(rng.uniform(*self.tumor_porosity_range))
            r_void = self.tumor_void_radius_wavelengths * lam_t
            density = esc / (1.0 - phi) / lam_t ** 2
            ix, iy, x, y = self._pixel_scatterers(rng.poisson(np.where(m, density * pix_area, 0.0)), rng)
            generated = x.size

            n_voids = 0
            if phi > 0 and generated > 0:
                ii, jj = np.nonzero(m)
                x0, x1 = ii.min() * self.dx - r_void, ii.max() * self.dx + r_void
                y0, y1 = jj.min() * self.dy - r_void, jj.max() * self.dy + r_void
                disc_rate = -np.log(1.0 - phi) / (np.pi * r_void ** 2)   # Boolean model
                n_voids = int(rng.poisson(disc_rate * (x1 - x0) * (y1 - y0)))
                if n_voids > 0:
                    centres = np.column_stack((rng.uniform(x0, x1, n_voids), rng.uniform(y0, y1, n_voids)))
                    dist, _ = cKDTree(centres).query(np.column_stack((x, y)))
                    keep = dist > r_void
                    ix, iy, x, y = ix[keep], iy[keep], x[keep], y[keep]
            amp = gain * rng.standard_normal(x.size)
            parts.append((ix, iy, x, y, amp, np.full(x.size, k, dtype=np.int32)))
            tumor_reports.append({
                "tumor_index": k,
                "esc_per_lambda2": esc,
                "porosity": phi,
                "void_radius_m": r_void,
                "n_voids": n_voids,
                "scatterers_generated": generated,
                "scatterers_kept": int(x.size),
                "area_m2": float(m.sum() * pix_area),
                "scatterers_per_lambda2_realised": float(x.size / (m.sum() * pix_area) * lam_t ** 2),
            })

        ix = np.concatenate([q[0] for q in parts])
        iy = np.concatenate([q[1] for q in parts])
        self.scatterers = {
            "x_m": np.concatenate([q[2] for q in parts]),
            "y_m": np.concatenate([q[3] for q in parts]),
            "amplitude": np.concatenate([q[4] for q in parts]),
            "tumor_index": np.concatenate([q[5] for q in parts]),   # -1 = background
            "host_label": self.label_map[ix, iy].copy(),
            "frequency_hz": f,
            "density_rule": "background n_s = 2/lambda^2 per m^2, lambda = c_local/f; "
                            "tumors: ESC/(1-porosity)/lambda^2 minus scatterers inside voids",
        }
        self.scatterers["count"] = int(self.scatterers["x_m"].size)
        self.speckle_report = {
            "frequency_hz": f,
            "tumor_backscatter_gain_db": self.tumor_backscatter_gain_db,
            "tumors": tumor_reports,
            "noise_fraction": self.noise_fraction,
            "noise_seed": self.noise_seed,
        }
        return self

    def noisy(self, signal):
        """Convenience: ``add_gaussian_noise`` with this case's noise_fraction / noise_seed.
        Returns a noisy copy of ``signal``; the phantom itself is untouched."""
        return add_gaussian_noise(signal, noise_fraction=self.noise_fraction, seed=self.noise_seed)

    # ----------------------------------------------------------------------- #
    # Accessors
    # ----------------------------------------------------------------------- #
    def get_sos(self):
        """Speed-of-sound map (m/s), shape (Nx, Ny). Returns a copy."""
        return self.sos_map.copy()

    def get_rho(self):
        """Density map (kg/m^3), shape (Nx, Ny). Returns a copy."""
        return self.rho_map.copy()

    # ----------------------------------------------------------------------- #
    # Reporting / validation
    # ----------------------------------------------------------------------- #
    def compositionReport(self):
        """Requested vs achieved BI-RADS area fractions (skin excluded; IDC counted as FG)."""
        if self._fg_interface is not None:
            # boundary-based partition (tumor pixels count as their host compartment)
            n_adip = int(self._adipose_mask.sum())
            n_fg = int(self._fg_mask.sum())
        else:
            n_adip = int((self.label_map == ADIPOSE).sum())
            n_fg = int(((self.label_map == FIBROGLANDULAR) | (self.label_map == IDC)).sum())
        total = max(n_adip + n_fg, 1)
        t_adip, t_fg = self.BIRADS_TARGETS[self.birads]
        a_adip, a_fg = n_adip / total, n_fg / total
        return {
            "birads": self.birads,
            "target_adipose": t_adip,
            "target_fibroglandular": t_fg,
            "achieved_adipose": a_adip,
            "achieved_fibroglandular": a_fg,
            "abs_error_adipose": abs(a_adip - t_adip),
            "fibroglandular_painted": self._fg_painted,
            "convention": "skin excluded; IDC pixels counted as their host compartment; computed from the adipose/fibroglandular boundary (also when FG is not painted)",
        }

    def validate(self):
        """Run the checks of Sec. 7.2; raises ValueError listing every failure."""
        errs = []
        shape = (self.Nx, self.Ny)
        for name in ("label_map", "sos_map", "rho_map"):
            if getattr(self, name).shape != shape:
                errs.append(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        if self.Ny * self.dy > self.MAX_DEPTH_M * (1 + 1e-9):
            errs.append("axial depth exceeds 60 mm")

        labels = set(np.unique(self.label_map).tolist())
        if not labels <= set(LABEL_NAMES):
            errs.append(f"invalid labels present: {sorted(labels - set(LABEL_NAMES))}")
        if (self.label_map == 0).any():
            errs.append("unassigned (label 0) pixels exist in the breast domain")

        host = self.label_map.astype(int)
        for t, m in zip(self.tumors, self.tumor_masks):
            host[m] = ADIPOSE if t["host"] == "adipose" else FIBROGLANDULAR
        if (np.diff(host.astype(int), axis=1) < 0).any():
            errs.append("layer order Epidermis -> Dermis -> Adipose -> Fibroglandular violated")
        required = (EPIDERMIS, DERMIS, ADIPOSE) + ((FIBROGLANDULAR,) if self._fg_painted else ())
        for lab in required:
            if not (host == lab).any(axis=1).all():
                errs.append(f"{LABEL_NAMES[lab]} has zero thickness in some column")

        for lab in LABEL_NAMES:
            sel = self.label_map == lab
            if sel.any():
                if np.unique(self.sos_map[sel]).size != 1 or np.unique(self.rho_map[sel]).size != 1:
                    errs.append(f"{LABEL_NAMES[lab]} is not homogeneous")

        if self.tumor_masks:
            union = np.zeros(shape, dtype=bool)
            struct = np.ones((3, 3), dtype=bool)
            for m in self.tumor_masks:
                if (m & union).any():
                    errs.append("tumor masks overlap")
                union |= m
            for i, m in enumerate(self.tumor_masks):
                grown = ndimage.binary_dilation(m, structure=struct)
                if any((grown & n).any() for j, n in enumerate(self.tumor_masks) if j > i):
                    errs.append("tumors touch (less than a 1-pixel gap)")
            for t, m in zip(self.tumors, self.tumor_masks):
                host_mask = self._adipose_mask if t["host"] == "adipose" else self._fg_mask
                if host_mask is None or not (m <= host_mask).all():
                    errs.append(f"a tumor is not fully inside the {t['host']} mask")
                    continue
                if t["host"] == "adipose" and self._fg_interface is not None:
                    ti, tj = np.nonzero(m)
                    if not (tj < self._fg_interface[ti]).all():
                        errs.append("a tumor reaches or crosses the adipose/fibroglandular boundary")
                inner = ndimage.binary_erosion(host_mask, structure=struct, border_value=0)
                ring_ok = host_mask.copy()
                ring_ok[0, :] = ring_ok[-1, :] = False
                ring_ok[:, 0] = ring_ok[:, -1] = False
                if t["location_mode"] == "interior":
                    if not (m <= inner).all():
                        errs.append("an interior tumor touches another compartment, the skin or a domain boundary")
                else:  # flagged, labelled exception to the interface margin
                    if not (m <= ring_ok).all():
                        errs.append("an FGI-adjacent tumor touches a domain boundary")
                    if not t["touches_fgi"]:
                        errs.append("an FGI-adjacent tumor does not touch the interface")
            if not np.array_equal(union, self.label_map == IDC):
                errs.append("IDC label map and tumor masks disagree")
        elif (self.label_map == IDC).any():
            errs.append("IDC pixels exist without tumor masks")

        if self.tumor_report["placed"] != len(self.tumors):
            errs.append("tumor_report['placed'] does not match the number of tumors")
        if len(self.tumors) > self.max_num_tumors:
            errs.append("more tumors than max_num_tumors")

        if self.scatterers is not None:
            n = self.scatterers["count"]
            if not all(len(self.scatterers[k]) == n for k in ("x_m", "y_m", "amplitude", "host_label", "tumor_index")):
                errs.append("scatterer arrays have inconsistent lengths")

        if errs:
            raise ValueError("BreastMap validation failed:\n  - " + "\n  - ".join(errs))
        return self