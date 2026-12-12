"""Simplified stochastic 2-D layered breast phantom (speed-of-sound + density maps) for early-stage cancer studies.

Maps have shape (Nx, Ny): axis 0 = lateral (dx), axis 1 = depth (dy); depth D = Ny*dy [m], measured from the skin surface.

ABSTRACTION (intentional computational simplification, not breast anatomy)
  Exactly four homogeneous layers, in this order: skin -> subcutaneous fat -> fibroglandular -> retromammary fat.
  * Each layer has ONE sound speed and ONE density per realization (no spatial variation, no texture).
  * Fibroglandular tissue is a plain layer: no glands, lobules, ducts, Cooper's ligaments, vessels, septa.
  * Retromammary fat is the remainder of the domain up to D (<= 60 mm). No gel, chest wall, muscle or ribs.
  * Interfaces may vary smoothly with lateral position (bounded low-frequency Gaussian process).
  * Tumours are inclusions fully inside the fibroglandular layer.
  * No attenuation. No speckle model: optional additive Gaussian noise is applied to image/signal data AFTER
    construction by add_gaussian_noise() and never touches the maps.

Evidence tags (see PARAMETERS.md for the full reference):
  [P] primary study value | [S] secondary compilation (numerical-phantom / review paper; origin not re-verified)
  [C] derived from published numbers | [A] engineering assumption of this code
Where a range is given without SD, no SD is invented.

Usage:
    bm = BreastMap(Nx=400, Ny=300, dx=2e-4, dy=2e-4, rndseed=1, max_num_tumors=2)
    bm.build()
    sos, rho, lab, tm = bm.get_sos(), bm.get_rho(), bm.get_labels(), bm.get_tumor_mask()
"""
import numpy as np
from matplotlib.path import Path
import warnings
import zlib
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.stats import truncnorm

from grid_utils import GridUnits

MAX_DEPTH_M = 0.060     # hard limit of the domain (specification)
MIN_DEPTH_M = 0.032     # [A] below this the four layers cannot be sampled with their minimum thicknesses

# ---------------------------------------------------------------------------------------------------------------
# Acoustic properties: (mean, sd, min, max). c in m/s, rho in kg/m^3. Truncated normal; c and rho sampled independently
# (no correlation is documented in the literature used here, so none is imposed).
# fat / gland / skin / idc come from Li22 Table II = a numerical-breast-phantom paper compiling literature: [S].
# ---------------------------------------------------------------------------------------------------------------
ACOUSTIC_PROPS = {
    'skin':  {'c': (1555, 10, 1530, 1580),     'rho': (1109, 14, 1100, 1125)},     # [S] Li22 Table II
    'fat':   {'c': (1440.2, 20.9, 1412, 1485), 'rho': (911, 53, 812, 961)},        # [S] Li22 Table II
    'gland': {'c': (1540, 15, 1517, 1567),     'rho': (1041, 45.3, 990, 1092)},    # [S] Li22 Table II
    'idc':   {'c': (1548, 10.3, 1531, 1565),   'rho': (945, 20, 911, 999)},        # [S] Li22 Table II (invasive ductal)
}
# Alternative tumour density (no direct acoustic density measurement of tumours was found): U(1045, 1070) [A].
IDC_RHO_SOLID_RANGE = (1045.0, 1070.0)

# ---------------------------------------------------------------------------------------------------------------
# Layer geometry (metres). Thickness at the lateral mean; interfaces are modulated laterally.
# ---------------------------------------------------------------------------------------------------------------
SKIN_THICKNESS_M = (1.83e-3, 0.25e-3, 0.8e-3, 2.5e-3)   # mean/SD [P] 196 women, US, Clin Anat 2024; bounds [A] (0.83-2.4 mm range, 2013)
SUBCUT_THICKNESS_M = (3e-3, 12e-3)                       # [A] uniform; no post-2019 quantitative source found
FIBROGLANDULAR_THICKNESS_M = (8e-3, 30e-3)               # [A] uniform; upper limit reduced when the domain is shallow
RETRO_MIN_M = 3e-3                                       # [A] guaranteed minimum retromammary fat at every lateral position
# Interface modulation: thickness_i(x) = t_i * (1 + A_i * tanh(g(x)/1.5)), g = unit-variance Gaussian process.
# |A_i| bound => thicknesses stay positive and ordered by construction. [A]
INTERFACE_AMPLITUDE = {'skin': 0.10, 'subcut': 0.25, 'gland': 0.25}
INTERFACE_CORR_LEN_M = 15e-3                             # [A] Gaussian-process correlation length (smooth, low frequency)

LABELS = {'skin': 1, 'subcutaneous_fat': 2, 'fibroglandular': 3, 'retromammary_fat': 4, 'idc': 10}
TUMOR_LABELS = [LABELS['idc']]

# ---------------------------------------------------------------------------------------------------------------
# Tumour size: maximum Feret diameter [mm]. Either a list of bins (lo, hi, weight; uniform inside a bin) or a truncated
# log-normal (median, sigma_ln, min, max).
#  't1'          : T1a/T1b/T1c (AJCC) weights = pathological T1a:T1b:T1c counts 89:368:979 in 2,480 sonographically staged invasive
#                  cancers (Arch Gynecol Obstet 2024, PMC11485201) renormalised to T1 only [P, C]. Lower edge 2 mm [A]; T1mi excluded.
#                  Uniform inside a bin is [A]. Selection of that cohort is not a general prevalence.
#  'screening'   : IDC mean 15.7 mm (5-36), SD 7.8 mm (Gity21; Watanabe21) -> moment-fitted log-normal [C]/[A]
#  'symptomatic' : IDC mean 31 +/- 16.1 mm (Khalaf20) -> moment-fitted log-normal [C]/[A]  (not early-stage)
# ---------------------------------------------------------------------------------------------------------------
LESION_SIZE_MM = {
    't1':          {'idc': [(2.0, 5.0, 0.062), (5.0, 10.0, 0.256), (10.0, 20.0, 0.682)]},
    'screening':   {'idc': (14.06, 0.469, 5.0, 36.0)},
    'symptomatic': {'idc': (27.5, 0.489, 10.0, 90.0)},
}

# ---- Shape / margin / orientation (configurable). Frequencies are reported-cohort values, NOT clinical prevalence for
# this synthetic dataset. ---------------------------------------------------------------------------------------------
#  gity21: 78 IDC, irregular 55.1 / oval 34.6 / round 10.2 %, parallel 41 %   [P]
#  shao23: 790 cancers < 20 mm, irregular 88.9 / round 6.3 / oval 4.8 %, parallel 83.5 %   [P]
MALIGNANT_PROFILES = {
    'gity21': {'shape': {'irregular': 0.551, 'oval': 0.346, 'round': 0.102}, 'p_parallel': 0.41},
    'shao23': {'shape': {'irregular': 0.889, 'oval': 0.048, 'round': 0.063}, 'p_parallel': 0.835},
}
# Margin mix of 78 IDC (Gity21) [P]; applied to every profile (no margin split for Shao23). 'lobulated' may be added by the user.
IDC_MARGIN_PROBS = {'indistinct': 0.435, 'spiculated': 0.243, 'circumscribed': 0.192, 'angular': 0.064, 'microlobulated': 0.064}
# Margin classes allowed with each shape class (round/oval never get spicules): [A]
MARGINS_REGULAR = ('circumscribed', 'indistinct', 'microlobulated', 'lobulated')
MARGINS_IRREGULAR = ('indistinct', 'angular', 'microlobulated', 'spiculated', 'lobulated')
# Depth/width ratio (mean, sd, min, max): all [A] (BI-RADS parallel = wider than tall)
DW_PARALLEL = (0.65, 0.15, 0.35, 0.95)
DW_NONPARALLEL = (1.15, 0.15, 1.0, 1.6)
DW_ROUND = (0.93, 0.05, 0.85, 1.0)
TILT_SD_DEG = 10.0       # [A] orientation of the long axis: normal(0, 10 deg)

MAX_PLACEMENT_TRIES = 200   # [A]


def _choice(rng, probs):
    keys = list(probs)
    w = np.array([probs[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


def add_gaussian_noise(signal, snr_db=None, sigma=None, seed=None):
    """Zero-mean additive Gaussian noise on a signal array; returns a NEW array (input and phantom maps untouched).

    Exactly one of `snr_db` (SNR = 20 log10(RMS(signal)/sigma), RMS over the whole array) or `sigma` (absolute SD, same
    units as `signal`) must be given. The caller chooses the representation: RF, envelope or B-mode. They are NOT
    interchangeable: the SNR is defined in the domain of the array passed in, and on an envelope/B-mode image the noise
    can make values negative. This is a simplified texture/noise approximation, NOT physical speckle (which is
    multiplicative/signal-dependent with Rayleigh-like envelope statistics and PSF-correlated).
    """
    if (snr_db is None) == (sigma is None):
        raise ValueError("give exactly one of snr_db or sigma")
    x = np.asarray(signal, dtype=float)
    if sigma is None:
        sigma = float(np.sqrt(np.mean(x ** 2))) * 10.0 ** (-snr_db / 20.0)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    return x + np.random.default_rng(seed).normal(0.0, sigma, x.shape)


class BreastMap(GridUnits):
    # entity names of the previous, more detailed model: still accepted by set_entities/enable/disable, but ignored
    REMOVED_ENTITIES = ('gel', 'epidermis', 'dermis', 'fibroglandular', 'cooper_ligaments', 'ducts', 'vessels',
                        'tumor_dcis', 'tumor_fibroadenoma', 'tumor_cyst', 'peritumoral_halo', 'microcalcifications',
                        'lesion_distance_priors', 'macro_heterogeneity', 'speckle',
                        'retromammary_fascia', 'pectoralis', 'muscle_striations', 'intercostal_muscle', 'ribs',
                        'costal_cartilage', 'pleura_lung')
    _LEGACY_ARGS = ('birads', 'center_frequency', 'skin_model', 'physiological_state', 'muscle_fiber_orientation', 'rib_core')

    def __init__(self, Nx, Ny, dx, dy, rndseed, max_num_tumors=3, entities=None,
                 tumor_shape_model='contour', malignant_profile='shao23', lesion_cohort='t1',
                 tumor_density_model='li22', share_fat_properties=True, **legacy):
        """
        Nx, Ny, dx, dy      : grid size and pixel size [m]; D = Ny*dy must be within 32-60 mm
        rndseed             : seed; the same seed gives identical maps and metadata
        max_num_tumors      : 0 = healthy; otherwise the count is drawn uniformly from 1..max_num_tumors [A]
        entities            : {'tumor_idc': bool}; other (removed) names are accepted and ignored with a warning
        tumor_shape_model   : 'contour' (radial/spiculated/angular contours) | 'ellipse' (exact ellipse, for tests)
        malignant_profile   : 'shao23' | 'gity21' | dict {'shape': {...}, 'p_parallel': float}
        lesion_cohort       : 't1' | 'screening' | 'symptomatic' (size distribution, see LESION_SIZE_MM)
        tumor_density_model : 'li22' (945 +/- 20) | 'solid' (U(1045, 1070), [A])
        share_fat_properties: True -> both fat layers use one sampled (c, rho) set; labels stay separate
        Ignored legacy arguments (birads, center_frequency, skin_model, ...) give a DeprecationWarning.
        """
        for k in list(legacy):
            if k in self._LEGACY_ARGS:
                warnings.warn(f"'{k}' is no longer used by the four-layer phantom and is ignored.", DeprecationWarning, stacklevel=2)
                legacy.pop(k)
        if legacy:
            raise TypeError(f"Unexpected arguments: {sorted(legacy)}")
        self.Nx, self.Ny, self.dx, self.dy = Nx, Ny, dx, dy
        self.rndseed, self.max_num_tumors = rndseed, max_num_tumors
        self.depth = Ny * dy
        if self.depth > MAX_DEPTH_M + 1e-9:
            raise ValueError(f"Depth {self.depth*1e3:.1f} mm exceeds the {MAX_DEPTH_M*1e3:.0f} mm domain limit.")
        if self.depth < MIN_DEPTH_M:
            raise ValueError(f"Depth {self.depth*1e3:.1f} mm is below the minimum {MIN_DEPTH_M*1e3:.0f} mm.")
        if tumor_shape_model == 'growth':
            warnings.warn("tumor_shape_model='growth' was removed (it depended on internal structures); using 'contour'.", DeprecationWarning, stacklevel=2)
            tumor_shape_model = 'contour'
        if isinstance(malignant_profile, str) and malignant_profile not in MALIGNANT_PROFILES:
            raise ValueError(f"malignant_profile must be one of {list(MALIGNANT_PROFILES)} or a dict")
        for name, val, ok in (('tumor_shape_model', tumor_shape_model, ('contour', 'ellipse')),
                              ('lesion_cohort', lesion_cohort, LESION_SIZE_MM),
                              ('tumor_density_model', tumor_density_model, ('li22', 'solid'))):
            if val not in ok:
                raise ValueError(f"{name} must be one of {list(ok)}")
        self.tumor_shape_model, self.malignant_profile = tumor_shape_model, malignant_profile
        self.lesion_cohort, self.tumor_density_model = lesion_cohort, tumor_density_model
        self.share_fat_properties = bool(share_fat_properties)
        self.entities = {'tumor_idc': True}
        if entities:
            self.set_entities(**entities)
        self.xx = np.arange(Nx) * dx
        self.zz = np.arange(Ny) * dy
        self._reset()

    # ------------------------------------------------------------------ entity switches (kept for API compatibility)
    def set_entities(self, **flags):
        for k, v in flags.items():
            if k in self.REMOVED_ENTITIES:
                warnings.warn(f"Entity '{k}' does not exist in the four-layer phantom - ignored.", DeprecationWarning, stacklevel=2)
            elif k in self.entities:
                self.entities[k] = bool(v)
            else:
                raise KeyError(f"Unknown entity '{k}'. Available: {sorted(self.entities)}")
        return self

    def enable(self, *names):
        return self.set_entities(**{n: True for n in names})

    def disable(self, *names):
        return self.set_entities(**{n: False for n in names})

    # ------------------------------------------------------------------ internals
    def _reset(self):
        self.sos_map = np.zeros((self.Nx, self.Ny))
        self.rho_map = np.zeros((self.Nx, self.Ny))
        self.label_map = np.zeros((self.Nx, self.Ny), dtype=np.int8)
        self.lesions = []
        self.failed_placements = []
        self.n_tumors_requested = 0
        self.there_is_a_tumor = False
        self._layout = None
        self._layer_props = {}

    def _rng(self, key):
        """Independent generator per component, so changing one component does not change the others."""
        return np.random.default_rng([self.rndseed, zlib.crc32(key.encode())])

    @staticmethod
    def _tn(rng, spec):
        mean, sd, lo, hi = spec
        if sd <= 0:
            return float(mean)
        return float(truncnorm.rvs((lo - mean) / sd, (hi - mean) / sd, loc=mean, scale=sd, random_state=rng))

    def _sample(self, name, rng):
        p = ACOUSTIC_PROPS[name]
        return self._tn(rng, p['c']), self._tn(rng, p['rho'])

    def _gp(self, rng):
        """Unit-variance smooth lateral process (Gaussian covariance, correlation length INTERFACE_CORR_LEN_M)."""
        s = INTERFACE_CORR_LEN_M / np.sqrt(2.0) / self.dx           # kernel sigma [px]
        g = ndimage.gaussian_filter1d(rng.standard_normal(self.Nx), s, mode='reflect')
        return g / (2.0 * np.sqrt(np.pi) * s) ** -0.5 if s > 0.5 else g

    # ------------------------------------------------------------------ geometry
    def _get_layout(self):
        if self._layout is not None:
            return self._layout
        rng, D = self._rng('layout'), self.depth
        t_skin = self._tn(rng, SKIN_THICKNESS_M)
        t_sc = rng.uniform(*SUBCUT_THICKNESS_M)
        A = INTERFACE_AMPLITUDE
        fg_hi = min(FIBROGLANDULAR_THICKNESS_M[1],
                    (D - RETRO_MIN_M - (1 + A['skin']) * t_skin - (1 + A['subcut']) * t_sc) / (1 + A['gland']))
        t_fg = rng.uniform(FIBROGLANDULAR_THICKNESS_M[0], max(fg_hi, FIBROGLANDULAR_THICKNESS_M[0]))
        th = []
        for t, key in ((t_skin, 'skin'), (t_sc, 'subcut'), (t_fg, 'gland')):
            th.append(t * (1.0 + A[key] * np.tanh(self._gp(rng) / 1.5)))      # thickness_i(x) > 0
        b = np.cumsum(th, axis=0)                                            # interfaces b1<b2<b3 [m]
        n = np.rint(b / self.dy).astype(int)                                 # rasterise; keep >= 1 pixel per layer
        n[0] = np.maximum(n[0], 1)
        n[1] = np.maximum(n[1], n[0] + 1)
        n[2] = np.minimum(np.maximum(n[2], n[1] + 1), self.Ny - 1)
        self._layout = {'t_mean_m': {'skin': t_skin, 'subcutaneous_fat': t_sc, 'fibroglandular': t_fg},
                        'interfaces_m': b, 'rows': n}
        return self._layout

    def _paint_layers(self):
        n = self._get_layout()['rows']
        j = np.arange(self.Ny)[None, :]
        lab = (1 + (j >= n[0][:, None]).astype(np.int8) + (j >= n[1][:, None]) + (j >= n[2][:, None])).astype(np.int8)
        self.label_map[:] = lab
        rng = self._rng('acoustic')
        props = {'skin': self._sample('skin', self._rng('ac_skin')),
                 'subcutaneous_fat': self._sample('fat', self._rng('ac_subcut_fat')),
                 'fibroglandular': self._sample('gland', self._rng('ac_gland'))}
        props['retromammary_fat'] = (props['subcutaneous_fat'] if self.share_fat_properties
                                     else self._sample('fat', self._rng('ac_retro_fat')))
        for name, (c, rho) in props.items():
            m = self.label_map == LABELS[name]
            self.sos_map[m], self.rho_map[m] = c, rho
        self._layer_props = props

    # ------------------------------------------------------------------ tumour shape generators
    def _sample_diameter_m(self, rng):
        spec = LESION_SIZE_MM[self.lesion_cohort]['idc']
        if isinstance(spec, list):
            lo, hi, _ = spec[int(rng.choice(len(spec), p=np.array([s[2] for s in spec]) / sum(s[2] for s in spec)))]
            return float(rng.uniform(lo, hi)) * 1e-3
        med, sig, lo, hi = spec
        return float(np.exp(self._tn(rng, (np.log(med), sig, np.log(lo), np.log(hi))))) * 1e-3

    def _profile(self):
        p = self.malignant_profile
        return MALIGNANT_PROFILES[p] if isinstance(p, str) else p

    def _draw_morphology(self, rng):
        shape = _choice(rng, self._profile()['shape'])
        allowed = MARGINS_IRREGULAR if shape == 'irregular' else MARGINS_REGULAR
        return shape, _choice(rng, {m: p for m, p in IDC_MARGIN_PROBS.items() if m in allowed})

    def _depth_width_ratio(self, cls, rng):
        if cls == 'round':
            return self._tn(rng, DW_ROUND)
        par = rng.random() < self._profile()['p_parallel']
        return self._tn(rng, DW_PARALLEL if par else DW_NONPARALLEL)

    def _contour_recipe(self, cls, margin, rng):
        """Contour parameters. r(th) = 1 + sum_{k=2..K} alpha k^-p u_k cos(k th + phi_k) [+ micro harmonics] + spicule bumps.
        Alpha ranges per class were calibrated on solidity in the previous version [A]; angular = 5-8 vertex polygon [A]."""
        R = dict(name='smooth', alpha=0.0, K=2, p=1.0, micro=None, n_sp=0, h=0.0, w=0.12, polygon=0)
        if self.tumor_shape_model == 'ellipse':
            R['name'] = 'ellipse'
            return R
        regular = cls != 'irregular'
        if margin == 'lobulated':
            R.update(name='lobulated', alpha=rng.uniform(0.15, 0.20), K=5, p=0.5)
        elif margin in ('circumscribed', 'indistinct') and regular:
            R.update(alpha=rng.uniform(0.02, 0.06), K=6)
        elif margin == 'indistinct':
            R.update(name='irregular', alpha=rng.uniform(0.25, 0.35), K=10)
        elif margin == 'angular':
            R.update(name='angular', polygon=int(rng.integers(5, 9)))
        elif margin == 'microlobulated':
            base = dict(alpha=rng.uniform(0.02, 0.06), K=6) if regular else dict(alpha=rng.uniform(0.15, 0.25), K=10)
            R.update(name='microlobulated', micro=(rng.uniform(0.025, 0.05), 12, 20), **base)
        elif margin == 'spiculated':
            R.update(name='spiculated', alpha=0.10, K=10, n_sp=int(rng.integers(6, 9)), h=rng.uniform(0.30, 0.35), w=0.12)
        return R

    def _contour_points(self, rng, R, a, b, n=720):
        if R['polygon']:
            m = R['polygon']
            ang = (np.arange(m) + rng.uniform(-0.3, 0.3, m)) * 2 * np.pi / m + rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0.7, 1.15, m)
            return np.column_stack([a * rad * np.cos(ang), b * rad * np.sin(ang)])
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = np.ones(n)
        for k in range(2, R['K'] + 1):
            r += R['alpha'] * k ** (-R['p']) * rng.uniform(0.5, 1.0) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        if R['micro'] is not None:
            am, k0, k1 = R['micro']
            for k in range(k0, k1 + 1):
                r += am * rng.uniform(0.5, 1.0) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        for _ in range(R['n_sp']):
            d = np.angle(np.exp(1j * (th - rng.uniform(0, 2 * np.pi))))
            r += R['h'] * rng.uniform(0.5, 1.0) * np.exp(-d ** 2 / (2 * R['w'] ** 2))
        r = np.maximum(r, 0.2)
        return np.column_stack([a * r * np.cos(th), b * r * np.sin(th)])

    @staticmethod
    def _max_feret(pts):
        """Maximum Feret diameter (largest point-to-point distance) of a contour."""
        return float(pdist(pts[ConvexHull(pts).vertices]).max())

    @staticmethod
    def _polygon_solidity(pts):
        x, z = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))
        try:
            return float(area / ConvexHull(pts).volume)
        except Exception:
            return None

    def _rasterize_polygon(self, pts_m):
        full = np.zeros((self.Nx, self.Ny), dtype=bool)
        i0 = max(0, int(np.floor(pts_m[:, 0].min() / self.dx)) - 1)
        i1 = min(self.Nx, int(np.ceil(pts_m[:, 0].max() / self.dx)) + 2)
        j0 = max(0, int(np.floor(pts_m[:, 1].min() / self.dy)) - 1)
        j1 = min(self.Ny, int(np.ceil(pts_m[:, 1].max() / self.dy)) + 2)
        if i1 <= i0 or j1 <= j0:
            return full
        gx, gz = np.meshgrid(self.xx[i0:i1], self.zz[j0:j1], indexing='ij')      # pixel centres
        inside = Path(pts_m).contains_points(np.column_stack([gx.ravel(), gz.ravel()]))
        full[i0:i1, j0:j1] = inside.reshape(gx.shape)
        return full

    # ------------------------------------------------------------------ tumours
    def addTumors(self):
        """0..max_num_tumors invasive-carcinoma inclusions fully inside the fibroglandular layer.
        size: max Feret diameter from LESION_SIZE_MM[lesion_cohort]; shape/margin/orientation from the profile;
        position: uniform over geometrically valid centres (no depth prior); no overlap (>= 1 pixel gap between tumours).
        A tumour that cannot be placed is NOT shrunk or hidden: it is listed in self.failed_placements."""
        if self.max_num_tumors < 1 or not self.entities['tumor_idc']:
            return self
        rng = self._rng('tumors')
        n_t = int(rng.integers(1, self.max_num_tumors + 1))
        self.n_tumors_requested = n_t
        gland = self.label_map == LABELS['fibroglandular']
        d_in = ndimage.distance_transform_edt(np.pad(gland, 1), sampling=(self.dx, self.dy))[1:-1, 1:-1]
        occupied = np.zeros_like(gland)
        xmax, zmax = (self.Nx - 1) * self.dx, (self.Ny - 1) * self.dy

        for k in range(n_t):
            diam = self._sample_diameter_m(rng)
            cls, margin = self._draw_morphology(rng)
            dw = self._depth_width_ratio(cls, rng)
            a, b = (diam / 2, diam / 2 * dw) if dw <= 1.0 else (diam / 2 / dw, diam / 2)
            theta = float(rng.normal(0, np.radians(TILT_SD_DEG)))
            R = self._contour_recipe(cls, margin, rng)
            poly = self._contour_points(rng, R, a, b)
            co, si = np.cos(theta), np.sin(theta)
            poly = np.column_stack([poly[:, 0] * co - poly[:, 1] * si, poly[:, 0] * si + poly[:, 1] * co])
            s = diam / self._max_feret(poly)                 # exact maximum Feret diameter = sampled diameter
            poly, a, b = poly * s, a * s, b * s
            r_in = 0.9 * float(np.hypot(poly[:, 0], poly[:, 1]).min())      # necessary: a disc of this radius is inside the gland
            pool = np.argwhere(d_in >= r_in)
            core, centre = None, None
            for _ in range(MAX_PLACEMENT_TRIES if len(pool) else 0):
                ix, iz = pool[int(rng.integers(len(pool)))]
                cx, cz = ix * self.dx, iz * self.dy
                p = poly + np.array([cx, cz])
                if p[:, 0].min() < 0 or p[:, 0].max() > xmax or p[:, 1].min() < 0 or p[:, 1].max() > zmax:
                    continue
                m = self._rasterize_polygon(p)
                if m.any() and not (m & ~gland).any() and not (ndimage.binary_dilation(m) & occupied).any():
                    core, centre = m, (cx, cz)
                    break
            if core is None:
                self.failed_placements.append({'index': k, 'diameter_m': diam, 'shape_class': cls, 'margin': margin,
                                               'reason': 'no valid position inside the fibroglandular layer'})
                continue
            c, rho = self._sample('idc', rng)
            if self.tumor_density_model == 'solid':
                rho = float(rng.uniform(*IDC_RHO_SOLID_RANGE))
            self.sos_map[core], self.rho_map[core], self.label_map[core] = c, rho, LABELS['idc']
            occupied |= core
            ii, jj = np.nonzero(core.any(1))[0], np.nonzero(core.any(0))[0]
            self.there_is_a_tumor = True
            self.lesions.append({'type': 'idc', 'shape_class': cls, 'margin': margin, 'contour_type': R['name'],
                                 'placement': 'fibroglandular', 'center_m': centre, 'semi_axes_m': (a, b),
                                 'diameter_m': diam, 'depth_width_ratio': b / a, 'angle_rad': theta,
                                 'extent_m': ((ii.max() - ii.min() + 1) * self.dx, (jj.max() - jj.min() + 1) * self.dy),
                                 'area_m2': float(core.sum() * self.dx * self.dy), 'solidity': self._polygon_solidity(poly),
                                 'contour_m': poly.copy(), 'contour_params': dict(R),
                                 'tumor_to_skin_m': float(jj.min() * self.dy - self._get_layout()['interfaces_m'][0].min()),
                                 'c': c, 'rho': rho, 'microcalcifications': False})
        return self

    # ------------------------------------------------------------------ driver & getters
    def build(self):
        """Regenerate all maps from scratch: four layers, then tumours. No noise is added here."""
        self._reset()
        self._paint_layers()
        return self.addTumors()

    def mean_breast_sos(self):
        """Area-mean sound speed of the whole domain."""
        return float(self.sos_map.mean())

    def get_sos(self):
        return self.sos_map.copy()

    def get_rho(self):
        return self.rho_map.copy()

    def get_impedance(self):
        """Z = rho * c [Rayl], computed from the current maps."""
        return self.sos_map * self.rho_map

    def get_labels(self):
        """int8 tissue label map; see LABELS."""
        return self.label_map.copy()

    def get_tumor_mask(self):
        return np.isin(self.label_map, TUMOR_LABELS)

    def get_lesions(self):
        return list(self.lesions)

    def get_metadata(self):
        """Reproducibility record: seed, configuration, sampled layer properties/thicknesses, tumour counts and failures."""
        L = self._get_layout()
        b = np.vstack([np.zeros(self.Nx), L['interfaces_m'], np.full(self.Nx, self.depth)])
        names = ['skin', 'subcutaneous_fat', 'fibroglandular', 'retromammary_fat']
        layers = {}
        for i, nm in enumerate(names):
            t = np.diff(b, axis=0)[i]
            c, rho = self._layer_props.get(nm, (None, None))
            layers[nm] = {'label': LABELS[nm], 'thickness_min_m': float(t.min()), 'thickness_mean_m': float(t.mean()),
                          'thickness_max_m': float(t.max()), 'c': c, 'rho': rho,
                          'Z': None if c is None else c * rho}
        return {'seed': self.rndseed, 'grid': {'Nx': self.Nx, 'Ny': self.Ny, 'dx': self.dx, 'dy': self.dy},
                'depth_m': self.depth,
                'config': {'lesion_cohort': self.lesion_cohort, 'malignant_profile': self.malignant_profile,
                           'tumor_density_model': self.tumor_density_model, 'tumor_shape_model': self.tumor_shape_model,
                           'share_fat_properties': self.share_fat_properties, 'max_num_tumors': self.max_num_tumors},
                'layers': layers, 'interfaces_m': L['interfaces_m'].copy(),
                'n_tumors_requested': self.n_tumors_requested, 'n_tumors_generated': len(self.lesions),
                'failed_placements': list(self.failed_placements)}

    def isThereATomur(self):
        return self.there_is_a_tumor

    has_tumor = isThereATomur
