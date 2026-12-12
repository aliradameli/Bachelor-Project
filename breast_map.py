"""2-D layered breast phantom (speed-of-sound + density maps), depth <= 60 mm from the skin surface.

Maps have shape (Nx, Ny): axis 0 = lateral (dx), axis 1 = depth (dy); depth D = Ny*dy [m].  OUTPUT FORMAT UNCHANGED:
get_sos(), get_rho(), get_labels(), get_tumor_mask(), get_lesions(), isThereATomur()/has_tumor, build(), mean_breast_sos().

MODEL (rewritten from the literature review; each layer is acoustically HOMOGENEOUS inside one realization):
    [gel standoff, optional, off by default] | skin | subcutaneous fat | fibroglandular | retromammary fat (to z = D)
  * No chest wall, no ducts, no Cooper's ligaments, no vessels, no texture field, no speckle scatterers, no DCIS /
    benign inclusions. The only image-level randomness is additive Gaussian noise, provided as a helper
    (add_gaussian_noise) that is meant to be applied to RF / B-mode data, NOT to the property maps.
  * Interfaces: smooth low-frequency Gaussian-process perturbations around flat nominal depths.
  * Tumours: invasive carcinoma (T1-sized, 3-20 mm largest diameter) fully inside the fibroglandular layer; they can
    never overlap each other (contour clearance + raster check + final assertion).

Evidence tags: [P] 2019+ published/verified value | [R] earlier/other published value, secondary | [A] modelling assumption.
  Li22 = Li F, Villa U, Park S, Anastasio MA. 3-D stochastic numerical breast phantoms for virtual imaging trials of
         ultrasound computed tomography. IEEE TUFFC 2022 (arXiv:2106.02744), Table II: truncated-normal acoustic values.
  Skin thickness: Clin Anat 2024, doi:10.1002/ca.24134 (196 women, ultrasound, mean 1.83 mm, site SDs 0.23-0.26 mm).
Where no published distribution exists (fat / gland thickness, interface roughness, tumour count / shape / aspect ratio,
tumour depth, noise level) the numbers below are [A]: engineering assumptions, not clinical facts.
"""
import numpy as np
from matplotlib.path import Path
import warnings
import zlib
from scipy import ndimage
from scipy.spatial import cKDTree, ConvexHull
from scipy.stats import truncnorm

try:
    from grid_utils import GridUnits
except ImportError:                      # allows stand-alone use / testing
    class GridUnits(object):
        pass

MAX_DEPTH_M = 0.060      # hard limit: 60 mm from the skin surface (no chest wall)
MIN_DEPTH_M = 0.020      # [A] below this the four-layer stack does not fit


def _tn(rng, spec, size=None):
    mean, sd, lo, hi = spec
    return truncnorm.rvs((lo - mean) / sd, (hi - mean) / sd, loc=mean, scale=sd, size=size, random_state=rng)


# ---------------------------------------------------------------- acoustic properties: (mean, sd, min, max); c [m/s], rho [kg/m3]
ACOUSTIC_PROPS = {
    'water_gel': {'c': (1500.0, 8.0, 1482.0, 1525.0), 'rho': (994.0, 1.5, 990.0, 1000.0)},   # [R] coupling only (Li22: 1500 m/s, 994)
    'skin':      {'c': (1555.0, 10.0, 1530.0, 1580.0), 'rho': (1109.0, 14.0, 1100.0, 1125.0)},  # [P] Li22 Table II
    'fat':       {'c': (1440.2, 20.9, 1412.0, 1485.0), 'rho': (911.0, 53.0, 812.0, 961.0)},     # [P] Li22 Table II
    'gland':     {'c': (1540.0, 15.0, 1517.0, 1567.0), 'rho': (1041.0, 45.3, 990.0, 1092.0)},   # [P] Li22 Table II
    'idc':       {'c': (1548.0, 10.3, 1531.0, 1565.0), 'rho': (945.0, 20.0, 911.0, 999.0)},     # [P] Li22 Table II (tumour)
}
# tumor_density_model / acoustic sampling: 'li22' = absolute Li22 tumour values; 'relative' = tied to the sampled gland [A]
TUMOR_DELTA_C = (30.0, 25.0, -20.0, 90.0)      # [A] c_tumour = c_gland + delta  ('relative')
TUMOR_DELTA_RHO = (0.0, 0.05)                  # [A] rho_tumour = rho_gland * (1 + U)  ('relative')
MIN_C_CONTRAST_FAT_GLAND = 20.0                # [A] gland must be >= 20 m/s faster than fat (resample otherwise)

# ---------------------------------------------------------------- geometry: (mean, sd, min, max) in metres
GEL_THICKNESS_M = (0.5e-3, 1.0e-3)             # [A] optional standoff, off by default (depth then starts at gel)
SKIN_T_M = (1.8e-3, 0.25e-3, 0.8e-3, 2.5e-3)   # [P] total skin thickness (Clin Anat 2024; range 0.83-2.4 mm in older cohort)
SUBCUT_T_M = (7.0e-3, 3.0e-3, 2.0e-3, 15.0e-3)  # [A] no 2019+ quantitative breast data found
FGT_T_M = (18.0e-3, 7.0e-3, 5.0e-3, 35.0e-3)    # [A] no 2019+ quantitative data found
RETRO_MIN_M = 2.0e-3                            # [A] retromammary fat = residual up to D; nominal minimum
MIN_LAYER_M = {'skin': 0.8e-3, 'sc': 1.0e-3, 'fgt': 3.0e-3, 'retro': 1.0e-3}   # [A] hard minima after perturbation
# interface GP perturbation: (amplitude sigma [m], correlation length [m]); clipped at +/-2 sigma. [A]
INTERFACE_GP = {'skin_sc': (0.10e-3, 25e-3), 'sc_fgt': (0.5e-3, 25e-3), 'fgt_retro': (0.5e-3, 25e-3)}

# ---------------------------------------------------------------- tumours
# tumour count categories (design weights, NOT clinical prevalence) [A]
TUMOR_COUNT_PROBS = {0: 0.30, 1: 0.55, 2: 0.075, 3: 0.075}
# largest (Feret) diameter, truncated log-normal: (median [mm], sigma of ln, min mm, max mm). T1 range 3-20 mm [A]
TUMOR_DIAMETER_MM = (9.0, 0.40, 3.0, 20.0)
TUMOR_SHAPE_PROBS = {'round': 0.20, 'oval': 0.35, 'irregular': 0.30, 'spiculated': 0.15}   # [A]
TUMOR_ASPECT = {'round': (1.00, 1.10), 'oval': (1.20, 2.00), 'irregular': (1.00, 2.00), 'spiculated': (1.00, 1.60)}  # width/height [A]
TUMOR_EPS = {'round': (0.0, 0.02), 'oval': (0.0, 0.03), 'irregular': (0.10, 0.25), 'spiculated': (0.05, 0.10)}      # radial amplitude [A]
TUMOR_TILT_SD_RAD = np.radians(10.0)            # [A] orientation of the long axis about the lateral direction
SPICULES = {'n': (6, 10), 'h': (0.15, 0.30), 'w': 0.10}   # [A] Gaussian radial bumps (count, relative height, width [rad])
TUMOR_MARGIN_FROM_LAYER_M = 1.0e-3              # [A] clearance to the FGT interfaces
TUMOR_MIN_GAP_M = 3.0e-3                        # [A] minimum contour-to-contour distance between tumours
MAX_SHAPE_TRIES, MAX_POS_TRIES = 60, 150

# ---------------------------------------------------------------- noise helper
NOISE_SNR_DB = (10.0, 40.0)                     # [A] uniform in dB, on RF (before envelope / log compression)

DEFAULT_ENTITIES = {'gel': False, 'skin': True, 'fibroglandular': True, 'tumor_idc': True}
EXCLUDED_ENTITIES = ('epidermis', 'dermis', 'cooper_ligaments', 'ducts', 'vessels', 'tumor_dcis', 'tumor_fibroadenoma',
                     'tumor_cyst', 'peritumoral_halo', 'microcalcifications', 'lesion_distance_priors',
                     'macro_heterogeneity', 'speckle', 'retromammary_fascia', 'pectoralis', 'muscle_striations',
                     'intercostal_muscle', 'ribs', 'costal_cartilage', 'pleura_lung')

LABELS = {'gel': 1, 'skin': 2, 'fat': 4, 'fibroglandular': 5, 'idc': 10}   # numbers kept from the previous version
TUMOR_LABELS = [LABELS['idc']]


def _choice(rng, probs):
    keys = list(probs)
    w = np.array([probs[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


class BreastMap(GridUnits):
    def __init__(self, Nx, Ny, dx, dy, rndseed, max_num_tumors=3, entities=None, birads='C', center_frequency=5e6,
                 skin_model='bulk', tumor_shape_model='contour', malignant_profile='gity21',
                 lesion_cohort='screening', tumor_density_model='li22', tumor_count_probs=None, **legacy):
        """Nx, Ny, dx, dy : grid [m]; D = Ny*dy must be 20-60 mm.
        max_num_tumors : upper limit of the tumour count (0 = never any tumour); count ~ TUMOR_COUNT_PROBS truncated to it.
        tumor_count_probs : optional {count: weight} override.
        tumor_shape_model : 'contour' (default) | 'ellipse' (no perturbation). 'growth' falls back to 'contour'.
        tumor_density_model : 'li22' (absolute Li22 tumour c, rho) | 'relative' (tied to the sampled gland, [A]).
        birads, center_frequency, skin_model, malignant_profile, lesion_cohort : accepted for API compatibility, UNUSED
            (no 2019+ evidence was found to condition thickness / properties on them in this simplified model)."""
        for k in list(legacy):
            warnings.warn(f"'{k}' is not used by the simplified breast-only model - ignored.")
            legacy.pop(k)
        self.Nx, self.Ny, self.dx, self.dy = Nx, Ny, dx, dy
        self.rndseed, self.max_num_tumors = rndseed, max_num_tumors
        self.depth = Ny * dy
        if self.depth > MAX_DEPTH_M + 1e-9:
            raise ValueError(f"Depth {self.depth*1e3:.1f} mm exceeds the 60 mm limit of the model (no chest wall).")
        if self.depth < MIN_DEPTH_M - 1e-12:
            raise ValueError(f"Depth {self.depth*1e3:.1f} mm is too small for the layer stack (min 20 mm).")
        if tumor_shape_model == 'growth':
            warnings.warn("tumor_shape_model='growth' is not supported; using 'contour'.")
            tumor_shape_model = 'contour'
        if tumor_shape_model not in ('contour', 'ellipse'):
            raise ValueError("tumor_shape_model must be 'contour' or 'ellipse'")
        if tumor_density_model not in ('li22', 'relative'):
            raise ValueError("tumor_density_model must be 'li22' or 'relative'")
        self.birads, self.skin_model, self.malignant_profile = birads, skin_model, malignant_profile
        self.lesion_cohort, self.center_frequency = lesion_cohort, center_frequency
        self.tumor_shape_model, self.tumor_density_model = tumor_shape_model, tumor_density_model
        self.tumor_count_probs = dict(tumor_count_probs or TUMOR_COUNT_PROBS)
        self.entities = dict(DEFAULT_ENTITIES)
        if entities:
            self.set_entities(**entities)
        self.xx = np.arange(Nx) * dx
        self.zz = np.arange(Ny) * dy
        self._reset()

    # ------------------------------------------------------------------ switches
    def set_entities(self, **flags):
        for k, v in flags.items():
            if k in EXCLUDED_ENTITIES:
                if v:
                    raise ValueError(f"Entity '{k}' is excluded by the modelling assumptions of this phantom.")
                continue
            if k not in self.entities:
                raise KeyError(f"Unknown entity '{k}'. Available: {sorted(self.entities)}")
            self.entities[k] = bool(v)
        self._layout = None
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
        self.speckle_mask = np.zeros((self.Nx, self.Ny), dtype=bool)   # kept for compatibility (always empty)
        self.gland_mask = np.zeros((self.Nx, self.Ny), dtype=bool)
        self.lesions = []
        self.there_is_a_tumor = False
        self.gel_thickness = self.epi_thickness = self.total_skin_thickness = 0
        self._layout = None
        self._props = None

    def _rng(self, key):
        return np.random.default_rng([self.rndseed, zlib.crc32(key.encode())])

    def _sample(self, name, rng):
        p = ACOUSTIC_PROPS[name]
        return float(_tn(rng, p['c'])), float(_tn(rng, p['rho']))

    def _paint(self, mask, c, rho, label):
        self.sos_map[mask] = c
        self.rho_map[mask] = rho
        self.label_map[mask] = LABELS[label]

    def _gp(self, rng, amp, ell):
        """Smooth zero-mean Gaussian-process profile along x (Gaussian covariance, std amp, corr. length ell), clipped at 2 sigma."""
        s_px = max(ell / np.sqrt(2.0) / self.dx, 1e-6)
        f = ndimage.gaussian_filter1d(rng.standard_normal(self.Nx), s_px, mode='reflect')
        f *= amp * np.sqrt(2.0 * np.sqrt(np.pi) * s_px)
        return np.clip(f, -2 * amp, 2 * amp)

    # ------------------------------------------------------------------ geometry plan
    def _get_layout(self):
        if self._layout is not None:
            return self._layout
        D, dy, rng = self.depth, self.dy, self._rng('layout')
        e = self.entities
        g = float(rng.uniform(*GEL_THICKNESS_M)) if e['gel'] else 0.0
        g = round(g / dy) * dy if e['gel'] else 0.0
        t_s = float(_tn(rng, SKIN_T_M)) if e['skin'] else 0.0
        rem = D - g - t_s - RETRO_MIN_M - 2 * INTERFACE_GP['fgt_retro'][0]
        hi_sc = min(SUBCUT_T_M[3], rem - FGT_T_M[2])
        if hi_sc <= SUBCUT_T_M[2]:
            raise ValueError("Depth too small for the sampled layer stack; increase Ny*dy.")
        t_sc = float(_tn(rng, (SUBCUT_T_M[0], SUBCUT_T_M[1], SUBCUT_T_M[2], hi_sc)))
        hi_f = min(FGT_T_M[3], rem - t_sc)
        t_f = float(_tn(rng, (FGT_T_M[0], FGT_T_M[1], FGT_T_M[2], hi_f)))
        z1, z2, z3 = g + t_s, g + t_s + t_sc, g + t_s + t_sc + t_f
        b1 = z1 + (self._gp(rng, *INTERFACE_GP['skin_sc']) if e['skin'] else 0.0)
        b2 = z2 + self._gp(rng, *INTERFACE_GP['sc_fgt'])
        b3 = z3 + self._gp(rng, *INTERFACE_GP['fgt_retro'])
        m = {k: max(v, dy) for k, v in MIN_LAYER_M.items()}
        b1 = np.maximum(b1, g + (m['skin'] if e['skin'] else 0.0))                 # enforce ordering (forward) ...
        b2 = np.maximum(b2, b1 + m['sc'])
        b3 = np.maximum(b3, b2 + m['fgt'])
        b3 = np.minimum(b3, D - m['retro'])                                        # ... and the 60 mm / domain limit (backward)
        b2 = np.minimum(b2, b3 - m['fgt'])
        b1 = np.minimum(b1, b2 - m['sc'])
        assert np.all(b1 < b2) and np.all(b2 < b3) and np.all(b3 < D)
        self._layout = {'gel_bottom': g, 'b1': b1, 'b2': b2, 'b3': b3, 't_skin': t_s, 't_sc': t_sc, 't_fgt': t_f,
                        'skin_bottom': float(b1.mean()), 'corpus_end': float(b3.mean())}
        return self._layout

    def _get_props(self):
        """One property set per realization: every layer constant (homogeneous); both fat layers share one sample."""
        if self._props is None:
            rng = self._rng('props')
            P = {n: self._sample(n, rng) for n in ('water_gel', 'skin', 'fat')}
            for _ in range(1000):
                P['gland'] = self._sample('gland', rng)
                if P['gland'][0] >= P['fat'][0] + MIN_C_CONTRAST_FAT_GLAND:
                    break
            self._props = P
        return self._props

    # ------------------------------------------------------------------ layers
    def addGel(self, var=None):
        if not self.entities['gel']:
            return self
        L = self._get_layout()
        mask = self.zz[None, :] < L['gel_bottom'] - 1e-12
        mask = np.broadcast_to(mask, (self.Nx, self.Ny)).copy()
        c, rho = self._get_props()['water_gel']
        self._paint(mask, c, rho, 'gel')
        self.gel_thickness = int(mask[0].sum())
        return self

    def addSkin(self):
        if not self.entities['skin']:
            return self
        L = self._get_layout()
        z = self.zz[None, :]
        mask = (z >= L['gel_bottom'] - 1e-12) & (z < L['b1'][:, None])
        c, rho = self._get_props()['skin']
        self._paint(mask, c, rho, 'skin')
        self.total_skin_thickness = int(mask[0].sum())
        return self

    def addEpidermis(self, var=None):      # chain compatibility: skin is one homogeneous layer, painted by addDermis()
        return self

    def addDermis(self, var=None):
        return self.addSkin()

    def addSubstance(self, var=None):
        """Fat background from the skin bottom to z = D (subcutaneous + retromammary fat); gland is painted on top."""
        L = self._get_layout()
        z = self.zz[None, :]
        top = L['b1'][:, None] if self.entities['skin'] else L['gel_bottom'] - 1e-12
        mask = (z >= top)
        mask = np.broadcast_to(mask, (self.Nx, self.Ny)).copy()
        c, rho = self._get_props()['fat']
        self._paint(mask, c, rho, 'fat')
        return self

    addFatBackground = addSubstance

    def addFibroglandular(self):
        if not self.entities['fibroglandular']:
            return self
        L = self._get_layout()
        z = self.zz[None, :]
        mask = (z >= L['b2'][:, None]) & (z < L['b3'][:, None])
        self.gland_mask = mask
        c, rho = self._get_props()['gland']
        self._paint(mask, c, rho, 'fibroglandular')
        return self

    def addCooperLigaments(self):  return self    # excluded by the modelling assumptions (no-op for old chains)
    def addDucts(self):            return self
    def addVessels(self, n_vessels=None): return self
    def addChestWall(self):        return self
    def applySpeckle(self):        return self    # speckle is NOT modelled in the maps; use add_gaussian_noise on the image/RF

    # ------------------------------------------------------------------ tumour geometry
    def _contour(self, rng, cls):
        """Closed star-shaped contour (n x 2, metres, centred) with max Feret diameter exactly = sampled diameter."""
        med, sig, lo, hi = TUMOR_DIAMETER_MM
        diam = float(np.exp(_tn(rng, (np.log(med), sig, np.log(lo), np.log(hi))))) * 1e-3
        ar = float(rng.uniform(*TUMOR_ASPECT[cls]))
        eps = float(rng.uniform(*TUMOR_EPS[cls])) if self.tumor_shape_model == 'contour' else 0.0
        th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        r = np.ones_like(th)
        if eps > 0:
            ks = np.arange(2, 7)
            w = rng.uniform(0.5, 1.0, ks.size) / ks
            w = eps * w / w.sum()                                  # sum of amplitudes = eps  -> r >= 1 - eps
            for k, wk in zip(ks, w):
                r += wk * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        nsp = 0
        if cls == 'spiculated' and self.tumor_shape_model == 'contour':
            nsp = int(rng.integers(SPICULES['n'][0], SPICULES['n'][1] + 1))
            for _ in range(nsp):
                d = np.angle(np.exp(1j * (th - rng.uniform(0, 2 * np.pi))))
                r += rng.uniform(*SPICULES['h']) * np.exp(-d ** 2 / (2 * SPICULES['w'] ** 2))
        a, b = 0.5, 0.5 / ar
        pts = np.column_stack([a * r * np.cos(th), b * r * np.sin(th)])
        tilt = float(np.clip(rng.normal(0, TUMOR_TILT_SD_RAD), -2.5 * TUMOR_TILT_SD_RAD, 2.5 * TUMOR_TILT_SD_RAD))
        co, si = np.cos(tilt), np.sin(tilt)
        pts = np.column_stack([pts[:, 0] * co - pts[:, 1] * si, pts[:, 0] * si + pts[:, 1] * co])
        hull = pts[ConvexHull(pts).vertices]
        feret = np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)).max()
        s = diam / feret
        pts *= s
        ang = np.radians(np.arange(0, 180, 1.0))
        proj = hull * s @ np.vstack([np.cos(ang), np.sin(ang)])
        width_min = float((proj.max(0) - proj.min(0)).min())
        info = {'name': cls if self.tumor_shape_model == 'contour' else 'ellipse', 'eps': eps, 'aspect_ratio': ar,
                'n_spicules': nsp, 'tilt_rad': tilt, 'max_diameter_m': diam, 'min_diameter_m': width_min}
        return pts, info, (a * s, b * s), tilt

    @staticmethod
    def _solidity(pts):
        x, z = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))
        return float(area / ConvexHull(pts).volume)

    def _rasterize(self, pts_m):
        full = np.zeros((self.Nx, self.Ny), dtype=bool)
        i0 = max(0, int(np.floor(pts_m[:, 0].min() / self.dx)) - 1)
        i1 = min(self.Nx, int(np.ceil(pts_m[:, 0].max() / self.dx)) + 2)
        j0 = max(0, int(np.floor(pts_m[:, 1].min() / self.dy)) - 1)
        j1 = min(self.Ny, int(np.ceil(pts_m[:, 1].max() / self.dy)) + 2)
        if i1 <= i0 or j1 <= j0:
            return full
        gx, gz = np.meshgrid(self.xx[i0:i1], self.zz[j0:j1], indexing='ij')      # pixel centres
        inside = Path(pts_m).contains_points(np.column_stack([gx.ravel(), gz.ravel()]))
        full[i0:i1, j0:j1] = inside.reshape(i1 - i0, j1 - j0)
        return full

    # ------------------------------------------------------------------ tumours
    def addTumors(self):
        """0..max_num_tumors invasive tumours, each fully inside the fibroglandular layer, mutually separated.
        Overlap is impossible: (1) contour-to-contour distance >= TUMOR_MIN_GAP_M, (2) the dilated raster of a candidate must not
        touch any existing tumour pixel, (3) a final assertion on the label map. A tumour that cannot be placed is dropped."""
        if not self.entities['tumor_idc'] or self.max_num_tumors < 1 or not self.entities['fibroglandular']:
            return self
        L, rng = self._get_layout(), self._rng('tumors')
        probs = {k: v for k, v in self.tumor_count_probs.items() if k <= self.max_num_tumors and v > 0}
        if not probs:
            return self
        n_t = int(_choice(rng, probs))
        pix = max(self.dx, self.dy)
        margin = max(TUMOR_MARGIN_FROM_LAYER_M, 2 * pix)
        z = self.zz[None, :]
        safe = (z >= L['b2'][:, None] + margin) & (z <= L['b3'][:, None] - margin)    # allowed raster region
        occ = np.zeros((self.Nx, self.Ny), dtype=bool)
        placed, cores = [], []
        width = self.Nx * self.dx
        gp = self._get_props()
        for _ in range(n_t):
            done = False
            for _s in range(MAX_SHAPE_TRIES):
                cls = _choice(rng, TUMOR_SHAPE_PROBS)
                pts, info, (a, b), tilt = self._contour(rng, cls)
                hx, hz = np.abs(pts[:, 0]).max(), np.abs(pts[:, 1]).max()
                if hx * 2 >= width:
                    continue
                for _p in range(MAX_POS_TRIES):
                    cx = rng.uniform(hx, width - hx)
                    zlo = float(L['b2'].min()) + margin + hz
                    zhi = float(L['b3'].max()) - margin - hz
                    if zhi <= zlo:
                        break
                    cz = rng.uniform(zlo, zhi)
                    px, pz = cx + pts[:, 0], cz + pts[:, 1]
                    if px.min() < 0 or px.max() > width - self.dx:
                        continue
                    if np.any(pz < np.interp(px, self.xx, L['b2']) + margin) or np.any(pz > np.interp(px, self.xx, L['b3']) - margin):
                        continue
                    ab = np.column_stack([px, pz])
                    if any(cKDTree(o).query(ab)[0].min() < TUMOR_MIN_GAP_M for o in cores):
                        continue
                    core = self._rasterize(ab)
                    if not core.any() or (core & ~safe).any():
                        continue
                    if occ.any() and (ndimage.binary_dilation(core, iterations=2) & occ).any():
                        continue
                    done = True
                    break
                if done:
                    break
            if not done:
                continue
            if self.tumor_density_model == 'li22':
                c, rho = self._sample('idc', rng)
            else:
                c = float(gp['gland'][0] + _tn(rng, TUMOR_DELTA_C))
                rho = float(gp['gland'][1] * (1.0 + rng.uniform(*TUMOR_DELTA_RHO)))
            self._paint(core, c, rho, 'idc')
            occ |= core
            cores.append(ab)
            ii, jj = np.nonzero(core.any(1))[0], np.nonzero(core.any(0))[0]
            margin_lbl = {'round': 'circumscribed', 'oval': 'circumscribed', 'irregular': 'indistinct', 'spiculated': 'spiculated'}[cls]
            self.there_is_a_tumor = True
            self.lesions.append({'type': 'idc', 'shape_class': cls, 'margin': margin_lbl, 'contour_type': info['name'],
                                 'placement': 'gland', 'center_m': (float(cx), float(cz)), 'semi_axes_m': (float(a), float(b)),
                                 'diameter_m': info['max_diameter_m'], 'depth_width_ratio': float(b / a),
                                 'angle_rad': info['tilt_rad'],
                                 'extent_m': ((ii.max() - ii.min() + 1) * self.dx, (jj.max() - jj.min() + 1) * self.dy),
                                 'area_m2': float(core.sum() * self.dx * self.dy), 'solidity': self._solidity(pts),
                                 'contour_m': pts.copy(), 'contour_params': info,
                                 'tumor_to_skin_m': float(jj.min() * self.dy - np.interp(cx, self.xx, L['b1'])),
                                 'c': c, 'rho': rho, 'microcalcifications': False})
        assert int(np.sum(self.label_map == LABELS['idc'])) == int(occ.sum()), "tumour masks overlap"
        assert not (occ & ~self.gland_mask).any(), "tumour outside fibroglandular layer"
        return self

    # ------------------------------------------------------------------ noise helper (image / RF level, NOT part of the maps)
    def add_gaussian_noise(self, signal, snr_db=None, rng=None):
        """Zero-mean additive Gaussian noise on an RF or B-mode array: sigma = RMS(signal) * 10^(-SNR/20).
        snr_db None -> drawn U(10, 40) dB. Returns (noisy, snr_db). This is NOT physical speckle (no PSF correlation,
        not multiplicative / Rayleigh); it is a simplified approximation."""
        rng = rng if rng is not None else self._rng('noise')
        snr = float(rng.uniform(*NOISE_SNR_DB)) if snr_db is None else float(snr_db)
        sig = np.sqrt(np.mean(np.asarray(signal, dtype=float) ** 2)) * 10 ** (-snr / 20.0)
        return signal + rng.normal(0.0, sig, np.shape(signal)), snr

    # ------------------------------------------------------------------ driver & getters
    def build(self):
        self._reset()
        return (self.addGel().addSkin().addSubstance().addFibroglandular().addTumors())

    def mean_breast_sos(self):
        m = self.label_map > LABELS['gel']
        return float(self.sos_map[m].mean()) if m.any() else float('nan')

    def get_sos(self):
        return self.sos_map.copy()

    def get_rho(self):
        return self.rho_map.copy()

    def get_labels(self):
        return self.label_map.copy()

    def get_tumor_mask(self):
        return np.isin(self.label_map, TUMOR_LABELS)

    def get_lesions(self):
        return list(self.lesions)

    def isThereATomur(self):
        return self.there_is_a_tumor

    has_tumor = isThereATomur
