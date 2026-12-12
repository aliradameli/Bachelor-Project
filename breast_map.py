
"""Layered 2D breast phantom: skin / subcutaneous fat / fibroglandular / retromammary fat (+ IDC tumors).
Evidence labels refer to breast_phantom_parameter_report.md (A measured, B secondary, D engineering assumption).
Axis convention: axis 0 = lateral (x, Nx, dx), axis 1 = depth (y, Ny, dy); depth 0 is the skin surface.
"""
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_dilation

LABEL_SKIN, LABEL_SUBFAT, LABEL_FGT, LABEL_RETRO, LABEL_TUMOR = 1, 2, 3, 4, 5
MAX_DEPTH_MM = 60.0
REMOVED_ENTITIES = {"glands", "ducts", "cooper", "cooper_ligaments", "vessels", "ribs", "muscle",
                    "muscles", "chest_wall", "gel", "skin_texture", "lobules", "fat_lobules"}
_ACTIVE_ENTITIES = ("tumor_idc",)

# (mean, sd, lo, hi): skin thickness A (Clin Anat 2024); fat/FGT thickness D; speeds A/B; densities D/B
P = dict(
    skin_t=(1.8, 0.25, 1.0, 2.5), sub_t=(7.0, 3.0, 2.0, 15.0), fgt_t=(18.0, 7.0, 5.0, 35.0),
    retro_min=1.0, gp_amp=(0.0, 0.5, 0.0, 1.5), gp_len=25.0,
    c_skin=(1620, 50, 1530, 1735), c_fat=(1422, 9, 1400, 1480), c_fgt=(1487, 21, 1450, 1560),
    r_skin=(1109, 10, 1095, 1123), r_fat=(910, 15, 900, 950), r_fgt=(1000, 20, 1000, 1060),
    tumor_dc=(30.0, 25.0, -20.0, 90.0), tumor_drho=(0.0, 0.05),
    size_median=9.0, size_sigma=0.4, size_range=(3.0, 20.0), aspect=(1.0, 2.0),
    count_w=(0.30, 0.55, 0.15), margin_mm=1.0, sep_mm=3.0, attempts=200,
)


def _tn(rng, spec):
    m, s, lo, hi = spec
    for _ in range(1000):
        v = rng.normal(m, s)
        if lo <= v <= hi:
            return float(v)
    return float(np.clip(m, lo, hi))


def add_gaussian_noise(signal, snr_db=None, sigma=None, seed=None):
    """Return a NEW noisy array. Exactly one of snr_db / sigma is required."""
    if (snr_db is None) == (sigma is None):
        raise ValueError("Specify exactly one of snr_db or sigma.")
    x = np.asarray(signal, dtype=float)
    if snr_db is not None:
        rms = np.sqrt(np.mean(x ** 2))
        sigma = rms * 10 ** (-float(snr_db) / 20.0)
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    rng = np.random.default_rng(seed)
    return x + rng.normal(0.0, sigma, size=x.shape)


class BreastMap:
    def __init__(self, Nx, Ny, dx, dy, rndseed, max_num_tumors=3, entities=None,
                 tumor_shape_model='contour', malignant_profile='shao23', lesion_cohort='t1',
                 tumor_density_model='li22', share_fat_properties=True, **legacy):
        self.Nx, self.Ny, self.dx, self.dy = int(Nx), int(Ny), float(dx), float(dy)
        self.rndseed = rndseed
        self.max_num_tumors = int(max_num_tumors)
        self.tumor_shape_model = tumor_shape_model
        self.malignant_profile = malignant_profile
        self.lesion_cohort = lesion_cohort
        self.tumor_density_model = tumor_density_model
        self.share_fat_properties = bool(share_fat_properties)
        self.legacy = dict(legacy)
        self.entities = {"tumor_idc": True}
        if entities:
            self.set_entities(**dict(entities))
        self._reset()

    # ---- entity switches ----
    def set_entities(self, **flags):
        for k, v in flags.items():
            if k in _ACTIVE_ENTITIES:
                self.entities[k] = bool(v)
            else:
                warnings.warn(f"Entity '{k}' was removed from BreastMap and is ignored.",
                              DeprecationWarning, stacklevel=2)
        return self

    def enable(self, *names):
        return self.set_entities(**{n: True for n in names})

    def disable(self, *names):
        return self.set_entities(**{n: False for n in names})

    # ---- state ----
    def _reset(self):
        shp = (self.Nx, self.Ny)
        self.sos_map = np.zeros(shp)
        self.rho_map = np.zeros(shp)
        self.label_map = np.zeros(shp, dtype=np.int8)
        self.tumor_mask = np.zeros(shp, dtype=bool)
        self.lesions = []
        self.failed_placements = []
        self.layer_props = {}
        self.layer_thickness_mm = {}
        self.interfaces = {}
        self.requested_tumors = 0
        self._built = False
        self._fgt_valid = None

    def _gp(self, rng, amp):
        """Smooth zero-mean lateral profile (mm), Gaussian-filtered noise rescaled to std=amp."""
        if amp <= 0:
            return np.zeros(self.Nx)
        n = rng.normal(size=self.Nx)
        n = gaussian_filter1d(n, P["gp_len"] / self.dx, mode="reflect")
        sd = n.std()
        n = (n - n.mean()) / sd if sd > 0 else n
        return amp * n

    def build(self):
        rng = np.random.default_rng(self.rndseed)
        self._reset()                                               # 1 reset
        y_mm = (np.arange(self.Ny) + 0.5) * self.dy                 # 2 geometry
        for _ in range(1000):
            t_skin = _tn(rng, P["skin_t"]); t_sub = _tn(rng, P["sub_t"]); t_fgt = _tn(rng, P["fgt_t"])
            if t_skin + t_sub + t_fgt + P["retro_min"] <= MAX_DEPTH_MM:
                break
        else:
            t_skin, t_sub, t_fgt = 1.8, 7.0, 18.0
        amp = _tn(rng, P["gp_amp"])
        d1 = t_skin + self._gp(rng, amp) * 0.0 + np.zeros(self.Nx)  # skin: constant thickness (D)
        d2 = d1 + t_sub + self._gp(rng, amp)
        d3 = d2 + t_fgt + self._gp(rng, amp)
        # enforce positive thickness, ordering, and the depth cap with retro >= retro_min
        d2 = np.maximum(d2, d1 + 0.5)
        d3 = np.maximum(d3, d2 + 0.5)
        d3 = np.minimum(d3, MAX_DEPTH_MM - P["retro_min"])
        d2 = np.minimum(d2, d3 - 0.5)
        self.interfaces = {"skin_subfat_mm": d1, "subfat_fgt_mm": d2, "fgt_retro_mm": d3,
                           "max_depth_mm": MAX_DEPTH_MM}
        self.layer_thickness_mm = {"skin": d1.copy(), "subcutaneous_fat": d2 - d1,
                                   "fibroglandular": d3 - d2, "retromammary_fat": MAX_DEPTH_MM - d3}
        Y = y_mm[None, :]
        c_skin, r_skin = _tn(rng, P["c_skin"]), _tn(rng, P["r_skin"])
        c_sub, r_sub = _tn(rng, P["c_fat"]), _tn(rng, P["r_fat"])
        c_fgt = max(_tn(rng, P["c_fgt"]), c_sub + 20.0); r_fgt = _tn(rng, P["r_fgt"])
        if self.share_fat_properties:
            c_ret, r_ret = c_sub, r_sub
        else:
            c_ret, r_ret = _tn(rng, P["c_fat"]), _tn(rng, P["r_fat"])
        self.layer_props = {
            "skin": dict(label=LABEL_SKIN, sos=c_skin, rho=r_skin),
            "subcutaneous_fat": dict(label=LABEL_SUBFAT, sos=c_sub, rho=r_sub),
            "fibroglandular": dict(label=LABEL_FGT, sos=c_fgt, rho=r_fgt),
            "retromammary_fat": dict(label=LABEL_RETRO, sos=c_ret, rho=r_ret)}
        D1, D2, D3 = d1[:, None], d2[:, None], d3[:, None]
        masks = [("skin", Y < D1), ("subcutaneous_fat", (Y >= D1) & (Y < D2)),   # 3,4,5 layers
                 ("fibroglandular", (Y >= D2) & (Y < D3)), ("retromammary_fat", Y >= D3)]  # 6 retro fills rest
        for name, m in masks:
            p = self.layer_props[name]
            self.label_map[m] = p["label"]; self.sos_map[m] = p["sos"]; self.rho_map[m] = p["rho"]
        self._base = (self.sos_map.copy(), self.rho_map.copy(), self.label_map.copy())
        self._tumor_rng = rng
        self._built = True
        self.addTumors()                                            # 7 tumors
        self._validate()                                            # 8 validate
        return self

    # ---- tumors ----
    def _draw_tumor(self, rng):
        lo, hi = P["size_range"]
        for _ in range(100):
            d = float(np.exp(rng.normal(np.log(P["size_median"]), P["size_sigma"])))
            if lo <= d <= hi:
                break
        else:
            d = P["size_median"]
        ar = float(rng.uniform(*P["aspect"]))
        shape = str(rng.choice(["round", "oval", "irregular", "spiculated"], p=[0.2, 0.35, 0.3, 0.15]))
        if shape == "round":
            ar, eps = 1.0, 0.0
        elif shape == "oval":
            ar, eps = max(ar, 1.2), 0.0
        else:
            eps = float(rng.uniform(0.05, 0.25)) if shape == "irregular" else float(rng.uniform(0.02, 0.08))
        ks = [2, 3, 4, 5, 6] if shape != "spiculated" else [2, 3, 4, 8, 10]
        harm = [(k, eps / len(ks) * float(rng.uniform(0.5, 1.5)), float(rng.uniform(0, 2 * np.pi))) for k in ks]
        return dict(diameter_mm=d, aspect_ratio=ar, shape=shape, eps=eps, harmonics=harm,
                    rot=float(rng.uniform(0, np.pi)))

    def _raster(self, t, cx, cy):
        X = (np.arange(self.Nx) + 0.5)[:, None] * self.dx - cx
        Y = (np.arange(self.Ny) + 0.5)[None, :] * self.dy - cy
        th = np.arctan2(Y, X) - t["rot"]
        a = t["diameter_mm"] / 2.0 * np.sqrt(t["aspect_ratio"])
        b = t["diameter_mm"] / 2.0 / np.sqrt(t["aspect_ratio"])
        r0 = a * b / np.sqrt((b * np.cos(th)) ** 2 + (a * np.sin(th)) ** 2)
        mod = 1.0 + sum(e * np.cos(k * th + ph) for k, e, ph in t["harmonics"])
        return np.hypot(X, Y) <= r0 * mod

    def addTumors(self):
        """(Re)generate tumors on the layer-only phantom. Chainable."""
        if not self._built:
            self.build(); return self
        self.sos_map, self.rho_map, self.label_map = (a.copy() for a in self._base)
        self.tumor_mask = np.zeros_like(self.tumor_mask)
        self.lesions, self.failed_placements = [], []
        rng = self._tumor_rng
        n = 0
        if self.entities.get("tumor_idc", True) and self.max_num_tumors > 0:
            n = int(rng.choice([0, 1, 2], p=P["count_w"]))
            if n == 2:
                n = int(rng.integers(2, 4))
            n = min(n, self.max_num_tumors)
        self.requested_tumors = n
        fgt = self.label_map == LABEL_FGT
        mpx = int(np.ceil(P["margin_mm"] / min(self.dx, self.dy)))
        interior = fgt.copy()
        non = ~fgt
        if non.any():
            interior &= ~binary_dilation(non, iterations=mpx)
        occupied = np.zeros_like(fgt)
        sep_px = int(np.ceil(P["sep_mm"] / min(self.dx, self.dy)))
        c_f, r_f = self.layer_props["fibroglandular"]["sos"], self.layer_props["fibroglandular"]["rho"]
        xs, ys = np.nonzero(interior)
        for i in range(n):
            t = self._draw_tumor(rng)
            placed = False
            for a in range(P["attempts"]):
                if xs.size == 0:
                    break
                j = int(rng.integers(xs.size))
                cx, cy = (xs[j] + 0.5) * self.dx, (ys[j] + 0.5) * self.dy
                m = self._raster(t, cx, cy)
                if m.sum() == 0 or not interior[m].all():
                    continue
                if occupied[m].any():
                    continue
                dc = P["tumor_dc"]
                dlt = _tn(rng, dc)
                drho = float(rng.uniform(*P["tumor_drho"]))
                self.sos_map[m] = c_f + dlt; self.rho_map[m] = r_f * (1 + drho)
                self.label_map[m] = LABEL_TUMOR; self.tumor_mask |= m
                occupied |= binary_dilation(m, iterations=sep_px) if sep_px > 0 else m
                self.lesions.append(dict(
                    id=len(self.lesions), type="idc", shape=t["shape"], center_mm=(float(cx), float(cy)),
                    diameter_mm=t["diameter_mm"], aspect_ratio=t["aspect_ratio"], irregularity=t["eps"],
                    sos=float(c_f + dlt), rho=float(r_f * (1 + drho)), delta_sos=float(dlt),
                    area_px=int(m.sum()), attempts=a + 1, shape_model=self.tumor_shape_model,
                    malignant_profile=self.malignant_profile, cohort=self.lesion_cohort,
                    density_model=self.tumor_density_model))
                placed = True
                break
            if not placed:
                self.failed_placements.append(dict(index=i, diameter_mm=t["diameter_mm"],
                                                   shape=t["shape"], attempts=P["attempts"]))
        return self

    def _validate(self):
        shp = (self.Nx, self.Ny)
        assert self.sos_map.shape == shp and self.rho_map.shape == shp and self.label_map.shape == shp
        assert (self.label_map > 0).all(), "unassigned pixels"
        assert (self.sos_map > 0).all() and (self.rho_map > 0).all()
        assert np.array_equal(self.tumor_mask, self.label_map == LABEL_TUMOR)
        assert len(self.lesions) + len(self.failed_placements) == self.requested_tumors
        assert sum(l["area_px"] for l in self.lesions) == int(self.tumor_mask.sum())  # no overlap
        for k in ("skin", "subcutaneous_fat", "fibroglandular"):
            assert (self.layer_thickness_mm[k] > 0).all()
        assert (self.layer_thickness_mm["retromammary_fat"] > 0).all()

    # ---- getters ----
    def get_sos(self): return self.sos_map.copy()
    def get_rho(self): return self.rho_map.copy()
    def get_impedance(self): return self.rho_map * self.sos_map
    def get_labels(self): return self.label_map.copy()
    def get_tumor_mask(self): return self.tumor_mask.copy()
    def get_lesions(self): return [dict(l) for l in self.lesions]

    def get_metadata(self):
        return dict(
            config=dict(Nx=self.Nx, Ny=self.Ny, dx=self.dx, dy=self.dy, max_num_tumors=self.max_num_tumors,
                        entities=dict(self.entities), tumor_shape_model=self.tumor_shape_model,
                        malignant_profile=self.malignant_profile, lesion_cohort=self.lesion_cohort,
                        tumor_density_model=self.tumor_density_model,
                        share_fat_properties=self.share_fat_properties),
            rndseed=self.rndseed,
            layers={k: dict(v) for k, v in self.layer_props.items()},
            layer_thickness_mm={k: np.array(v) for k, v in self.layer_thickness_mm.items()},
            interfaces={k: (np.array(v) if not np.isscalar(v) else v) for k, v in self.interfaces.items()},
            requested_tumors=self.requested_tumors, generated_tumors=len(self.lesions),
            failed_placements=[dict(f) for f in self.failed_placements])

    def mean_breast_sos(self): return float(self.sos_map.mean())
    def isThereATomur(self): return len(self.lesions) > 0
    has_tumor = isThereATomur
