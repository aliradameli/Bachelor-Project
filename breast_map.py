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

    # Sec. 4.3: T1 staging limit. Size sampling is uniform over (1 mm, 20 mm]
    # as a placeholder: the document gives staging categories, not prevalence.
    T1_MIN_DIAMETER_M = 1e-3
    T1_MAX_DIAMETER_M = 20e-3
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
        s_geom, s_tumor, s_speckle = np.random.SeedSequence(self.rndseed).spawn(3)
        self._rng_geom = np.random.default_rng(s_geom)
        self._rng_tumor = np.random.default_rng(s_tumor)
        self._rng_speckle = np.random.default_rng(s_speckle)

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

        self.skin_report = {}
        self.composition = None
        self.tumors = []
        self.tumor_masks = []
        self.tumor_report = {"requested": 0, "placed": 0, "fully_successful": True}
        self.scatterers = None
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
    def _props(self, label):
        c, rho = self.PROPERTIES[label]
        if label == IDC:
            rho = self.IDC_DENSITY_SOURCES[self.idc_density_source]
        return c, rho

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

    def addFibroglandular(self):
        """Replace the lower part of the adipose region with fibroglandular tissue.

        The adipose/fibroglandular interface is ``y0 + shape(x)`` (low-frequency
        shape, explicit amplitude); ``y0`` is found by bisection so that the
        fibroglandular share of (adipose + fibroglandular) area matches the
        BI-RADS target. Each compartment keeps >= 1 row in every column.
        """
        if self._dermis_bottom is None or not (self.label_map == ADIPOSE).any():
            raise RuntimeError("addSubstance() must be called before addFibroglandular()")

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
        mask = self._rows() >= iface[:, None]
        self._assign(mask, FIBROGLANDULAR)
        self._fg_interface = iface
        self._fg_mask = mask.copy()
        self.composition = self.compositionReport()
        return self

    # -- tumors --------------------------------------------------------------- #
    def addTumors(self, num_tumors=None):
        """Place 0..max_num_tumors IDC inclusions entirely inside fibroglandular tissue.

        ``num_tumors=None`` draws the requested count uniformly from
        {0, ..., max_num_tumors}. Requested vs. placed counts are recorded in
        ``tumor_report``.
        """
        if self._fg_mask is None:
            raise RuntimeError("addFibroglandular() must be called before addTumors()")

        rng = self._rng_tumor
        if num_tumors is None:
            requested = int(rng.integers(0, self.max_num_tumors + 1))
        else:
            requested = int(num_tumors)
            if requested < 0 or requested > self.max_num_tumors:
                raise ValueError(f"num_tumors must be in [0, max_num_tumors={self.max_num_tumors}]")

        # Allowed region: fibroglandular pixels with a 1-pixel margin to adipose,
        # the posterior boundary and the lateral boundaries.
        allowed = ndimage.binary_erosion(
            self._fg_mask, structure=np.ones((3, 3), dtype=bool), border_value=0
        )
        centers = np.argwhere(allowed)
        occupied = np.zeros((self.Nx, self.Ny), dtype=bool)
        attempts_total = 0

        for _ in range(requested):
            if len(centers) == 0:
                break
            placed = False
            for _attempt in range(self.MAX_PLACEMENT_ATTEMPTS):
                attempts_total += 1
                max_dim = rng.uniform(self.T1_MIN_DIAMETER_M, self.T1_MAX_DIAMETER_M)
                contour = self._sample_contour(rng, max_dim)
                cx, cy = centers[rng.integers(0, len(centers))]
                win = self._tumor_window_mask(cx, cy, contour)
                if win is None:
                    continue
                (i0, i1, j0, j1), wmask = win
                if not allowed[i0:i1, j0:j1][wmask].all():
                    continue
                if occupied[i0:i1, j0:j1][wmask].any():
                    continue

                mask = np.zeros((self.Nx, self.Ny), dtype=bool)
                mask[i0:i1, j0:j1] = wmask
                occupied |= mask
                self._assign(mask, IDC)
                self.tumor_masks.append(mask)
                ii, jj = np.nonzero(mask)
                self.tumors.append({
                    "index": len(self.tumors),
                    "center_pixel": (int(cx), int(cy)),
                    "center_m": (float(cx * self.dx), float(cy * self.dy)),
                    "target_max_dimension_m": float(max_dim),
                    "extent_m": (float((ii.max() - ii.min() + 1) * self.dx),
                                 float((jj.max() - jj.min() + 1) * self.dy)),
                    "area_m2": float(mask.sum() * self.dx * self.dy),
                    "contour": contour,
                })
                placed = True
                break
            if not placed:
                continue   # keep trying remaining requests; failures are reported

        self.tumor_report = {
            "requested": requested,
            "placed": len(self.tumors),
            "fully_successful": len(self.tumors) == requested,
            "placement_attempts": attempts_total,
        }
        if len(self.tumors) < requested:
            warnings.warn(
                f"Placed {len(self.tumors)} of {requested} requested tumors "
                f"(no valid position found). See BreastMap.tumor_report.",
                stacklevel=2,
            )
        return self

    def _sample_contour(self, rng, max_dim_m):
        """Random polar/Fourier radial contour, rescaled so its extent <= max_dim_m.

        r(theta) = R0 [ 1 + sum_k a_k cos(k theta + phi_k) + sum_j hr_j exp(-d_j^2 / 2 w_j^2) ]
        with spicule heights hr_j relative to R0. sum|a_k| is capped so the base
        radius stays positive; the contour is star-shaped, hence never self-intersects.
        """
        K = self.FOURIER_ORDER
        kind = str(rng.choice(["smooth", "lobulated", "irregular", "spiculated"]))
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
        r_max = self._radial(dense, contour).max()
        contour["R0_m"] = float(0.5 * max_dim_m / r_max)
        contour["r_max_rel"] = float(r_max)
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

    def _tumor_window_mask(self, cx, cy, contour):
        """Rasterise the contour in a bounding window; None if the window leaves the domain."""
        r_phys = contour["R0_m"] * contour["r_max_rel"]
        hw_i = int(np.ceil(r_phys / self.dx)) + 1
        hw_j = int(np.ceil(r_phys / self.dy)) + 1
        i0, i1 = cx - hw_i, cx + hw_i + 1
        j0, j1 = cy - hw_j, cy + hw_j + 1
        if i0 < 0 or j0 < 0 or i1 > self.Nx or j1 > self.Ny:
            return None
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        X = (ii - cx) * self.dx
        Y = (jj - cy) * self.dy
        rho = np.hypot(X, Y)
        theta = np.arctan2(Y, X)
        wmask = rho <= contour["R0_m"] * self._radial(theta, contour)
        return (i0, i1, j0, j1), wmask

    # -- scatterers ----------------------------------------------------------- #
    def applySpeckle(self):
        """Generate micro-scale point scatterers for pulse-echo speckle (optional).

        Density rule (Sec. 6.1): n_s = 2 / lambda^2 per unit area, with
        lambda = c_local / f, where c_local is the (read-only) sound speed of the
        pixel's tissue and f = ``scatterer_frequency_hz`` (default 5 MHz, a
        placeholder: set it with ``configureSpeckle``). The number of scatterers
        per pixel is Poisson(n_s * dx * dy); each is placed uniformly within its
        pixel and given a unit-variance Gaussian amplitude.

        Results go ONLY to ``self.scatterers``; sos_map, rho_map and label_map
        are never modified.
        """
        if not self.scatterers_enabled:
            self.scatterers = None
            return self

        f = self.scatterer_frequency_hz
        lam = self.sos_map / f
        expected = 2.0 / lam ** 2 * self.dx * self.dy
        counts = self._rng_speckle.poisson(expected)
        flat_idx = np.repeat(np.arange(self.Nx * self.Ny), counts.ravel())
        ix, iy = np.unravel_index(flat_idx, (self.Nx, self.Ny))
        n = flat_idx.size
        rng = self._rng_speckle
        self.scatterers = {
            "x_m": (ix + rng.uniform(-0.5, 0.5, n)) * self.dx,
            "y_m": (iy + rng.uniform(-0.5, 0.5, n)) * self.dy,
            "amplitude": rng.standard_normal(n),
            "host_label": self.label_map[ix, iy].copy(),
            "frequency_hz": f,
            "density_rule": "n_s = 2/lambda^2 per m^2, lambda = c_local/f",
            "count": int(n),
        }
        return self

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
            "convention": "skin excluded; IDC pixels counted as host fibroglandular tissue",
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

        host = np.where(self.label_map == IDC, FIBROGLANDULAR, self.label_map)
        if (np.diff(host.astype(int), axis=1) < 0).any():
            errs.append("layer order Epidermis -> Dermis -> Adipose -> Fibroglandular violated")
        for lab in (EPIDERMIS, DERMIS, ADIPOSE, FIBROGLANDULAR):
            if not (host == lab).any(axis=1).all():
                errs.append(f"{LABEL_NAMES[lab]} has zero thickness in some column")

        for lab in LABEL_NAMES:
            sel = self.label_map == lab
            if sel.any():
                if np.unique(self.sos_map[sel]).size != 1 or np.unique(self.rho_map[sel]).size != 1:
                    errs.append(f"{LABEL_NAMES[lab]} is not homogeneous")

        if self.tumor_masks:
            union = np.zeros(shape, dtype=bool)
            for m in self.tumor_masks:
                if (m & union).any():
                    errs.append("tumor masks overlap")
                union |= m
            if self._fg_mask is None or not (union <= self._fg_mask).all():
                errs.append("a tumor is not fully inside the fibroglandular mask")
            else:
                inner = ndimage.binary_erosion(self._fg_mask, structure=np.ones((3, 3), bool), border_value=0)
                if not (union <= inner).all():
                    errs.append("a tumor touches the adipose interface or a domain boundary")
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
            if not all(len(self.scatterers[k]) == n for k in ("x_m", "y_m", "amplitude", "host_label")):
                errs.append("scatterer arrays have inconsistent lengths")

        if errs:
            raise ValueError("BreastMap validation failed:\n  - " + "\n  - ".join(errs))
        return self