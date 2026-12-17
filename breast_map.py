import numpy as np
from decimal import Decimal
from grid_utils import GridUnits

class BreastMap(GridUnits):
    # Research reference ranges (simplified_breast_phantom_research-2.md): (mean, +/- half-width)
    # Epidermis / dermis: only means are given in the research (Moran 1995 proxy) -> +/-3% added by us.
    EPI_SOS,  EPI_RHO,  EPI_T_UM  = (1645.0, 49.35), (1150.0, 34.5), (104.0, 19.0)     # thickness: Wang 2025
    DERM_SOS, DERM_RHO, DERM_T_UM = (1595.0, 47.85), (1100.0, 33.0), (1850.0, 520.0)   # thickness: Wang 2025
    ADI_SOS,  ADI_RHO = (1440.2, 20.9), (911.0, 53.0)    # Li 2022
    FGT_SOS,  FGT_RHO = (1540.0, 15.0), (1041.0, 45.3)   # Li 2022
    TUMOR_SOS = (1548.0, 100.3)     # m/s (Li 2022)
    TUMOR_RHO = (1145.0, 100.0)      # kg/m^3 (Li 2022 / Sanchez 2017)
    MAX_T1_RADIUS_M = 0.005        # 20 mm max diameter -> 10 mm max radius
    BIRADS_ADIPOSE = {"A": 0.95, "B": 0.85, "C": 0.66, "D": 0.40}   # adipose area fraction
    MAX_DEPTH_M = 0.062                                              # 62 mm

    def __init__(self, Nx, Ny, dx, dy, rndseed, birads="B"):
        assert Ny * dy <= self.MAX_DEPTH_M + 1e-9, "depth exceeds 62 mm"
        self.Nx = Nx
        self.Ny = Ny
        self.dx = dx
        self.dy = dy
        self.birads = birads
        np.random.seed(rndseed)
        # Initialize empty maps
        self.sos_map = np.zeros((Nx, Ny))
        self.rho_map = np.zeros((Nx, Ny))
        # Internal tracking for layers
        self.epi_thickness = 0
        self.total_skin_thickness = 0
        self.fgt_start = 0

    def _thickness_pixels(self, mean_um, half_um):
        """Random thickness in pixels from [mean-half, mean+half] um; never below 1 pixel
        (the epidermis can be sub-pixel on coarse grids)."""
        low = max(1, self.microns2pixels(mean_um - half_um))
        high = max(low, self.microns2pixels(mean_um + half_um))
        return int(np.random.randint(low, high + 1))

    @staticmethod
    def _uniform(mean_half):
        m, h = mean_half
        return np.random.uniform(m - h, m + h)
    
    def addHomogeneous(self, sos_val=1540.0, rho_val=1000.0):
        self.sos_map = np.full((self.Nx, self.Ny), sos_val, dtype=np.float64)
        self.rho_map = np.full((self.Nx, self.Ny), rho_val, dtype=np.float64)
        return self
    
    def addSpeckle(self, speckle_std=0.05, mask=None):
            """Applies multiplicative speckle to sos_map and rho_map."""
            region = np.ones((self.Nx, self.Ny), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
            if not np.any(region):
                return self

            s_sos = np.clip(np.random.normal(1.0, speckle_std, region.sum()), 0.5, 1.5)
            s_rho = np.clip(np.random.normal(1.0, speckle_std, region.sum()), 0.5, 1.5)

            self.sos_map[region] *= s_sos
            self.rho_map[region] *= s_rho
            return self
    
    def addEpidermis(self, var=2.5):
        """
        Epidermis, first layer at the skin surface (no coupling gel, per research).
        var: std of Gaussian noise per pixel. 0 = strictly homogeneous layer (research baseline).
        """
        # 1. Thickness 104 +/- 19 um (Wang 2025), SoS and density from research table
        epiderm_thickness = self._thickness_pixels(*self.EPI_T_UM)
        sos_val = self._uniform(self.EPI_SOS)   # 1645 +/- 49.35 m/s
        rho_val = self._uniform(self.EPI_RHO)   # 1150 +/- 34.5 kg/m^3

        # 2. Layer boundaries
        start = 0
        end = start + epiderm_thickness

        # 3. Populate maps
        self.sos_map[:, start:end] = np.random.normal(sos_val, var, (self.Nx, epiderm_thickness))
        self.rho_map[:, start:end] = np.random.normal(rho_val, var, (self.Nx, epiderm_thickness))

        self.epi_thickness = end
        return self

    def addDermis(self, var=2.5):
        """Dermis placed after the epidermis."""
        # 1. Thickness 1.85 +/- 0.52 mm (Wang 2025)
        derm_thickness = self._thickness_pixels(*self.DERM_T_UM)

        # 2. Acoustic properties
        sos_val = self._uniform(self.DERM_SOS)  # 1595 +/- 47.85 m/s
        rho_val = self._uniform(self.DERM_RHO)  # 1100 +/- 33 kg/m^3

        # 3. Boundaries
        start = self.epi_thickness
        end = start + derm_thickness

        # 4. Update maps
        self.sos_map[:, start:end] = np.random.normal(sos_val, var, (self.Nx, derm_thickness))
        self.rho_map[:, start:end] = np.random.normal(rho_val, var, (self.Nx, derm_thickness))

        # 5. Total skin depth (epidermis + dermis)
        self.total_skin_thickness = end
        return self

    def addSubstance(self, var=2.5):
        """
        Initially fills the substance region (after skin) down to `self.Ny` with
        adipose tissue, sets `self.fgt_start` to the BI-RADS boundary so
        `addFibroglandular` later reclaims the lower region.
        """
        adi_sos = self._uniform(self.ADI_SOS)   # 1440.2 +/- 20.9 m/s
        adi_rho = self._uniform(self.ADI_RHO)   # 911 +/- 53 kg/m^3

        start = self.total_skin_thickness
        remaining_depth = max(0, self.Ny - start)
        adi_depth = int(round(self.BIRADS_ADIPOSE[self.birads] * remaining_depth))
        self.fgt_start = start + adi_depth

        if remaining_depth > 0:
            self.sos_map[:, start:] = np.random.normal(adi_sos, var, (self.Nx, remaining_depth))
            self.rho_map[:, start:] = np.random.normal(adi_rho, var, (self.Nx, remaining_depth))
        return self

    def addFibroglandular(self, var=2.5):
        """
        Fills the lower substance region (from `self.fgt_start` to `Ny`) with
        fibroglandular tissue.
        """
        fgt_sos = self._uniform(self.FGT_SOS)   # 1540 +/- 15 m/s
        fgt_rho = self._uniform(self.FGT_RHO)   # 1041 +/- 45.3 kg/m^3

        start = self.fgt_start if self.fgt_start > 0 else self.total_skin_thickness
        fgt_depth = max(0, self.Ny - start)

        if fgt_depth > 0:
            self.sos_map[:, start:] = np.random.normal(fgt_sos, var, (self.Nx, fgt_depth))
            self.rho_map[:, start:] = np.random.normal(fgt_rho, var, (self.Nx, fgt_depth))
        return self
    
    def _make_tumor_mask(self, cx, cy, r0_px, max_y, alpha=0.15, p=1.0, K=10,
                         n_sp=6, h=0.25, w=0.12, eta=1.0, psi=None):
        """Builds a 2D boolean mask for a non-elliptical early-stage IDC contour."""
        if psi is None:
            psi = np.random.uniform(0.0, 2.0 * np.pi)

        u_k = np.random.uniform(0.5, 1.0, size=max(0, K - 1))
        phi_k = np.random.uniform(0.0, 2.0 * np.pi, size=max(0, K - 1))
        h_j = h * np.random.uniform(0.5, 1.0, size=n_sp) if n_sp > 0 else np.array([])
        theta_j = np.random.uniform(0.0, 2.0 * np.pi, size=n_sp) if n_sp > 0 else np.array([])

        pad = int(np.ceil(r0_px * (1.0 + alpha + h) * max(1.0, eta, 1.0 / max(eta, 1e-3)))) + 2
        x0 = max(0, int(round(cx)) - pad)
        x1 = min(self.Nx, int(round(cx)) + pad + 1)
        y0 = max(self.total_skin_thickness, int(round(cy)) - pad)
        y1 = min(self.Ny, max_y, int(round(cy)) + pad + 1)
        if x0 >= x1 or y0 >= y1:
            return None

        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
        dx_px = (gx - cx) * self.dx
        dy_px = (gy - cy) * self.dy

        cos_p, sin_p = np.cos(-psi), np.sin(-psi)
        rx = (cos_p * dx_px - sin_p * dy_px) / max(eta, 1e-6)
        ry = (sin_p * dx_px + cos_p * dy_px) * max(eta, 1e-6)

        dist_m = np.hypot(rx, ry)
        theta = np.arctan2(ry, rx)

        fourier = np.zeros_like(theta)
        for idx, k in enumerate(range(2, K + 1)):
            fourier += alpha * (k ** (-p)) * u_k[idx] * np.cos(k * theta + phi_k[idx])

        spicules = np.zeros_like(theta)
        for j in range(n_sp):
            dtheta = np.angle(np.exp(1j * (theta - theta_j[j])))
            spicules += h_j[j] * np.exp(-(dtheta ** 2) / (2.0 * (w ** 2)))

        r0_m = r0_px * min(self.dx, self.dy)
        r_contour_m = np.maximum(0.2 * r0_m, r0_m * (1.0 + fourier) + r0_m * spicules)

        local_mask = dist_m <= r_contour_m
        if not np.any(local_mask):
            return None

        full_mask = np.zeros((self.Nx, self.Ny), dtype=bool)
        full_mask[x0:x1, y0:y1] = local_mask
        return full_mask

    
    def _sample_center_x(self):
        """Samples cx with ~90% probability inside [0.35 * Nx, 0.65 * Nx]."""
        x_min = 1.0
        x_max = float(self.Nx - 2)
        mid_lo = max(x_min, 0.35 * self.Nx)
        mid_hi = min(x_max, 0.65 * self.Nx)

        if mid_hi <= mid_lo:
            return np.random.uniform(x_min, x_max)

        if np.random.rand() < 0.9:
            return np.random.uniform(mid_lo, mid_hi)

        left_len = max(0.0, mid_lo - x_min)
        right_len = max(0.0, x_max - mid_hi)
        if left_len + right_len <= 1e-6:
            return np.random.uniform(mid_lo, mid_hi)

        if np.random.rand() < (left_len / (left_len + right_len)):
            return np.random.uniform(x_min, mid_lo)
        return np.random.uniform(mid_hi, x_max)

    def _apply_porous_texture(self, mask, sos_val, rho_val, gauss_std=2.5, speckle_std=0.12):
        """Applies Gaussian noise and multiplicative speckle inside a tumor mask."""
        n_pix = int(np.sum(mask))
        if n_pix == 0:
            return

        g_sos = np.random.normal(0.0, gauss_std, n_pix) if gauss_std > 0 else 0.0
        g_rho = np.random.normal(0.0, gauss_std * 0.6, n_pix) if gauss_std > 0 else 0.0

        if speckle_std > 0:
            s_sos = np.clip(np.random.normal(1.0, speckle_std, n_pix), 0.5, 1.5)
            s_rho = np.clip(np.random.normal(1.0, speckle_std, n_pix), 0.5, 1.5)
        else:
            s_sos = 1.0
            s_rho = 1.0

        self.sos_map[mask] = sos_val * s_sos + g_sos
        self.rho_map[mask] = rho_val * s_rho + g_rho

    def addTumors(self, var=2.5, speckle_std=0.12, min_tumors=1, max_tumors=3, max_attempts=500):
        """
        Places non-overlapping early-stage (T1) IDC tumors within the adipose region
        (after skin and strictly not exceeding `adi_depth` / `self.fgt_start`).
        """
        
        lo = max(1, int(min_tumors))
        hi = max(lo, int(max_tumors))
        target_count = int(np.random.randint(lo, hi + 1))

        sub_start = self.total_skin_thickness
        max_y = self.fgt_start if self.fgt_start > sub_start else self.Ny
        if max_y <= sub_start:
            return self

        min_cell = min(self.dx, self.dy)
        r0_min_m = min(0.0015, 0.5 * self.MAX_T1_RADIUS_M)
        r0_max_m = self.MAX_T1_RADIUS_M

        occupied = np.zeros((self.Nx, self.Ny), dtype=bool)
        placed = 0
        attempts = 0

        while placed < target_count and attempts < max_attempts:
            attempts += 1
            scale_relax = 1.0 if attempts < max_attempts // 2 else 0.6
            r0_m = np.random.uniform(r0_min_m, r0_max_m) * scale_relax
            r0_px = max(2.0, r0_m / min_cell)

            if self.Nx <= 2 or (max_y - sub_start) <= 2:
                break

            cx = self._sample_center_x()
            cy = np.random.uniform(sub_start + 1.0, max_y - 1.0)
            eta = np.random.uniform(0.75, 1.35)

            mask = self._make_tumor_mask(cx, cy, r0_px, max_y=max_y, eta=eta)
            if mask is None:
                continue

            pad_px = 25
            safe_top = min(max_y, sub_start + pad_px)
            safe_bot = max(safe_top, max_y - pad_px)

            # Strictly inside adipose with safety margin from skin and FGT, and non-overlapping
            if np.any(mask[:, :safe_top]) or np.any(mask[:, safe_bot:]):
                continue
            if np.any(mask & occupied):
                continue

            sos_val = self._uniform(self.TUMOR_SOS)
            rho_val = self._uniform(self.TUMOR_RHO)

            self._apply_porous_texture(
                mask=mask,
                sos_val=sos_val,
                rho_val=rho_val,
                gauss_std=var,
                speckle_std=speckle_std,
            )
            occupied |= mask
            placed += 1

        self.tumor_mask = occupied
        self.target_num_tumors = target_count
        self.num_tumors = placed
        return self

    def build(self):
        return self.addEpidermis().addDermis().addSubstance().addTumors().addFibroglandular()

    def get_sos(self):
        return self.sos_map.copy()

    def get_rho(self):
        return self.rho_map.copy()