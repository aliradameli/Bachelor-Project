from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions

from breast_map import BreastMap
from beacon_map import BeaconMap

from clean_up import delete_h5_files

plt.style.use("default")
BASE_SEED = 0

def points_to_elements(p, n_points, element_length):
        """Average the traces of adjacent sensor points into one trace per element.

        p : (Nt, n_points) or (n_points, Nt) pressure recorded by k-Wave.
        Returns an (Nt, n_points // element_length) array.
        """
        if p.shape[0] == n_points and p.shape[1] != n_points:   # (n_points, Nt) -> (Nt, n_points)
            p = p.T
        assert p.shape[1] == n_points, f"expected {n_points} sensor points, got {p.shape}"
        return p.reshape(p.shape[0], -1, element_length).mean(axis=2)

# --- Case / reproducibility ---------------------------------------------------
np.random.seed(BASE_SEED)

# --- Computational grid -------------------------------------------------------
dx = dy = 20e-6                      # grid spacing [m]
Ny = 5 * 1024//2                   # grid points (lateral y depth)
Nx = 4 * 1024//2
C_REF = 1540                         # reference sound speed [m/s] used for the time step
T_END = 3.32e-5                         # simulated time [s]
CFL = 0.5

grid = kWaveGrid([Nx, Ny], [dx, dy])
grid.makeTime(c=C_REF, t_end=T_END, cfl=CFL)

# --- Sensor array (elements are sums of adjacent grid points) -----------------
def um_to_grid(length_um: float) -> int:
    """Convert a length in micrometres to a whole number of grid points."""
    return round(length_um * 1e-6 / dx)

N_ELEMENTS = 64
ELEMENT_LENGTH = um_to_grid(300)     # 30 grid points  (300 um)
ELEMENT_PITCH_GAP = um_to_grid(20)   # 2 grid points   (20 um kerf between elements)

# --- Beacon / source location (grid indices) ----------------------------------
BEACON_COL = Nx // 2                 # lateral centre
BEACON_ROW = 9 * Ny // 10             # depth: 3/4 of the domain = 3.07 cm
BEACON_SIZE = 200e-6                 # side of the square beacon [m]
BEACON_SOS = 2000                    # [m/s]
BEACON_RHO = 1500                    # [kg/m^3]

# --- Source pulse -------------------------------------------------------------
F0 = 5e6                             # centre frequency [Hz]
NUM_CYCLES = 1

# --- Output folders -----------------------------------------------------------
SOS_DIR, DEN_DIR = Path("sos_data"), Path("den_data")
RF_DIR, IMG_DIR = Path("output_rf_data"), Path("img")
TUMOR_FIB_DIR = Path("tumor_fibroglandular")

for d in (SOS_DIR, DEN_DIR, RF_DIR, IMG_DIR):
    d.mkdir(exist_ok=True)

print(f"dt = {grid.dt:.3e} s, Nt = {grid.Nt}")


element_pattern = np.r_[np.ones(ELEMENT_LENGTH, bool), np.zeros(ELEMENT_PITCH_GAP, bool)]
aperture_row = np.tile(element_pattern, N_ELEMENTS)         # lateral profile of the array
margin = (Nx - aperture_row.size) // 2

sensor_mask = np.zeros((Nx, Ny), dtype=bool)
sensor_mask[margin:margin + aperture_row.size, 0] = aperture_row
sensor = kSensor(mask=sensor_mask, record=["p"])
# One-cycle sine burst at F0, zero-padded to the full simulation length
t_pulse = np.arange(0, NUM_CYCLES / F0, grid.dt)
pulse = np.sin(2 * np.pi * F0 * t_pulse)      # NOTE: unwindowed; apply a Gaussian/Hann window to narrow the band
source_signal = np.zeros(grid.Nt)
source_signal[:pulse.size] = pulse

# Point source at the beacon
source_mask = np.zeros((Nx, Ny), dtype=bool)
source_mask[BEACON_COL, BEACON_ROW] = True

source = kSource()
source.p_mask = source_mask.astype(float)
source.p = np.tile(source_signal, (int(source_mask.sum()), 1))   # (n_source_points, Nt)

int(source_mask.sum())

N_SENSOR_POINTS = int(sensor_mask.sum())
assert N_SENSOR_POINTS == N_ELEMENTS * ELEMENT_LENGTH
N_SENSOR_POINTS

CASE_ID = 0                          # also used in every output file name
BASE_SEED = 10000

for CASE_ID in range(1000):

    breast = BreastMap(Nx, Ny, dx, dy, rndseed=BASE_SEED + CASE_ID)
    breast.addHomogeneous().addEpidermis().addDermis().addSubstance().addTumors().addFibroglandular().addSpeckle()


    beacon = BeaconMap(breast.get_sos(), breast.get_rho(), dx=dx, dy=dy,
                    numbers_of_sensors=N_ELEMENTS,
                    sensor_length=ELEMENT_LENGTH, pitch=ELEMENT_PITCH_GAP)

    beacon.addRectangleAt(depth=BEACON_ROW * dy,
                        distance_from_right=BEACON_COL * dx,
                        length=BEACON_SIZE, width=BEACON_SIZE,
                        high_sos_val=BEACON_SOS, high_rho_val=BEACON_RHO)

    sos_map = beacon.get_sos()
    rho_map = beacon.get_rho()


    medium = kWaveMedium(sound_speed=sos_map, density=rho_map)
    sensor = kSensor(mask=sensor_mask, record=["p"])
    source = kSource()
    source.p_mask = source_mask.astype(float)
    source.p = np.tile(source_signal, (int(source_mask.sum()), 1))   # (n_source_points, Nt)


    sim_options = SimulationOptions(pml_inside=False, save_to_disk=True)
    exec_options = SimulationExecutionOptions(is_gpu_simulation=True, backend="CUDA")
    # CPU fallback: exec_options = SimulationExecutionOptions(is_gpu_simulation=False)

    sensor_data = kspaceFirstOrder2D(grid, source, sensor, medium,
                                    simulation_options=sim_options,
                                    execution_options=exec_options)



    rf_data = points_to_elements(sensor_data["p"], N_SENSOR_POINTS, ELEMENT_LENGTH)
    np.save(RF_DIR / TUMOR_FIB_DIR / f"rf_data_tumor_fibroglandular_{CASE_ID}.npy", rf_data)
    delete_h5_files()