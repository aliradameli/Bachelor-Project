import numpy as np
class HomogeneousMap:
    def __init__(self, Nx, Ny, dx, dy, sos_val=1500, rho_val=1000):
        self.Nx = Nx
        self.Ny = Ny
        self.dx = dx
        self.dy = dy
        self.sos_map = np.full((Nx, Ny), sos_val)
        self.rho_map = np.full((Nx, Ny), rho_val)
        
    def get_sos(self):
        return self.sos_map.copy()

    def get_rho(self):
        return self.rho_map.copy()