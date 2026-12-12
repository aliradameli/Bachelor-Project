"""Beacon generator: draws high-SOS / high-density reference structures on top of
an existing (sos_map, rho_map) pair. Moved out of BreastMap unchanged in logic.
More beacon shapes can be added here later.
"""
import numpy as np
import cv2 as cv
from grid_utils import GridUnits

import warnings


class BeaconMap(GridUnits):
    def __init__(self, sos_map, rho_map, dx, dy,
                 numbers_of_sensors=32, sensor_length=30, pitch=2):
        self.sos_map = np.array(sos_map, dtype=float, copy=True)
        self.rho_map = np.array(rho_map, dtype=float, copy=True)
        self.Nx, self.Ny = self.sos_map.shape
        self.dx = dx
        self.dy = dy
        self.numbers_of_sensors = numbers_of_sensors
        self.sensor_length = sensor_length
        self.pitch = pitch
        self.one_beacon_depth = int(3 * self.Ny / 4)

    def addBeacon(self, beacon_width=32, high_sos_val=2000, high_rho_val=2000):
        """Staircase of square beacons (width given in microns)."""
        beacon_width = self.microns2pixels(beacon_width)
        beacon_number = self.Nx // beacon_width
        beacon_thickness = self.Ny // beacon_number
        for i in range(0, beacon_number):
            self.sos_map[i * beacon_width:(i + 1) * beacon_width,
                         i * beacon_thickness:(i + 1) * beacon_thickness] = high_sos_val
            self.rho_map[i * beacon_width:(i + 1) * beacon_width,
                         i * beacon_thickness:(i + 1) * beacon_thickness] = high_rho_val
        return self

    def addRectangularBeacon(self, high_sos_val=2000, high_rho_val=2000):
        pattern_length = self.pitch + self.sensor_length
        imaging_area_length = pattern_length * self.numbers_of_sensors
        x0 = (self.Nx - imaging_area_length) / 2
        Ny = self.Ny
        # cv.rectangle points are (col, row) = (depth index, lateral index) for (Nx, Ny) arrays
        for m, v in ((self.sos_map, high_sos_val), (self.rho_map, high_rho_val)):
            cv.rectangle(m, (int(Ny / 4 / 2), int(x0)),
                         (int(Ny / 2 / 2), int(x0 + imaging_area_length / 3)), v, -1)
            cv.rectangle(m, (int(Ny / 2 / 2), int(x0 + imaging_area_length / 3)),
                         (int(3 * Ny / 4 / 2), int(x0 + 2 * imaging_area_length / 3)), v, -1)
            cv.rectangle(m, (int(3 * Ny / 4 / 2), int(x0 + 2 * imaging_area_length / 3)),
                         (int(Ny / 2), int(x0 + imaging_area_length)), v, -1)
        return self

    def addFlatBeacon(self, depth, thickness, high_sos_val=2000, high_rho_val=2000):
        self.sos_map[:, depth - thickness:depth + thickness] = high_sos_val
        self.rho_map[:, depth - thickness:depth + thickness] = high_rho_val
        return self

    def addOnePointBeacon(self, frequency, high_sos_val=2000, high_rho_val=2000):
        """frequency in MHz; beacon size = lambda/2 (lambda computed with c = 1500 m/s)."""
        depth = self.one_beacon_depth
        wavelength = int(self.microns2pixels(1500 / frequency))
        width = wavelength // 2
        thickness = width
        for m, v in ((self.sos_map, high_sos_val), (self.rho_map, high_rho_val)):
            cv.rectangle(m, (depth, int(self.Nx / 2 - width / 2)),
                         (depth + thickness, int(width / 2 + self.Nx / 2)), v, -1)
        return self

    def addRectangleAt(self, depth, distance_from_right, length, width,
                       high_sos_val=2000, high_rho_val=2000):
        """Rectangular beacon centered at a point given in meters.

        depth               : distance of the center from the top surface (axis 1, dy)  [m]
        distance_from_right : distance of the center from the right edge (axis 0, dx)   [m]
                              (x grows to the right, i.e. the right edge is x = Nx*dx)
        length              : lateral (left-right) extent  [m]
        width               : axial (depth) extent         [m]
        Parts outside the map are clipped (a warning is issued); the rectangle is at
        least one pixel in each direction.
        """
        cx = self.Nx * self.dx - distance_from_right     # center, meters from the left edge
        cz = depth

        def span(center, size, step, n):
            lo = int(round((center - size / 2) / step))
            hi = int(round((center + size / 2) / step))
            if hi <= lo:                                  # keep at least 1 pixel
                hi = lo + 1
            return lo, hi, max(lo, 0), min(hi, n)

        x_lo, x_hi, x0, x1 = span(cx, length, self.dx, self.Nx)
        z_lo, z_hi, z0, z1 = span(cz, width, self.dy, self.Ny)
        if x1 <= x0 or z1 <= z0:
            warnings.warn("Rectangle lies completely outside the map; nothing drawn.")
            return self
        if (x0, x1, z0, z1) != (x_lo, x_hi, z_lo, z_hi):
            warnings.warn("Rectangle partly outside the map; it was clipped.")
        self.sos_map[x0:x1, z0:z1] = high_sos_val
        self.rho_map[x0:x1, z0:z1] = high_rho_val
        return self

    def get_sos(self):
        return self.sos_map.copy()

    def get_rho(self):
        return self.rho_map.copy()