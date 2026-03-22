import numpy as np
from matplotlib import pyplot as plt

from rotation_quaternions import rotate

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

class Dumbbell:
    def __init__(self, plate_size: float, plate_weight: float,
                 handle_length: float, handle_weight: float):
        self.plate_size = plate_size
        self.plate_weight = plate_weight
        self.handle_length = handle_length
        self.handle_weight = handle_weight

        self.plate_thickness = plate_size * 0.1
        self.handle_thickness = handle_length * 0.05

        total_mass = 2 * plate_weight + handle_weight

        z_c_handle = 0.0
        z_c_plate1 = handle_length / 2.0
        z_c_plate2 = -handle_length / 2.0

        z_c = (plate_weight * z_c_plate1 + plate_weight * z_c_plate2 +
               handle_weight * z_c_handle) / total_mass

        z_c_handle -= z_c
        z_c_plate1 -= z_c
        z_c_plate2 -= z_c

        p = plate_size / 2
        t = self.plate_thickness / 2
        h = self.handle_length / 2
        ht = self.handle_thickness / 2

        self._local_points = np.array([
            [ p,  p, z_c_plate1 + t],
            [ p, -p, z_c_plate1 + t],
            [-p, -p, z_c_plate1 + t],
            [-p,  p, z_c_plate1 + t],
            [ p,  p, z_c_plate1 - t],
            [ p, -p, z_c_plate1 - t],
            [-p, -p, z_c_plate1 - t],
            [-p,  p, z_c_plate1 - t],

            [ p,  p, z_c_plate2 + t],
            [ p, -p, z_c_plate2 + t],
            [-p, -p, z_c_plate2 + t],
            [-p,  p, z_c_plate2 + t],
            [ p,  p, z_c_plate2 - t],
            [ p, -p, z_c_plate2 - t],
            [-p, -p, z_c_plate2 - t],
            [-p,  p, z_c_plate2 - t],

            [ ht,  ht, z_c_handle + h],
            [ ht, -ht, z_c_handle + h],
            [-ht, -ht, z_c_handle + h],
            [-ht,  ht, z_c_handle + h],
            [ ht,  ht, z_c_handle - h],
            [ ht, -ht, z_c_handle - h],
            [-ht, -ht, z_c_handle - h],
            [-ht,  ht, z_c_handle - h],
        ]).T
        self.A = (1/6) * plate_weight * plate_size ** 2 + plate_weight * (handle_length ** 2)/2 + (1/12) * handle_weight * handle_length ** 2
        self.B = self.A
        self.C = (1/3) * plate_weight * plate_size ** 2
        self.r_c = np.array([0.0, 0.0, 0.0])
        self.Q = np.array([1.0, 0.0, 0.0, 0.0])

    def get_world_points(self):
        return rotate(self.Q, self._local_points) + self.r_c.reshape(3, 1)

def draw_dumbbell(dumbbell: Dumbbell):
    ax.clear()

    def draw_cuboid(pts, color, linewidth=2):
        for i in range(4):
            j = (i + 1) % 4
            ax.plot([pts[0, i], pts[0, j]],
                    [pts[1, i], pts[1, j]],
                    [pts[2, i], pts[2, j]],
                    c=color, linewidth=linewidth)
        for i in range(4, 8):
            j = 4 + (i - 3) % 4 if i == 7 else i + 1
            ax.plot([pts[0, i], pts[0, j]],
                    [pts[1, i], pts[1, j]],
                    [pts[2, i], pts[2, j]],
                    c=color, linewidth=linewidth)
        for i in range(4):
            ax.plot([pts[0, i], pts[0, i + 4]],
                    [pts[1, i], pts[1, i + 4]],
                    [pts[2, i], pts[2, i + 4]],
                    c=color, linewidth=linewidth)

    points = dumbbell.get_world_points()

    draw_cuboid(points[:, 0:8], 'blue')
    draw_cuboid(points[:, 8:16], 'blue')
    draw_cuboid(points[:, 16:24], 'black')

    ax.scatter([dumbbell.r_c[0]],
               [dumbbell.r_c[1]],
               [dumbbell.r_c[2]],
               c='red', s=2, marker='o')

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    plt.draw()
