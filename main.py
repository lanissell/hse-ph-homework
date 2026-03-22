import numpy as np
from dumbbell import *
from rotation_quaternions import *

delta_t = 0.01

# Положение системы:
dumbbell = Dumbbell(0.55, 5, 0.8, 1)

# Скорости:
v_c = np.array([0.0, 0.0, 0.0])
w = np.array([0.1, 30.0, 0.1])

# Внешние силы и моменты:
W_c = np.array([0.0, 0.0, 0.0])
M_c = np.array([0.0, 0.0, 0.0])

draw_dumbbell(dumbbell)

for i in range(100000):

    v_c += W_c * delta_t
    dumbbell.r_c += v_c * delta_t

    p_i, q_i, r_i = rotate_r(inverse(dumbbell.Q), w)
    M_cx_i, M_cy_i, M_cz_i = rotate_r(inverse(dumbbell.Q), M_c)

    k1 = euler_eq(p_i, q_i, r_i, M_cx_i, M_cy_i, M_cz_i, dumbbell.A, dumbbell.B, dumbbell.C)

    mid = np.array([p_i, q_i, r_i]) + 0.5 * delta_t * k1

    k2 = euler_eq(mid[0], mid[1], mid[2], M_cx_i, M_cy_i, M_cz_i, dumbbell.A, dumbbell.B, dumbbell.C)

    p_i, q_i, r_i = np.array([p_i, q_i, r_i]) + delta_t * k2

    w = rotate_r(dumbbell.Q, [p_i, q_i, r_i])

    Q_dot = 0.5 * multiply(np.array([0, w[0], w[1], w[2]]), dumbbell.Q)
    dumbbell.Q += Q_dot * delta_t

    q_norm = np.linalg.norm(dumbbell.Q)
    dumbbell.Q /= q_norm

    # --- отрисовка ---
    draw_dumbbell(dumbbell)
    plt.pause(delta_t)
