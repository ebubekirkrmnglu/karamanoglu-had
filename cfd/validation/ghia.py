"""Lid-driven cavity reference data.

Source: U. Ghia, K.N. Ghia, C.T. Shin, J. Comput. Phys. 48 (1982) 387-411, Table I (u on the vertical
centreline x=0.5) and Table II (v on the horizontal centreline y=0.5), values transcribed from the 17-point
arrays published in the OpenLB cavity2d example (u, Re=100 and Re=1000) and from the Re=100 v table
reproduced in public course material. v data is limited to the points that could be cross-checked.
"""
import numpy as np

# y-coordinates (j/128) of Ghia's 17 u-profile points, from the wall (y=0) to the lid (y=1)
GHIA_Y = np.array([0.0, 7, 8, 9, 13, 22, 36, 58, 64, 79, 94, 109, 122, 123, 124, 125, 128]) / 128.0

GHIA_U = {
    100: np.array([0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581,
                   -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.0]),
    1000: np.array([0.0, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805, -0.10648, -0.06080,
                    0.05702, 0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928, 1.0]),
}

# v along the horizontal centreline (Re=100): verified subset only
GHIA_V100_X = np.array([0.0938, 0.1563, 0.2266, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688])
GHIA_V100 = np.array([0.12317, 0.16077, 0.17507, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906])
