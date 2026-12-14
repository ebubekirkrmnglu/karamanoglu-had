"""Regenerate the example meshes and cases:  python examples/make_examples.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cfd.core.case import Case, mesh_ref_from  # noqa: E402
import math  # noqa: E402

from cfd.mesh.generate.structured import naca4_cgrid, rect_hgrid  # noqa: E402
from cfd.mesh.io import read_mesh, write_mesh  # noqa: E402
from cfd.physics.materials import builtin_materials  # noqa: E402

NOSLIP = {"type": "wall_noslip", "params": {}}
SOLVER = {"incompressible": {"coupling": "simplec", "convection": "linear_upwind", "alpha_u": 0.9, "alpha_p": 0.9,
                             "max_iterations": 3000, "residual_targets": {"continuity": 1e-6, "x-velocity": 1e-6, "y-velocity": 1e-6}},
          "initialization": {"velocity": [0.0, 0.0], "pressure": 0.0}, "reference_temperature": 288.15}


def make(name, mesh, bcs, regime, turb, mat, solver=None, reference=None):
    path = os.path.join(HERE, f"{name}.su2")
    write_mesh(mesh, path)
    m = read_mesh(path)
    c = Case(name=name)
    c.mesh = mesh_ref_from(m, path)
    c.mesh.path = os.path.basename(path)       # relative to the case file
    c.physics.regime, c.physics.turbulence = regime, turb
    c.material = builtin_materials()[mat].to_dict()
    c.boundary_conditions = bcs
    c.solver = solver or {}
    for k, v in (reference or {}).items():
        setattr(c.reference, k, v)
    c.save(os.path.join(HERE, f"{name}.cfdcase.json"))
    print("wrote", name)


if __name__ == "__main__":
    # Lid-driven cavity, Re = rho U L / mu = 998.2 * 1.00382e-3 * 0.1 / 1.003e-3 = 100  (water, L = 0.1 m)
    make("cavity_re100", rect_hgrid(40, 40, 0.1, 0.1, name="cavity_re100", patch_names=("wall_bottom", "wall_right", "lid", "wall_left")),
         {"wall_bottom": NOSLIP, "wall_right": NOSLIP, "wall_left": NOSLIP,
          "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.00382e-3, "wall_velocity_y": 0.0}}},
         "incompressible", "laminar", "water", SOLVER)
    # Planar channel, Re = rho Ubar H / mu = 998.2 * 1e-3 * 0.01 / 1.003e-3 ~ 10  (H = 10 mm, L = 10 H)
    make("channel_re10", rect_hgrid(100, 20, 0.1, 0.01, name="channel_re10", patch_names=("wall_bottom", "outlet", "wall_top", "inlet")),
         {"wall_bottom": NOSLIP, "wall_top": NOSLIP,
          "inlet": {"type": "velocity_inlet", "params": {"velocity_magnitude": 1.0e-3}},
          "outlet": {"type": "pressure_outlet", "params": {"static_pressure_abs": 101325.0}}},
         "incompressible", "laminar", "water", SOLVER)
    # NACA 0012, Spalart-Allmaras, Re_c = rho U c / mu = 1.225 * 14.604 * 1 / 1.7894e-5 = 1.0e6, alpha = 4 deg (air, chord 1 m)
    U, a = 14.604, math.radians(4.0)
    ff = {"type": "farfield", "params": {"velocity_magnitude": U, "aoa": a, "static_pressure_abs": 101325.0, "nutilda_ratio": 3.0}}
    make("naca0012_sa_re1e6", naca4_cgrid("0012", 97, 32, 72, 1e-5, 50.0, 50.0, name="naca0012_sa_re1e6"),
         {"airfoil": NOSLIP, "farfield": ff, "outlet": ff}, "incompressible", "spalart_allmaras", "air",
         {"engine": "auto", "incompressible": {"coupling": "simple", "convection": "limited_linear_upwind", "alpha_u": 0.7, "alpha_p": 0.3,
                                               "max_iterations": 4000,
                                               "residual_targets": {"continuity": 1e-6, "x-velocity": 1e-7, "y-velocity": 1e-7, "nuTilde": 1e-7}},
          "initialization": {"velocity": [U * math.cos(a), U * math.sin(a)], "pressure": 0.0},
          "turbulence": {"alpha_nt": 0.8}, "force_every": 1, "reference_temperature": 288.15},
         {"length": 1.0, "area": 1.0, "velocity": U, "density": 1.225, "moment_point": (0.25, 0.0, 0.0), "flow_angle_deg": 4.0, "auto": True})
    # NACA 0012, SST k-omega, same flow (Re_c = 1e6, alpha = 4 deg); Fluent-style freestream turbulence: I = 0.1 %, mu_t/mu = 1
    tp = {"turb_method": "intensity_viscosity_ratio", "turb_intensity": 0.001, "turb_viscosity_ratio": 1.0}
    ff = {"type": "farfield", "params": {"velocity_magnitude": U, "aoa": a, "static_pressure_abs": 101325.0, **tp}}
    make("naca0012_sst_re1e6", naca4_cgrid("0012", 97, 32, 72, 1e-5, 50.0, 50.0, name="naca0012_sst_re1e6"),
         {"airfoil": NOSLIP, "farfield": ff, "outlet": ff}, "incompressible", "sst_k_omega", "air",
         {"engine": "auto", "incompressible": {"coupling": "simple", "convection": "limited_linear_upwind", "alpha_u": 0.7, "alpha_p": 0.3,
                                               "max_iterations": 4000,
                                               "residual_targets": {"continuity": 1e-6, "x-velocity": 1e-7, "y-velocity": 1e-7,
                                                                    "k": 1e-7, "omega": 1e-7}},
          "initialization": {"velocity": [U * math.cos(a), U * math.sin(a)], "pressure": 0.0, "compute_from": "farfield"},
          "turbulence": {"alpha_k": 0.8, "alpha_e": 0.8, "alpha_mut": 0.6, "scheme": "upwind"}, "force_every": 1,
          "reference_temperature": 288.15},
         {"length": 1.0, "area": 1.0, "velocity": U, "density": 1.225, "moment_point": (0.25, 0.0, 0.0), "flow_angle_deg": 4.0, "auto": True})
