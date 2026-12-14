"""Versioned case model (JSON). All physical values are stored in SI.

A case file stores everything needed to reproduce a run: mesh reference (path +
SHA-256 + counts), physics, material, boundary conditions, solver settings,
resources and result metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

from .errors import CaseError

CASE_FORMAT_VERSION = 1


@dataclass
class Issue:
    level: str      # error | warning | info
    message: str


# bc_type -> {param: (quantity, description)}  (required parameters, SI)
BC_REGISTRY: dict[str, dict[str, tuple[str, str]]] = {
    "velocity_inlet": {"velocity_magnitude": ("velocity", "Inlet speed"), "static_temperature": ("temperature", "Static temperature (compressible)")},
    "mass_flow_inlet": {"mass_flow": ("mass_flow", "Mass flow rate"), "total_temperature": ("temperature", "Total temperature")},
    "pressure_inlet": {"total_pressure_abs": ("pressure", "Total pressure (absolute)"), "total_temperature": ("temperature", "Total temperature")},
    "pressure_outlet": {"static_pressure_abs": ("pressure", "Static pressure (absolute)")},
    "outflow": {},
    "wall_noslip": {},
    "wall_slip": {},
    "wall_moving": {"wall_velocity_x": ("velocity", "Wall velocity, x component"), "wall_velocity_y": ("velocity", "Wall velocity, y component")},
    "wall_isothermal": {"wall_temperature": ("temperature", "Wall temperature")},
    "wall_heat_flux": {"heat_flux": ("heat_flux", "Wall heat flux")},
    "wall_adiabatic": {},
    "symmetry": {},
    # incompressible farfield: faces where u_inf . n < 0 act as a velocity inlet (u = u_inf), the others as a pressure outlet (p = p_inf)
    "farfield": {"velocity_magnitude": ("velocity", "Freestream speed"), "aoa": ("angle", "Angle of attack (x-y plane)")},
    "periodic": {},
    "interface": {},
}
# parameters that may be omitted (never reported as missing)
OPTIONAL_BC_PARAMS: dict[str, dict[str, tuple[str, str]]] = {
    "velocity_inlet": {"direction_x": ("dimensionless", "Akış yönü, x bileşeni"), "direction_y": ("dimensionless", "Akış yönü, y bileşeni"),
                       "direction_z": ("dimensionless", "Akış yönü, z bileşeni (3B)")},
}
# optional parameters shown in their own group (default used when absent)
FARFIELD_OPTIONAL = {"static_pressure_abs": ("pressure", "Freestream static pressure (absolute); default = operating pressure")}
# turbulence inflow value of the Spalart-Allmaras variable, nuTilde/nu (NASA TMR recommends 3; 3..5 is the usual range)
TURB_INFLOW_PARAMS = {"nutilda_ratio": ("dimensionless", "SA giriş değeri ν̃/ν (NASA TMR: 3)")}
TURB_INFLOW_BCS = ("velocity_inlet", "farfield", "pressure_outlet")
DEFAULT_NUTILDA_RATIO = 3.0
# parameters that are *conditionally* optional: only checked when listed bc requires them
_COMPRESSIBLE_ONLY = {"static_temperature", "total_temperature"}


@dataclass
class MeshRef:
    path: str = ""
    format: str = ""
    sha256: str = ""
    n_points: int = 0
    n_cells: int = 0
    dim: int = 0
    patches: list[str] = field(default_factory=list)
    scale: float = 1.0        # coordinates are multiplied by this factor after reading (file unchanged); 1 = file is in metres


@dataclass
class Physics:
    time: str = "steady"                 # steady | transient
    regime: str = "incompressible"       # incompressible | compressible
    turbulence: str = "laminar"
    energy: bool = False


@dataclass
class Reference:
    """Reference values for coefficients (SI)."""
    area: float = 1.0
    length: float = 1.0
    velocity: float = 1.0
    density: float = 1.225
    moment_point: tuple = (0.0, 0.0, 0.0)
    operating_pressure: float = 101325.0   # Pa, reference for gauge<->absolute
    flow_angle_deg: float | None = None    # freestream angle in the x-y plane; None = taken from the inlet/farfield BC
    force_patches: list = field(default_factory=list)   # wall patches integrated for CL/CD/CM; empty = all no-slip walls
    auto: bool = True                       # length/area/velocity/density/moment point are filled in from mesh + BCs


@dataclass
class Case:
    name: str = "untitled"
    format_version: int = CASE_FORMAT_VERSION
    mesh: MeshRef = field(default_factory=MeshRef)
    physics: Physics = field(default_factory=Physics)
    material: dict = field(default_factory=dict)
    boundary_conditions: dict = field(default_factory=dict)   # patch -> {"type": str, "params": {name: SI value}}
    reference: Reference = field(default_factory=Reference)
    solver: dict = field(default_factory=dict)                # stored for later stages (no solver yet)
    resources: dict = field(default_factory=lambda: {"cores": 1})
    results_meta: dict = field(default_factory=dict)
    notes: str = ""

    # -- persistence ---------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["reference"]["moment_point"] = list(self.reference.moment_point)
        return d

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)      # atomic: never leaves a half-written case

    @staticmethod
    def load(path: str) -> "Case":
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise CaseError(f"Cannot read case '{path}': {exc}") from exc
        ver = d.get("format_version")
        if ver != CASE_FORMAT_VERSION:
            raise CaseError(f"Case format version {ver} is not supported (this build reads {CASE_FORMAT_VERSION}).")
        try:
            ref = d.get("reference", {})
            ref["moment_point"] = tuple(ref.get("moment_point", (0, 0, 0)))
            return Case(name=d["name"], format_version=ver, mesh=MeshRef(**d.get("mesh", {})),
                        physics=Physics(**d.get("physics", {})), material=d.get("material", {}),
                        boundary_conditions=d.get("boundary_conditions", {}), reference=Reference(**ref),
                        solver=d.get("solver", {}), resources=d.get("resources", {"cores": 1}),
                        results_meta=d.get("results_meta", {}), notes=d.get("notes", ""))
        except (KeyError, TypeError) as exc:
            raise CaseError(f"Case file '{path}' is malformed: {exc}") from exc

    # -- validation ----------------------------------------------------------------
    def validate(self, available_patches: list[str] | None = None) -> list[Issue]:
        out: list[Issue] = []
        if self.physics.time not in ("steady", "transient"):
            out.append(Issue("error", f"Invalid time treatment '{self.physics.time}'."))
        if self.physics.regime not in ("incompressible", "compressible"):
            out.append(Issue("error", f"Invalid regime '{self.physics.regime}'."))
        if self.resources.get("cores", 1) < 1:
            out.append(Issue("error", "Core count must be >= 1."))
        patches = available_patches if available_patches is not None else self.mesh.patches
        for p in patches:
            if p not in self.boundary_conditions:
                out.append(Issue("error", f"Patch '{p}' has no boundary condition."))
        for p, bc in self.boundary_conditions.items():
            if patches and p not in patches:
                out.append(Issue("warning", f"Boundary condition for unknown patch '{p}'."))
            t = bc.get("type")
            if t not in BC_REGISTRY:
                out.append(Issue("error", f"Patch '{p}': unknown BC type '{t}'."))
                continue
            for name in BC_REGISTRY[t]:
                if name in _COMPRESSIBLE_ONLY and self.physics.regime == "incompressible" and not self.physics.energy:
                    continue
                if name not in bc.get("params", {}):
                    out.append(Issue("error", f"Patch '{p}' ({t}): missing parameter '{name}'."))
        if self.physics.regime == "compressible" and self.material.get("eos") == "constant_density":
            out.append(Issue("error", "Compressible flow with a constant-density material is inconsistent."))
        return out


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mesh_ref_from(mesh, path: str) -> MeshRef:
    return MeshRef(path=os.path.abspath(path), format=mesh.source_format, sha256=file_sha256(path),
                   n_points=mesh.n_points, n_cells=mesh.n_cells, dim=mesh.dim, patches=[p.name for p in mesh.patches])
