"""Fluid materials and thermodynamic property models (SI units).

Sutherland constants: White, *Viscous Fluid Flow*, 3rd ed., Table 1-2 style values
(air: mu0=1.716e-5 Pa.s, T0=273.15 K, S=110.4 K; N2: 1.663e-5/273.15/106.7(~107);
O2: 1.919e-5/273.15/139). Water: constant properties at ~20 C.
Validity: Sutherland law is accurate for roughly 100-1900 K (air); ideal gas
assumes moderate pressure / no real-gas effects.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

R_UNIVERSAL = 8.314462618


@dataclass
class Material:
    name: str
    kind: str                       # "gas" | "liquid" | "solid"
    eos: str = "ideal_gas"          # "ideal_gas" | "constant_density" | "user"
    gas_constant: float = 287.058   # J/(kg K)
    density: float = 1.225          # kg/m3 (constant_density)
    cp: float = 1004.68             # J/(kg K)
    viscosity_model: str = "sutherland"   # "sutherland" | "constant"
    mu_const: float = 1.789e-5
    mu_ref: float = 1.716e-5
    T_ref: float = 273.15
    S: float = 110.4
    conductivity: float = 0.0257    # W/(m K)

    @property
    def gamma(self) -> float:
        cv = self.cp - self.gas_constant
        return self.cp / cv

    def rho(self, p, T):
        if self.eos == "ideal_gas":
            return np.asarray(p) / (self.gas_constant * np.asarray(T))
        if self.eos == "constant_density":
            return np.full_like(np.asarray(T, dtype=float), self.density)
        raise NotImplementedError(f"EOS '{self.eos}' has no built-in evaluator")

    def mu(self, T):
        T = np.asarray(T, dtype=float)
        if self.viscosity_model == "constant":
            return np.full_like(T, self.mu_const)
        if self.viscosity_model == "sutherland":
            return self.mu_ref * (T / self.T_ref) ** 1.5 * (self.T_ref + self.S) / (T + self.S)
        raise NotImplementedError(self.viscosity_model)

    def speed_of_sound(self, T):
        if self.kind != "gas":
            raise ValueError("speed_of_sound here is defined for ideal gases only")
        return np.sqrt(self.gamma * self.gas_constant * np.asarray(T))

    def validity_notes(self) -> list[str]:
        notes = []
        if self.eos == "ideal_gas":
            notes.append("Ideal gas: valid at moderate pressure, away from condensation/critical point.")
        if self.viscosity_model == "sutherland":
            notes.append("Sutherland viscosity: valid roughly 100-1900 K for the built-in gases.")
        if self.eos == "constant_density":
            notes.append("Constant density: incompressible assumption only (Mach < ~0.3 equivalent).")
        return notes

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Material":
        return Material(**d)


def builtin_materials() -> dict[str, Material]:
    return {
        "air": Material("air", "gas", gas_constant=287.058, cp=1004.68, mu_ref=1.716e-5, T_ref=273.15, S=110.4, conductivity=0.0257),
        "nitrogen": Material("nitrogen", "gas", gas_constant=296.80, cp=1039.0, mu_ref=1.663e-5, T_ref=273.15, S=106.7, conductivity=0.0258),
        "oxygen": Material("oxygen", "gas", gas_constant=259.84, cp=918.0, mu_ref=1.919e-5, T_ref=273.15, S=139.0, conductivity=0.0263),
        "water": Material("water", "liquid", eos="constant_density", density=998.2, cp=4182.0, viscosity_model="constant",
                          mu_const=1.003e-3, conductivity=0.6),
    }
