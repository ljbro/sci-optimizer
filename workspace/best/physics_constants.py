"""Small curated constants and unit conversions for numeric calculations."""

from __future__ import annotations

import math


CONSTANTS = {
    "pi": (math.pi, "dimensionless", "Pi."),
    "e_math": (math.e, "dimensionless", "Base of the natural logarithm."),
    "q_e_C": (1.602176634e-19, "C", "Elementary charge magnitude."),
    "electron_charge_C": (1.602176634e-19, "C", "Elementary charge magnitude."),
    "k_B_J_per_K": (1.380649e-23, "J/K", "Boltzmann constant."),
    "k_B_eV_per_K": (8.617333262145e-5, "eV/K", "Boltzmann constant."),
    "h_J_s": (6.62607015e-34, "J s", "Planck constant."),
    "hbar_J_s": (1.054571817e-34, "J s", "Reduced Planck constant."),
    "hbar_eV_s": (6.582119569e-16, "eV s", "Reduced Planck constant."),
    "m0_kg": (9.1093837015e-31, "kg", "Free electron mass."),
    "c_m_per_s": (2.99792458e8, "m/s", "Speed of light."),
    "c_cm_per_s": (2.99792458e10, "cm/s", "Speed of light."),
    "eps0_F_per_m": (8.8541878128e-12, "F/m", "Vacuum permittivity."),
    "eps0_F_per_cm": (8.8541878128e-14, "F/cm", "Vacuum permittivity."),
    "mu0_H_per_m": (1.25663706212e-6, "H/m", "Vacuum permeability."),
    "J_per_eV": (1.602176634e-19, "J/eV", "Energy conversion."),
    "eV_per_J": (6.241509074460763e18, "eV/J", "Energy conversion."),
    "cm_per_m": (100.0, "cm/m", "Length conversion."),
    "m_per_cm": (0.01, "m/cm", "Length conversion."),
    "um_per_cm": (1.0e4, "um/cm", "Length conversion."),
    "cm_per_um": (1.0e-4, "cm/um", "Length conversion."),
    "nm_per_m": (1.0e9, "nm/m", "Length conversion."),
    "m_per_nm": (1.0e-9, "m/nm", "Length conversion."),
    "angstrom_per_m": (1.0e10, "angstrom/m", "Length conversion."),
    "m_per_angstrom": (1.0e-10, "m/angstrom", "Length conversion."),
    "eps_r_Si": (11.9, "dimensionless", "Relative permittivity of silicon near room temperature."),
    "eps_r_Ge": (16.0, "dimensionless", "Relative permittivity of germanium near room temperature."),
    "eps_r_GaAs": (13.1, "dimensionless", "Relative permittivity of GaAs near room temperature."),
    "eps_r_GaP": (11.1, "dimensionless", "Relative permittivity of GaP near room temperature."),
    "ni_Si_300K_cm3": (1.5e10, "cm^-3", "Intrinsic carrier concentration of silicon near 300 K."),
    "ni_Ge_300K_cm3": (2.5e13, "cm^-3", "Intrinsic carrier concentration of germanium near 300 K."),
    "Nc_Si_300K_cm3": (2.8e19, "cm^-3", "Effective density of states in the silicon conduction band near 300 K."),
    "Nv_Si_300K_cm3": (1.04e19, "cm^-3", "Effective density of states in the silicon valence band near 300 K."),
    "Eg_Si_300K_eV": (1.12, "eV", "Band gap of silicon near 300 K."),
    "Eg_Ge_300K_eV": (0.66, "eV", "Band gap of germanium near 300 K."),
    "Eg_GaAs_300K_eV": (1.42, "eV", "Band gap of GaAs near 300 K."),
}


def numeric_namespace() -> dict[str, float]:
    return {name: float(value) for name, (value, _unit, _description) in CONSTANTS.items()}


def constant_descriptions() -> str:
    lines = []
    for name, (value, unit, description) in sorted(CONSTANTS.items()):
        lines.append(f"- {name} = {value:g} [{unit}]: {description}")
    return "\n".join(lines)


def known_constant_names() -> set[str]:
    return set(CONSTANTS)
