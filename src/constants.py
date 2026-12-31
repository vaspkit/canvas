"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Universal Physical Constants, Unit Conversion Factors, and Periodic Table Registry.

Theoretical & Algorithmic Foundations:
    1. Single Source of Truth (SSOT):
       Consolidates all fundamental physical constants, unit conversion factors,
       and crystallographic elemental metadata into an immutable, zero-dependency
       leaf module. Prevents circular imports and ensures cross-module consistency
       across Molecular Dynamics, Lattice Dynamics, Elasticity, and MLIP interfaces.

    2. Fundamental Physical Constants:
       Aligned with the 2018 CODATA Recommended Values of the Fundamental Physical
       Constants (NIST SP 961) and IUPAC Commission on Isotopic Abundances and
       Atomic Weights (CIAAW).

    3. Standard Unit Conversion Relations:
       - Velocity-to-Energy Scaling:
             1 amu * (1 Å/fs)^2 = 103.64269197 eV
             1 amu = 103.64269197 eV * fs^2 / Å^2
       - Force-to-Acceleration Conversion:
             a = F / m = F / (m_amu * 103.64269197) in Å/fs^2
             ACCELERATION_FACTOR = 1.0 / 103.64269197 = 0.00964853096
       - Stress and Pressure Conversion:
             1 eV/Å^3 = 160.2176634 GPa in SI.
             The pressure API retains its historical factor 160.21766208.
       - Frequency and Dynamical Matrix Scale:
             1 eV / (amu * Å^2) => nu = sqrt(k) / (2 * pi) = 15.6333023 THz
             1 THz = 33.3564095 cm^-1
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Union


# =============================================================================
# 1. Fundamental Physical Constants (CODATA 2018 / SI Standard)
# =============================================================================

# Speed of light in vacuum (m / s)
SPEED_OF_LIGHT_SI: float = 299792458.0
SPEED_OF_LIGHT_CM_S: float = 2.99792458e10

# Elementary charge (C) and energy conversion factor (1 eV in Joules)
ELEMENTARY_CHARGE_SI: float = 1.602176634e-19
EV_TO_JOULE: float = ELEMENTARY_CHARGE_SI
JOULE_TO_EV: float = 1.0 / EV_TO_JOULE

# Planck constant in SI units (J * s)
PLANCK_CONSTANT_SI: float = 6.62607015e-34
PLANCK_CONSTANT_J_S: float = PLANCK_CONSTANT_SI

# Planck constant in electron-volt units (eV * s)
PLANCK_CONSTANT_EV_S: float = PLANCK_CONSTANT_SI / ELEMENTARY_CHARGE_SI

# Reduced Planck constant hbar = h / (2 * pi) (J * s)
HBAR_SI: float = 1.054571817e-34
HBAR_EV_S: float = HBAR_SI / ELEMENTARY_CHARGE_SI

# Boltzmann constant in SI (J / K)
KB_SI: float = 1.380649e-23
BOLTZMANN_CONSTANT_J_K: float = KB_SI

# Boltzmann constant in atomic/computational units (eV / K)
BOLTZMANN_CONSTANT_EV_K: float = 8.617333262e-5
KB_EV_PER_KELVIN: float = BOLTZMANN_CONSTANT_EV_K

# Avogadro constant (1 / mol)
AVOGADRO_CONSTANT: float = 6.02214076e23

# Unified atomic mass unit in kilograms (kg)
AMU_TO_KG: float = 1.66053906660e-27


# =============================================================================
# 2. Computational Materials Unit Conversion Factors
# =============================================================================

# Atomic mass unit to kinetic energy scaling factor in eV-Å-fs units:
# 1 amu = 1.66053906660e-27 kg / (1.602176634e-19 J/eV * 1e-10 m^2 / 1e-30 s^2)
# 1 amu = 103.64269197 eV * fs^2 / Å^2
AMU_TO_EV_FS2_PER_ANG2: float = 103.64269197
AMU_TO_EV_FS2_ANG2: float = AMU_TO_EV_FS2_PER_ANG2

# Inverse mass factor for computing acceleration a = F * ACCELERATION_FACTOR / mass_amu
# a (Å/fs^2) = F (eV/Å) / [m (amu) * 103.64269197 (eV*fs^2/Å^2)]
ACCELERATION_FACTOR: float = 1.0 / AMU_TO_EV_FS2_PER_ANG2

# Kinetic energy factor for velocities measured in Å/fs:
# E_kin (eV) = 0.5 * m (amu) * |v (Å/fs)|^2 * VELOCITY_SQUARED_TO_EV
VELOCITY_SQUARED_TO_EV: float = AMU_TO_EV_FS2_PER_ANG2

# Cauchy-Virial stress conversion factor: 1 eV / Å^3 in GPa
EV_PER_ANGSTROM_CUBED_TO_GPA: float = 160.21766208
GPA_TO_EV_PER_ANGSTROM_CUBED: float = 1.0 / EV_PER_ANGSTROM_CUBED_TO_GPA

# Interfacial planar stacking fault energy conversion: 1 eV / Å^2 in mJ / m^2
EV_PER_ANG2_TO_MJ_PER_M2: float = 16021.76634
EV_PER_ANG2_TO_MEV_PER_ANG2: float = 1000.0

# Angular frequency to linear vibrational frequency conversion:
# nu (THz) = sqrt(k_dyn) / (2 * pi) where k_dyn is in eV / (amu * Å^2)
EV_AMU_ANG2_TO_THZ: float = 15.6333023

# Linear vibrational frequency to spectroscopic wavenumber:
# 1 THz = 10^12 s^-1 / (2.99792458e10 cm/s) = 33.3564095 cm^-1
THZ_TO_CM_MINUS_ONE: float = 33.3564095198

# Planck constant in eV / THz (E = h * nu)
HBAR_PLANCK_EV_PER_THZ: float = 4.135667696e-3

# Universal gas constant (J / (mol * K))
GAS_CONSTANT_R: float = 8.31446261815324
	
# =============================================================================
# 3. Crystallographic Elemental Data Container
# =============================================================================

class ElementData(NamedTuple):
    """
    Standard data contract encapsulating fundamental elemental metadata.

    Attributes:
        symbol (str): Chemical symbol adhering to IUPAC standards.
        z (int): Atomic number (proton count).
        name (str): Full English element name.
        mass (float): Standard atomic weight in atomic mass units (amu).
        covalent_radius (float): Single-bond empirical covalent radius in Ångströms (Cordero et al., 2008).
    """

    symbol: str
    z: int
    name: str
    mass: float
    covalent_radius: float


# =============================================================================
# 4. Comprehensive Periodic Table Registry (Elements 1 to 118)
# =============================================================================

PERIODIC_TABLE: Dict[str, ElementData] = {
    # Period 1
    "H":  ElementData("H",  1,  "Hydrogen",      1.008,     0.31),
    "He": ElementData("He", 2,  "Helium",        4.002602,  0.28),

    # Period 2
    "Li": ElementData("Li", 3,  "Lithium",       6.94,      1.28),
    "Be": ElementData("Be", 4,  "Beryllium",     9.0121831, 0.96),
    "B":  ElementData("B",  5,  "Boron",         10.81,     0.84),
    "C":  ElementData("C",  6,  "Carbon",        12.011,    0.76),
    "N":  ElementData("N",  7,  "Nitrogen",      14.007,    0.71),
    "O":  ElementData("O",  8,  "Oxygen",        15.999,    0.66),
    "F":  ElementData("F",  9,  "Fluorine",      18.998403, 0.57),
    "Ne": ElementData("Ne", 10, "Neon",          20.1797,   0.58),

    # Period 3
    "Na": ElementData("Na", 11, "Sodium",        22.989769, 1.66),
    "Mg": ElementData("Mg", 12, "Magnesium",     24.305,    1.41),
    "Al": ElementData("Al", 13, "Aluminium",     26.981538, 1.21),
    "Si": ElementData("Si", 14, "Silicon",       28.085,    1.11),
    "P":  ElementData("P",  15, "Phosphorus",    30.973762, 1.07),
    "S":  ElementData("S",  16, "Sulfur",        32.06,     1.05),
    "Cl": ElementData("Cl", 17, "Chlorine",      35.45,     1.02),
    "Ar": ElementData("Ar", 18, "Argon",         39.95,     1.06),

    # Period 4
    "K":  ElementData("K",  19, "Potassium",     39.0983,   2.03),
    "Ca": ElementData("Ca", 20, "Calcium",       40.078,    1.76),
    "Sc": ElementData("Sc", 21, "Scandium",      44.955908, 1.70),
    "Ti": ElementData("Ti", 22, "Titanium",      47.867,    1.60),
    "V":  ElementData("V",  23, "Vanadium",      50.9415,   1.53),
    "Cr": ElementData("Cr", 24, "Chromium",      51.9961,   1.39),
    "Mn": ElementData("Mn", 25, "Manganese",     54.938044, 1.39),
    "Fe": ElementData("Fe", 26, "Iron",          55.845,    1.32),
    "Co": ElementData("Co", 27, "Cobalt",        58.933194, 1.26),
    "Ni": ElementData("Ni", 28, "Nickel",        58.6934,   1.24),
    "Cu": ElementData("Cu", 29, "Copper",        63.546,    1.32),
    "Zn": ElementData("Zn", 30, "Zinc",          65.38,     1.22),
    "Ga": ElementData("Ga", 31, "Gallium",       69.723,    1.22),
    "Ge": ElementData("Ge", 32, "Germanium",     72.630,    1.20),
    "As": ElementData("As", 33, "Arsenic",       74.921595, 1.19),
    "Se": ElementData("Se", 34, "Selenium",      78.971,    1.20),
    "Br": ElementData("Br", 35, "Bromine",       79.904,    1.20),
    "Kr": ElementData("Kr", 36, "Krypton",       83.798,    1.16),

    # Period 5
    "Rb": ElementData("Rb", 37, "Rubidium",      85.4678,   2.20),
    "Sr": ElementData("Sr", 38, "Strontium",     87.62,     1.95),
    "Y":  ElementData("Y",  39, "Yttrium",       88.90584,  1.90),
    "Zr": ElementData("Zr", 40, "Zirconium",     91.224,    1.75),
    "Nb": ElementData("Nb", 41, "Niobium",       92.90637,  1.64),
    "Mo": ElementData("Mo", 42, "Molybdenum",    95.95,     1.54),
    "Tc": ElementData("Tc", 43, "Technetium",    98.0,      1.47),
    "Ru": ElementData("Ru", 44, "Ruthenium",     101.07,    1.46),
    "Rh": ElementData("Rh", 45, "Rhodium",       102.90550, 1.42),
    "Pd": ElementData("Pd", 46, "Palladium",     106.42,    1.39),
    "Ag": ElementData("Ag", 47, "Silver",        107.8682,  1.45),
    "Cd": ElementData("Cd", 48, "Cadmium",       112.414,   1.44),
    "In": ElementData("In", 49, "Indium",        114.818,   1.42),
    "Sn": ElementData("Sn", 50, "Tin",           118.710,   1.39),
    "Sb": ElementData("Sb", 51, "Antimony",      121.760,   1.39),
    "Te": ElementData("Te", 52, "Tellurium",     127.60,    1.38),
    "I":  ElementData("I",  53, "Iodine",        126.90447, 1.39),
    "Xe": ElementData("Xe", 54, "Xenon",         131.293,   1.40),

    # Period 6
    "Cs": ElementData("Cs", 55, "Caesium",       132.90545, 2.44),
    "Ba": ElementData("Ba", 56, "Barium",        137.327,   2.15),
    "La": ElementData("La", 57, "Lanthanum",     138.90547, 2.07),
    "Ce": ElementData("Ce", 58, "Cerium",        140.116,   2.04),
    "Pr": ElementData("Pr", 59, "Praseodymium",  140.90766, 2.03),
    "Nd": ElementData("Nd", 60, "Neodymium",     144.242,   2.01),
    "Pm": ElementData("Pm", 61, "Promethium",    145.0,     1.99),
    "Sm": ElementData("Sm", 62, "Samarium",      150.36,    1.98),
    "Eu": ElementData("Eu", 63, "Europium",      151.964,   1.98),
    "Gd": ElementData("Gd", 64, "Gadolinium",    157.25,    1.96),
    "Tb": ElementData("Tb", 65, "Terbium",       158.92535, 1.94),
    "Dy": ElementData("Dy", 66, "Dysprosium",    162.500,   1.92),
    "Ho": ElementData("Ho", 67, "Holmium",       164.93033, 1.92),
    "Er": ElementData("Er", 68, "Erbium",        167.259,   1.89),
    "Tm": ElementData("Tm", 69, "Thulium",       168.93422, 1.90),
    "Yb": ElementData("Yb", 70, "Ytterbium",     173.045,   1.87),
    "Lu": ElementData("Lu", 71, "Lutetium",      174.9668,  1.87),
    "Hf": ElementData("Hf", 72, "Hafnium",       178.49,    1.75),
    "Ta": ElementData("Ta", 73, "Tantalum",      180.94788, 1.70),
    "W":  ElementData("W",  74, "Tungsten",      183.84,    1.62),
    "Re": ElementData("Re", 75, "Rhenium",       186.207,   1.51),
    "Os": ElementData("Os", 76, "Osmium",        190.23,    1.44),
    "Ir": ElementData("Ir", 77, "Iridium",       192.217,   1.41),
    "Pt": ElementData("Pt", 78, "Platinum",      195.084,   1.36),
    "Au": ElementData("Au", 79, "Gold",          196.96657, 1.36),
    "Hg": ElementData("Hg", 80, "Mercury",       200.592,   1.32),
    "Tl": ElementData("Tl", 81, "Thallium",      204.38,    1.45),
    "Pb": ElementData("Pb", 82, "Lead",          207.2,     1.46),
    "Bi": ElementData("Bi", 83, "Bismuth",       208.98040, 1.48),
    "Po": ElementData("Po", 84, "Polonium",      209.0,     1.40),
    "At": ElementData("At", 85, "Astatine",      210.0,     1.50),
    "Rn": ElementData("Rn", 86, "Radon",         222.0,     1.50),

    # Period 7
    "Fr": ElementData("Fr", 87, "Francium",      223.0,     2.60),
    "Ra": ElementData("Ra", 88, "Radium",        226.0,     2.21),
    "Ac": ElementData("Ac", 89, "Actinium",      227.0,     2.15),
    "Th": ElementData("Th", 90, "Thorium",       232.0377,  2.06),
    "Pa": ElementData("Pa", 91, "Protactinium",  231.03588, 2.00),
    "U":  ElementData("U",  92, "Uranium",       238.02891, 1.96),
    "Np": ElementData("Np", 93, "Neptunium",     237.0,     1.90),
    "Pu": ElementData("Pu", 94, "Plutonium",     244.0,     1.87),
    "Am": ElementData("Am", 95, "Americium",     243.0,     1.80),
    "Cm": ElementData("Cm", 96, "Curium",        247.0,     1.69),
    "Bk": ElementData("Bk", 97, "Berkelium",     247.0,     1.66),
    "Cf": ElementData("Cf", 98, "Californium",   251.0,     1.68),
    "Es": ElementData("Es", 99, "Einsteinium",   252.0,     1.65),
    "Fm": ElementData("Fm", 100, "Fermium",      257.0,     1.67),
    "Md": ElementData("Md", 101, "Mendelevium",  258.0,     1.73),
    "No": ElementData("No", 102, "Nobelium",     259.0,     1.76),
    "Lr": ElementData("Lr", 103, "Lawrencium",   266.0,     1.61),
    "Rf": ElementData("Rf", 104, "Rutherfordium",267.0,     1.57),
    "Db": ElementData("Db", 105, "Dubnium",      268.0,     1.49),
    "Sg": ElementData("Sg", 106, "Seaborgium",   269.0,     1.43),
    "Bh": ElementData("Bh", 107, "Bohrium",      270.0,     1.41),
    "Hs": ElementData("Hs", 108, "Hassium",      277.0,     1.34),
    "Mt": ElementData("Mt", 109, "Meitnerium",   278.0,     1.29),
    "Ds": ElementData("Ds", 110, "Darmstadtium", 281.0,     1.28),
    "Rg": ElementData("Rg", 111, "Roentgenium",  282.0,     1.21),
    "Cn": ElementData("Cn", 112, "Copernicium",  285.0,     1.22),
    "Nh": ElementData("Nh", 113, "Nihonium",     286.0,     1.36),
    "Fl": ElementData("Fl", 114, "Flerovium",    289.0,     1.43),
    "Mc": ElementData("Mc", 115, "Moscovium",    290.0,     1.62),
    "Lv": ElementData("Lv", 116, "Livermorium",  293.0,     1.75),
    "Ts": ElementData("Ts", 117, "Tennessine",   294.0,     1.65),
    "Og": ElementData("Og", 118, "Oganesson",    294.0,     1.57),
}


# =============================================================================
# 5. O(1) Lookup Dictionaries and Public Mappings
# =============================================================================

# Standard atomic weights lookup table: {Symbol: Mass (amu)}
ATOMIC_MASS_MAP: Dict[str, float] = {
    sym: data.mass for sym, data in PERIODIC_TABLE.items()
}

# Chemical symbol to atomic number mapping: {Symbol: Z}
ATOMIC_NUMBER_MAP: Dict[str, int] = {
    sym: data.z for sym, data in PERIODIC_TABLE.items()
}

# Backward-compatibility alias for machine learning potential adapters (e.g., MACE)
PERIODIC_TABLE_MAP: Dict[str, int] = ATOMIC_NUMBER_MAP

# Atomic number to chemical symbol reverse mapping: {Z: Symbol}
Z_TO_SYMBOL_MAP: Dict[int, str] = {
    data.z: sym for sym, data in PERIODIC_TABLE.items()
}

# Covalent radii lookup table: {Symbol: Radius (Å)}
COVALENT_RADII_MAP: Dict[str, float] = {
    sym: data.covalent_radius for sym, data in PERIODIC_TABLE.items()
}

# English element name lookup table: {Symbol: Name}
ELEMENT_NAME_MAP: Dict[str, str] = {
    sym: data.name for sym, data in PERIODIC_TABLE.items()
}


# =============================================================================
# 6. Public Helper Functions
# =============================================================================

def get_atomic_mass(symbol: str) -> float:
    """
    Retrieves the standard atomic mass in amu for a given chemical element.

    Args:
        symbol (str): Chemical element symbol (case-insensitive).

    Returns:
        float: Standard atomic weight in amu.

    Raises:
        KeyError: If the chemical element is not found in the registry.
    """
    clean_sym = symbol.strip().capitalize()
    if clean_sym not in ATOMIC_MASS_MAP:
        raise KeyError(
            f"Unknown chemical element '{symbol}'. Available elements: Z = 1 to 118."
        )
    return ATOMIC_MASS_MAP[clean_sym]


def get_atomic_number(symbol: str) -> int:
    """
    Retrieves the integer atomic number Z for a given chemical element.

    Args:
        symbol (str): Chemical element symbol (case-insensitive).

    Returns:
        int: Atomic number Z.

    Raises:
        KeyError: If the chemical element is not found in the registry.
    """
    clean_sym = symbol.strip().capitalize()
    if clean_sym not in ATOMIC_NUMBER_MAP:
        raise KeyError(
            f"Unknown chemical element '{symbol}'. Available elements: Z = 1 to 118."
        )
    return ATOMIC_NUMBER_MAP[clean_sym]


def get_element_symbol(z: int) -> str:
    """
    Retrieves the standard chemical symbol corresponding to atomic number Z.

    Args:
        z (int): Atomic number (1 <= Z <= 118).

    Returns:
        str: IUPAC chemical symbol.

    Raises:
        ValueError: If atomic number Z is outside the registered domain [1, 118].
    """
    if z not in Z_TO_SYMBOL_MAP:
        raise ValueError(
            f"Atomic number Z = {z} out of bounds. Registered range is [1, 118]."
        )
    return Z_TO_SYMBOL_MAP[z]


def get_covalent_radius(symbol: str) -> float:
    """
    Retrieves the empirical covalent radius in Ångströms for a given element.

    Args:
        symbol (str): Chemical element symbol (case-insensitive).

    Returns:
        float: Covalent radius in Å.

    Raises:
        KeyError: If the chemical element is not found in the registry.
    """
    clean_sym = symbol.strip().capitalize()
    if clean_sym not in COVALENT_RADII_MAP:
        raise KeyError(
            f"Unknown chemical element '{symbol}'. Available elements: Z = 1 to 118."
        )
    return COVALENT_RADII_MAP[clean_sym]


__all__ = [
    "SPEED_OF_LIGHT_SI",
    "SPEED_OF_LIGHT_CM_S",
    "ELEMENTARY_CHARGE_SI",
    "EV_TO_JOULE",
    "JOULE_TO_EV",
    "PLANCK_CONSTANT_SI",
    "PLANCK_CONSTANT_J_S",
    "PLANCK_CONSTANT_EV_S",
    "HBAR_SI",
    "HBAR_EV_S",
    "KB_SI",
    "BOLTZMANN_CONSTANT_J_K",
    "BOLTZMANN_CONSTANT_EV_K",
    "KB_EV_PER_KELVIN",
    "AVOGADRO_CONSTANT",
    "AMU_TO_KG",
    "AMU_TO_EV_FS2_PER_ANG2",
    "AMU_TO_EV_FS2_ANG2",
    "ACCELERATION_FACTOR",
    "VELOCITY_SQUARED_TO_EV",
    "EV_PER_ANGSTROM_CUBED_TO_GPA",
    "GPA_TO_EV_PER_ANGSTROM_CUBED",
    "EV_PER_ANG2_TO_MJ_PER_M2",
    "EV_PER_ANG2_TO_MEV_PER_ANG2",
    "EV_AMU_ANG2_TO_THZ",
    "THZ_TO_CM_MINUS_ONE",
    "HBAR_PLANCK_EV_PER_THZ",
    "ElementData",
    "PERIODIC_TABLE",
    "ATOMIC_MASS_MAP",
    "ATOMIC_NUMBER_MAP",
    "PERIODIC_TABLE_MAP",
    "Z_TO_SYMBOL_MAP",
    "COVALENT_RADII_MAP",
    "ELEMENT_NAME_MAP",
    "get_atomic_mass",
    "get_atomic_number",
    "get_element_symbol",
    "get_covalent_radius",
]