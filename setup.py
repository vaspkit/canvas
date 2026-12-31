"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Editable build configuration and packaging distribution script.
"""

from __future__ import annotations

import runpy
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py

# Dynamically load metadata without triggering external scientific package imports
settings_dict = runpy.run_path("src/settings.py")
pkg_version = str(settings_dict["__version__"])
pkg_author = str(settings_dict["__author__"])
pkg_desc = str(settings_dict["__description__"])
pkg_url = str(settings_dict["__url__"])

# Map flat 'src/' directory structure into the 'canvas' namespace
sub_packages = find_packages(where="src")
all_packages = ["canvas"] + [f"canvas.{pkg}" for pkg in sub_packages]

package_dir = {"canvas": "src"}
for pkg in sub_packages:
    package_dir[f"canvas.{pkg}"] = "src/" + pkg.replace(".", "/")

CORE_REQUIREMENTS = [
    "numpy>=1.25,<2",
    "scipy>=1.13",
    "matplotlib>=3.8",
    "spglib>=2.0",
    "periodictable>=2.0",
    "threadpoolctl>=3.1",
    "requests>=2.31",
    "sympy>=1.12",
    "h5py>=3.10",
    "PyYAML>=6",
]

# All bundled ML backends share one Torch runtime. Allow HyFF 1.5 on
# Linux x86-64 with Python 3.11+ while preserving the other platform pins.
# Evaluate markers at install time so a wheel built on macOS works on Linux.
TORCH_REQUIREMENTS = [
    "torch>=2.2,<2.8; platform_system == 'Linux' and "
    "platform_machine == 'x86_64' and python_version >= '3.11'",
    "torch>=2.2,<2.6; platform_system != 'Linux' or "
    "platform_machine != 'x86_64' or python_version < '3.11'",
]

BACKEND_REQUIREMENTS = {
    "mace": [
        *TORCH_REQUIREMENTS,
        "e3nn>=0.5,<0.6",
        "opt_einsum_fx",
        "opt_einsum",
    ],
    "nep": [*TORCH_REQUIREMENTS],
    "chgnet": [*TORCH_REQUIREMENTS, "pymatgen>=2024.9,<2026", "tqdm"],
    "sevennet": [
        *TORCH_REQUIREMENTS, "e3nn>=0.5,<0.6", "torch-geometric",
        "pandas", "tqdm",
    ],
    "mattersim": [
        *TORCH_REQUIREMENTS, "e3nn>=0.5,<0.6", "pymatgen>=2024.9,<2026",
        "torch-runstats", "scikit-learn", "loguru", "opt_einsum_fx", "tqdm",
    ],
    "orb": [*TORCH_REQUIREMENTS, "dm-tree"],
}

ML_REQUIREMENTS = list(dict.fromkeys(
    requirement
    for requirements in BACKEND_REQUIREMENTS.values()
    for requirement in requirements
))
# PyPI wheels are built against different PyTorch ABIs by platform.
# DeePMD 3.0.2 uses torch 2.2.2 on Intel macOS and 2.6.0 elsewhere.
# The other supported wheels for 3.0.1 use torch 2.5.x, within our range.
DEEPMD_REQUIREMENTS = [
    "deepmd-kit[torch]==3.0.2; "
    "platform_system == 'Darwin' and platform_machine == 'x86_64'",
    "deepmd-kit[torch]==3.0.1; "
    "platform_system != 'Darwin' or platform_machine != 'x86_64'",
]
VALIDATION_REQUIREMENTS = ["psutil>=5.9"]


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [item for item in modules if item[1].isidentifier() and item[1] != "test"]


setup(
    cmdclass={"build_py": BuildPy},
    name="canvas",
    version=pkg_version,
    author=pkg_author,
    description=pkg_desc,
    url=pkg_url,
    license="GPL-3.0-only",
    license_files=["LICENSE"],
    packages=all_packages,
    package_dir=package_dir,
    package_data={
        "canvas.validation": ["materials.json"],
        "canvas.crystor": ["data/*.json"],
        "canvas.core": ["_omp.h"],
        "canvas.potentials.empirical": ["_lj_kernel.c", "_interactions.c"],
        "canvas.phonon": ["_lattice.c"],
        "canvas.md": ["_analysis.c"],
        "canvas.potentials.mlip": ["_mace.c"],
        "canvas.potentials.mlip.mace_core": ["LICENSE.md", "README.md"],
        "canvas.geometry": ["README.md"],
        **{
            f"canvas.potentials.mlip.networks.{provider}": ["LICENSE.txt"]
            for provider in ("chgnet", "sevenn", "mattersim", "orb_models")
        },
    },
    include_package_data=True,
    # --------------------------------------------------------------------------
    entry_points={
        "console_scripts": [
            "canvas = canvas.cli:main",
        ],
    },
    install_requires=CORE_REQUIREMENTS + ML_REQUIREMENTS,
    extras_require={
        **BACKEND_REQUIREMENTS,
        "mpi": ["mpi4py>=4.0"],
        "validation": VALIDATION_REQUIREMENTS,
        "deepmd": DEEPMD_REQUIREMENTS,
        "all": DEEPMD_REQUIREMENTS + VALIDATION_REQUIREMENTS,
    },
    python_requires=">=3.10,<3.13",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Operating System :: OS Independent",
    ],
)