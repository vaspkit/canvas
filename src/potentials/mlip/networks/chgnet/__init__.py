# Adapted for CANVAS without external calculators. See package LICENSE.txt.
"""The pytorch implementation for CHGNet neural network potential."""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

__version__="0.4.2"
TrainTask = Literal["ef", "efs", "efsm"]
PredTask = Literal["e", "ef", "em", "efs", "efsm"]

ROOT = os.path.dirname(os.path.dirname(__file__))
