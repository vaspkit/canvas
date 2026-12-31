# Adapted for CANVAS without external calculators. See package LICENSE.txt.
from dataclasses import dataclass
@dataclass
class SystemConfig:
    """Config controlling how to featurize a system of atoms.

    Args:
        radius: radius for edge construction
        max_num_neighbors: maximum number of neighbours each node can send messages to.
    """

    radius: float
    max_num_neighbors: int


