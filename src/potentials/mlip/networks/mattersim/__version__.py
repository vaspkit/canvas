# Adapted for CANVAS without external calculators. See package LICENSE.txt.
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = '1.2.5'
except PackageNotFoundError:
    __version__ = "unknown"
