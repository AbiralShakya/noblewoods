"""VLSR (Very-Large-Scale Roofline) — top-level alias for the noblewoods package."""
import noblewoods as _nw
from noblewoods import *
__version__ = getattr(_nw, "__version__", "0.3.0")
