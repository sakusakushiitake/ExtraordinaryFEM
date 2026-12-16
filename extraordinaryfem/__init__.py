"""Axisymmetric plasma equipment modelling on a local computer."""
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
from .project import Project, VERSION as __version__, capabilities
from .result import Result
from .config import Model

from .edge import EdgeResult, EdgeStudy
from .swarm import SwarmStudy
__all__=["SwarmStudy","EdgeResult","EdgeStudy","Model","Project","Result","capabilities","__version__"]
