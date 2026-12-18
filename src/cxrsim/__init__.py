"""Physics-based chest radiograph simulation.

This package implements a polychromatic Beer–Lambert cone-beam forward model.
The bundled anatomical phantom is a simplified analytical thorax. It is not a
clinical digital twin and its radiographs are not claimed to be diagnostically
equivalent to patient images.
"""

from cxrsim.pipeline import run_simulation

__all__ = ["run_simulation"]
__version__ = "0.1.0"
