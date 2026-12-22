"""Neural partial-linear single-index models, with a C++ engine.

NeuralPLSI fits g(X @ beta) + Z @ gamma with a neural-network link g; SplinePLSI
is the B-spline comparator. Both fit, predict and bootstrap in C++. The
scale-adjusted sandwich, whose intervals account for the estimation of the link
(NeuralPLSI.inference_sandwich, or scale_adjusted_sandwich for any fitted link),
is in neuralplsi.scale_adjusted.
"""
from ._version import __version__
from .neural import NeuralPLSI
from .scale_adjusted import scale_adjusted_sandwich
from .spline import SplinePLSI
from .simulation import simulate_data

__all__ = ['NeuralPLSI', 'SplinePLSI', 'scale_adjusted_sandwich', 'simulate_data', '__version__']
