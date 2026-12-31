"""QbD-VLA: task-guided mixed-precision quantization of vision-language-action models.

The bit allocation (``search/``), the quantizers it allocates over (``quant/``), the component decomposition of a
policy (``components.py``), policy adapters (``models/``), the LIBERO runner (``benchmarks/``) and the record format of
an evaluation (``results.py``)."""

from .components import COMPONENTS, ComponentMap, quantize_scope, resolve_scope
from .quant import BASELINE, PRESETS, QuantSpec, parse_spec, quantize_modules

__version__ = "2.0.0"
__all__ = [
    "COMPONENTS",
    "ComponentMap",
    "QuantSpec",
    "BASELINE",
    "PRESETS",
    "parse_spec",
    "quantize_modules",
    "quantize_scope",
    "resolve_scope",
    "__version__",
]
