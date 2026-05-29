"""SilverTorch — a local, CPU/MPS reproduction of the SilverTorch paper.

Faithful (laptop-scale) reimplementations of the paper's components:
two-tower retrieval, Int8 IVF ANN, Bloom-index feature filtering,
Probe-then-Filter co-design, an OverArch re-ranker, a multi-task Value Model,
and a streaming fresh index — split into a scheduled indexer process and a
model-serving API that hot-reloads snapshots in place.
"""

from .config import Config, load_config

__all__ = ["Config", "load_config"]
__version__ = "0.1.0"
