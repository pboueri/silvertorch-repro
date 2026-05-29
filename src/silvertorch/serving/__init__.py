"""Serving = a forward pass over the published ``SilverTorchModel``.

There is no separate predictor class anymore: ``SilverTorchModel.recommend`` is
the request facade and ``SilverTorchModel.core`` is the scriptable retrieval
graph. We re-export ``Recommendation`` for convenience.
"""

from ..model import Recommendation, SilverTorchModel

__all__ = ["Recommendation", "SilverTorchModel"]
