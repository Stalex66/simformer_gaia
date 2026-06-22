from probjax.core.transformation import (
    joint_sample,
    log_potential_fn,
    intervene,
    inverse,
    inverse_and_logabsdet,
    trace,
)
from probjax.core.custom_primitives.random_variable import rv
from probjax.core.custom_primitives.custom_inverse import custom_inverse

try:
    from probjax.core.jaxpr_propagation.graph import JaxprGraph
except ImportError:  # pragma: no cover - graph visualization deps are optional.
    JaxprGraph = None
