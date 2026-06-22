from probjax.distributions.divergences.kl import kl_divergence

try:
    from probjax.distributions.divergences.wasserstein import wasserstein_distance
except ImportError:  # pragma: no cover - ott is an optional dependency.
    wasserstein_distance = None
