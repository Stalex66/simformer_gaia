
# Focused ProbJAX runtime

This directory contains only the vendored ProbJAX components required by the astro Simformer:

- the empirical product base distribution and variance-exploding SDE;
- the SDE integrator and its Brownian/linalg helpers;
- Gaussian Fourier embeddings, attention, and the transformer stack;
- the JAX compatibility layer used by saved checkpoints.

It is not the original general-purpose ProbJAX package. Install dependencies through the
repository-level `requirements.txt` or `requirements_nocuda.txt` and run AstroSimformer from the
repository root.
