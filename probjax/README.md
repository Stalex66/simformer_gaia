
## Probjax

Simple and highly experimental backend for some probabilistic computations and neural networks in JAX.

This checkout currently keeps the subset used by the compact Simformer training workflow in `train_interface`.

### Installation

If you have cuda installed, use the following command to install the package:

```bash
pip install -e ./probjax[cuda]
```

For CPU-only installs, drop the `[cuda]` extra:

```bash
pip install -e ./probjax
```
