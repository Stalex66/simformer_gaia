from functools import partial
from typing import Callable, Union

import jax
import jax.numpy as jnp
from jaxtyping import Array

from probjax._compat import PRNGKeyArray
from probjax.utils.sdeint import sdeint

from .distribution import Distribution

__all__ = ["BaseSDE", "VESDE"]


def _broadcast_time_like(ts: Array, ref: Array) -> tuple[Array, Array]:
    ts = jnp.asarray(ts)
    ref = jnp.asarray(ref)
    while ts.ndim < ref.ndim:
        ts = jnp.expand_dims(ts, axis=-1)
    return jnp.broadcast_arrays(ts, ref)


class BaseSDE(Distribution):
    noise_type: str = "general"

    def __init__(self, drift: Callable, diffusion: Callable, p0: Distribution) -> None:
        self.drift = drift
        self.diffusion = diffusion
        self.p0 = p0
        super().__init__(batch_shape=p0.batch_shape, event_shape=p0.event_shape)

    def mean(self, t: Array, x0=None, **kwargs) -> Array:
        raise NotImplementedError

    def marginal_mean(self, t: Array, x0=None, **kwargs) -> Array:
        raise NotImplementedError

    def variance(self, t: Array, x0=None, **kwargs) -> Array:
        raise NotImplementedError

    def marginal_variance(self, t: Array, x0=None, **kwargs) -> Array:
        raise NotImplementedError

    def stddev(self, t: Array, x0=None, **kwargs) -> Array:
        return jnp.sqrt(self.variance(t, x0=x0, **kwargs))

    def marginal_stddev(self, t: Array, x0=None, **kwargs) -> Array:
        return jnp.sqrt(self.marginal_variance(t, x0=x0, **kwargs))

    def marginal_rsample(
        self, key: PRNGKeyArray, t: Array, sample_shape=(), x0=None, **kwargs
    ) -> Array:
        mean = self.marginal_mean(t, x0=x0, **kwargs)
        std = self.marginal_stddev(t, x0=x0, **kwargs)
        eps = jax.random.normal(key, sample_shape + mean.shape)
        return mean + std * eps

    def marginal_sample(
        self, key: PRNGKeyArray, t: Array, sample_shape=(), x0=None, **kwargs
    ) -> Array:
        return self.marginal_rsample(key, t, sample_shape=sample_shape, x0=x0, **kwargs)

    def rsample(self, key: PRNGKeyArray, ts: Array, sample_shape=(), **kwargs) -> Array:
        key_init, key_path = jax.random.split(key)
        x0 = self.p0.sample(key_init, sample_shape)

        x0_flat = x0.reshape(-1, *self.event_shape)
        keys_flat = jax.random.split(key_path, x0_flat.shape[0])

        if ts.ndim <= 1:
            ts_flat = ts
            vmap_dim = None
        else:
            ts_flat = ts.reshape(-1, ts.shape[-1])
            vmap_dim = 0

        solve = partial(sdeint, **kwargs)
        solve_many = jax.vmap(solve, in_axes=(0, None, None, 0, vmap_dim))
        ys = solve_many(keys_flat, self.drift, self.diffusion, x0_flat, ts_flat)
        return ys.reshape(sample_shape + self.batch_shape + ts.shape + self.event_shape)

    def sample(self, key: PRNGKeyArray, ts: Array, sample_shape=(), **kwargs) -> Array:
        return self.rsample(key, ts, sample_shape=sample_shape, **kwargs)


class VESDE(BaseSDE):
    noise_type: str = "diagonal"

    def __init__(
        self,
        p0: Distribution,
        sigma_max: Union[Array, float] = 10.0,
        sigma_min: Union[Array, float] = 0.01,
    ) -> None:
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self._sigma_ratio = sigma_max / sigma_min
        self._diffusion_scale = jnp.sqrt(2 * jnp.log(self._sigma_ratio))

        def drift_fn(t: Array, x: Array) -> Array:
            return jnp.zeros_like(x)

        def diffusion_fn(t: Array, x: Array) -> Array:
            sigma_t = sigma_min * self._sigma_ratio**t * self._diffusion_scale
            return jnp.ones_like(x) * sigma_t

        super().__init__(drift_fn, diffusion_fn, p0)

    def marginal_mean(self, ts: Array, x0=None, **kwargs) -> Array:
        mu0 = self.p0.mean if x0 is None else x0
        _, mu0 = _broadcast_time_like(ts, mu0)
        return mu0

    def mean(self, ts: Array, x0=None, **kwargs) -> Array:
        return self.marginal_mean(ts, x0=x0, **kwargs)

    def marginal_variance(self, ts: Array, x0=None, **kwargs) -> Array:
        var0 = self.p0.variance if x0 is None else jnp.zeros_like(x0)
        ts, var0 = _broadcast_time_like(ts, var0)
        var_t = self.sigma_min**2 * self._sigma_ratio ** (2 * ts)
        return var0 + var_t

    def variance(self, ts: Array, x0=None, **kwargs) -> Array:
        return self.marginal_variance(ts, x0=x0, **kwargs)
