import jax.numpy as jnp
from jax import random
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array

from .constraints import finit_set, real, simplex
from .distribution import Distribution

__all__ = ["Empirical"]


@register_pytree_node_class
class Empirical(Distribution):
    """Empirical distribution used as the Simformer diffusion base measure."""

    arg_constraints = {"values": real, "probs": simplex}

    def __init__(self, values: Array, probs: Array | None = None):
        self.values = jnp.atleast_1d(values)
        self.support = finit_set(self.values)
        self.num_values = self.values.shape[0]
        batch_shape = () if values.ndim == 1 else self.values.shape[1:]
        self.probs = None if probs is None else jnp.atleast_1d(probs)
        super().__init__(batch_shape=batch_shape, event_shape=())

    def sample(self, key, sample_shape=()):
        shape = sample_shape + self.batch_shape
        base_index = jnp.arange(self.num_values)
        if self.probs is not None:
            base_index = jnp.broadcast_to(base_index, self.probs.shape)
        index = random.choice(
            key,
            base_index,
            shape=shape + (1,) * len(self.event_shape),
            p=self.probs,
        )
        return jnp.take_along_axis(self.values, index, axis=0)

    def log_prob(self, value: Array) -> Array:
        value = jnp.asarray(value)
        mask = jnp.equal(value[..., None], self.values)
        indices = jnp.argmax(mask, axis=-self.values.ndim)
        valid = jnp.any(mask, axis=-self.values.ndim)
        if self.probs is None:
            return jnp.where(valid, -jnp.log(self.num_values), -jnp.inf)

        probs = self.probs
        while probs.ndim < indices.ndim:
            probs = probs[None, ...]
        while indices.ndim < probs.ndim:
            indices = indices[None, ...]
        log_probs = jnp.take_along_axis(jnp.log(probs), indices, axis=-1)
        return jnp.where(valid, log_probs, -jnp.inf)

    @property
    def mean(self) -> Array:
        if self.probs is None:
            return jnp.mean(self.values, axis=0)
        return jnp.sum(self.values * self.probs, axis=0)

    @property
    def mode(self) -> Array:
        if self.probs is None:
            return jnp.bincount(self.values).argmax(axis=0)
        return self.values[jnp.argmax(self.probs)]

    @property
    def variance(self) -> Array:
        if self.probs is None:
            return jnp.var(self.values, axis=0)
        return jnp.sum((self.values - self.mean) ** 2 * self.probs)

    @property
    def entropy(self) -> Array:
        if self.probs is None:
            return -jnp.log(self.num_values)
        return -jnp.sum(self.probs * jnp.log(self.probs), axis=0)

    def cdf(self, value: Array) -> Array:
        raise NotImplementedError

    def icdf(self, value: Array) -> Array:
        if self.probs is None:
            return jnp.take_along_axis(self.values, value[..., None], axis=0)
        raise NotImplementedError
