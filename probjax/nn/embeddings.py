import haiku as hk
import jax
import jax.numpy as jnp


class SinusoidalEmbedding(hk.Module):
    def __init__(self, output_dim: int = 128, name: str = "sinusoidal_embedding"):
        super().__init__(name=name)
        self.output_dim = output_dim

    def __call__(self, inputs):
        half_dim = self.output_dim // 2 + 1
        emb = jnp.log(10000) / (half_dim - 1)
        emb = jnp.exp(jnp.arange(half_dim) * -emb)
        emb = inputs[..., None] * emb[None, ...]
        emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)
        out = jnp.squeeze(emb, axis=-2)
        return out[..., : self.output_dim]


class GaussianFourierEmbedding(hk.Module):
    def __init__(
        self,
        output_dim: int = 128,
        learnable: bool = False,
        name: str = "gaussian_fourier_embedding",
    ):
        super().__init__(name=name)
        self.output_dim = output_dim
        self.learnable = learnable

    def __call__(self, inputs):
        half_dim = self.output_dim // 2 + 1
        B = hk.get_parameter(
            "B", [half_dim, inputs.shape[-1]], init=hk.initializers.RandomNormal()
        )
        if not self.learnable:
            B = jax.lax.stop_gradient(B)
        term1 = jnp.cos(2 * jnp.pi * jnp.dot(inputs, B.T))
        term2 = jnp.sin(2 * jnp.pi * jnp.dot(inputs, B.T))
        out = jnp.concatenate([term1, term2], axis=-1)
        return out[..., : self.output_dim]
