import haiku as hk
import jax
import jax.numpy as jnp

from probjax.distributions.empirical import Empirical
from probjax.distributions.independent import Independent
from probjax.distributions.sde import VESDE
from probjax.nn.transformers import Transformer
from probjax.utils.sdeint import sdeint


def test_empirical_vesde_shapes():
    values = jnp.arange(24, dtype=jnp.float32).reshape(8, 3)
    base = Independent(Empirical(values), 1)
    samples = base.sample(jax.random.PRNGKey(0), (5,))
    assert samples.shape == (5, 3)

    sde = VESDE(base, sigma_min=0.01, sigma_max=10.0)
    times = jnp.full((5, 1), 0.5)
    marginal_samples = sde.marginal_sample(
        jax.random.PRNGKey(1), times, x0=samples
    )
    assert marginal_samples.shape == samples.shape
    assert jnp.isfinite(marginal_samples).all()


def test_transformer_forward_shape():
    def forward(inputs, mask):
        return Transformer(
            num_heads=2,
            num_layers=1,
            attn_size=4,
            widening_factor=2,
        )(inputs, mask=mask)

    model = hk.without_apply_rng(hk.transform(forward))
    inputs = jnp.ones((2, 4, 8), dtype=jnp.float32)
    mask = jnp.ones((2, 4, 4), dtype=jnp.bool_)
    params = model.init(jax.random.PRNGKey(2), inputs, mask)
    output = model.apply(params, inputs, mask)
    assert output.shape == inputs.shape
    assert jnp.isfinite(output).all()


def test_sdeint_scalar_shape():
    def drift(t, x):
        return -0.1 * x

    def diffusion(t, x):
        return jnp.full_like(x, 0.05)

    times = jnp.linspace(0.0, 1.0, 8)
    result = sdeint(
        jax.random.PRNGKey(3),
        drift,
        diffusion,
        jnp.array([0.5]),
        times,
        method="euler_maruyama",
    )
    assert result.shape == (8, 1)
    assert jnp.isfinite(result).all()
