from __future__ import annotations

from contextlib import nullcontext
import inspect
from typing import Any

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

try:
    from jax.extend import core
except ImportError:  # pragma: no cover - older JAX releases.
    core = None

from jax._src import core as private_core

if core is None:
    core = private_core

for _name in (
    "Atom",
    "CallPrimitive",
    "ClosedJaxpr",
    "eval_jaxpr",
    "gensym",
    "Jaxpr",
    "JaxprEqn",
    "Literal",
    "Primitive",
    "ShapedArray",
    "Var",
    "get_aval",
):
    if not hasattr(core, _name) and hasattr(private_core, _name):
        setattr(core, _name, getattr(private_core, _name))

try:
    import jax.extend.linear_util as lu
except ImportError:  # pragma: no cover - older JAX releases.
    import jax._src.linear_util as lu

from jax._src import ad_util, api_util, effects, util
from jax._src.util import cache, safe_map, weakref_lru_cache

try:
    from jaxtyping import PRNGKeyArray
except ImportError:  # pragma: no cover - fallback for older jaxtyping installs.
    PRNGKeyArray = jax.Array


KeyArray = PRNGKeyArray

Atom = getattr(core, "Atom", Any)
CallPrimitive = core.CallPrimitive
ClosedJaxpr = core.ClosedJaxpr
eval_jaxpr = core.eval_jaxpr
gensym = core.gensym
Jaxpr = core.Jaxpr
JaxprEqn = core.JaxprEqn
Literal = core.Literal
Primitive = core.Primitive
ShapedArray = core.ShapedArray
Var = core.Var

try:
    new_sublevel = core.new_sublevel
except AttributeError:  # pragma: no cover - JAX 0.6 removed explicit sublevels.
    def new_sublevel():
        return nullcontext()


def debug_info(
    traced_for: str,
    fun,
    args,
    kwargs,
    *,
    static_argnums=(),
    static_argnames=(),
):
    """Translate the repo's older debug_info calling convention to newer JAX."""
    if not hasattr(api_util, "debug_info"):
        return None

    try:
        signature = inspect.signature(fun)
    except (TypeError, ValueError):
        signature = None

    try:
        src = inspect.getsourcefile(fun)
        if src is not None:
            _, lineno = inspect.getsourcelines(fun)
            src = f"{src}:{lineno}"
    except (OSError, TypeError, ValueError):
        src = getattr(fun, "__qualname__", getattr(fun, "__name__", None))

    return api_util.debug_info(
        traced_for,
        src,
        signature,
        args,
        kwargs,
        tuple(static_argnums),
        tuple(static_argnames),
    )


try:
    shaped_abstractify = api_util.shaped_abstractify
except AttributeError:  # pragma: no cover - newer JAX releases.
    def shaped_abstractify(value):
        return core.get_aval(value)


def _missing_api_util(name: str):
    def _missing(*args, **kwargs):
        raise NotImplementedError(f"JAX no longer exposes api_util.{name}")

    return _missing


flatten_fun_nokwargs = getattr(
    api_util,
    "flatten_fun_nokwargs",
    _missing_api_util("flatten_fun_nokwargs"),
)
argnums_partial = getattr(api_util, "argnums_partial", _missing_api_util("argnums_partial"))
argnums_partial_except = getattr(
    api_util,
    "argnums_partial_except",
    _missing_api_util("argnums_partial_except"),
)
flatten_fun = getattr(api_util, "flatten_fun", _missing_api_util("flatten_fun"))

try:
    from jax.extend.core import primitives as core_primitives
except ImportError:  # pragma: no cover - older JAX releases.
    core_primitives = None

jit_p = getattr(core_primitives, "jit_p", None)
pjit_p = getattr(core_primitives, "pjit_p", None)
if pjit_p is None:
    try:
        from jax.experimental.pjit import pjit_p
    except ImportError:  # pragma: no cover - fallback for internal layout changes.
        try:
            from jax._src.pjit import pjit_p
        except ImportError:  # pragma: no cover - newest JAX only exposes jit_p.
            pjit_p = jit_p
if jit_p is None:
    jit_p = pjit_p

try:
    from jax.custom_derivatives import custom_jvp_call_p
except ImportError:  # pragma: no cover - fallback for newer internal layout.
    from jax._src.custom_derivatives import custom_jvp_call_p

try:
    from jax.interpreters.batching import AxisData
except ImportError:  # pragma: no cover - newer batching no longer exposes AxisData.
    AxisData = None


def ensure_legacy_tree_api() -> None:
    if not hasattr(jax, "tree_map"):
        jax.tree_map = jax.tree_util.tree_map
    if not hasattr(jax, "tree_flatten"):
        jax.tree_flatten = jax.tree_util.tree_flatten
    if not hasattr(jax, "tree_unflatten"):
        jax.tree_unflatten = jax.tree_util.tree_unflatten
    if not hasattr(jax, "tree_leaves"):
        jax.tree_leaves = jax.tree_util.tree_leaves
    if not hasattr(jax, "tree_structure"):
        jax.tree_structure = jax.tree_util.tree_structure


def get_closed_jaxpr_consts(closed_jaxpr):
    return getattr(closed_jaxpr, "consts", getattr(closed_jaxpr, "literals"))


def get_call_jaxpr(params):
    if "jaxpr" in params:
        return params["jaxpr"]
    if "call_jaxpr" in params:
        return params["call_jaxpr"]
    raise KeyError(f"No nested jaxpr found in params: {tuple(params)}")


def is_jit_primitive(primitive) -> bool:
    if primitive is jit_p or primitive is pjit_p:
        return True
    return getattr(primitive, "name", None) in {"jit", "pjit"}


def get_bind_params(primitive, params):
    bind_info = primitive.get_bind_params(params)
    if isinstance(bind_info, tuple) and len(bind_info) == 2:
        return bind_info
    return (), bind_info


def bind_primitive(primitive, *args, params=None):
    subfuns, bind_params = get_bind_params(primitive, params or {})
    if "out_dtype" not in bind_params and getattr(primitive, "name", None) in {
        "add",
        "sub",
        "mul",
        "div",
    }:
        bind_params = dict(bind_params)
        bind_params["out_dtype"] = None
    try:
        return primitive.bind(*subfuns, *args, **bind_params)
    except TypeError as exc:
        message = str(exc)
        if (
            "required keyword-only argument: 'out_dtype'" in message
            and "out_dtype" not in bind_params
        ):
            return primitive.bind(*subfuns, *args, out_dtype=None, **bind_params)
        if (
            "unexpected keyword argument 'out_dtype'" in message
            and bind_params.get("out_dtype", None) is None
        ):
            bind_params = {k: v for k, v in bind_params.items() if k != "out_dtype"}
            return primitive.bind(*subfuns, *args, **bind_params)
        raise


def batch_jaxpr(closed_jaxpr, axis_size, in_batched, out_batched, axis_name, spmd_axis_name, main_type):
    from jax.interpreters import batching

    if AxisData is not None:
        axis_data = AxisData(axis_name, axis_size, spmd_axis_name, None)
        return batching.batch_jaxpr(
            closed_jaxpr,
            axis_data,
            in_batched,
            out_batched,
        )
    return batching.batch_jaxpr(
        closed_jaxpr,
        axis_size,
        in_batched,
        out_batched,
        axis_name,
        spmd_axis_name,
        main_type,
    )


_var_signature = inspect.signature(Var)
_var_params = tuple(_var_signature.parameters)


def make_var(name_suffix: str, aval):
    if _var_params[:2] == ("suffix", "aval"):
        return Var(name_suffix, aval)
    if _var_params[:1] == ("aval",):
        return Var(aval)
    try:
        return Var(name_suffix, aval)
    except TypeError:  # pragma: no cover - some older JAX releases carried a count arg.
        return Var(0, name_suffix, aval)


def register_spmd_batcher(primitive, batcher) -> None:
    from jax.interpreters import batching

    if hasattr(batching, "spmd_axis_primitive_batchers"):
        batching.spmd_axis_primitive_batchers[primitive] = batcher
    elif hasattr(batching, "spmd_primitive_batchers"):
        batching.spmd_primitive_batchers[primitive] = batcher


ensure_legacy_tree_api()
