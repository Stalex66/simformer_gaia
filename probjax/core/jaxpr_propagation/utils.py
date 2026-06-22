from abc import ABC, abstractmethod

import jax
from jax.tree_util import tree_flatten

from typing import Callable, Sequence, Tuple, Union, Optional, Any
from jaxtyping import Array

from probjax._compat import (
    Atom,
    ClosedJaxpr,
    Jaxpr,
    JaxprEqn,
    Literal,
    Var,
    bind_primitive,
    get_bind_params,
    get_closed_jaxpr_consts,
    make_var,
    safe_map,
    shaped_abstractify,
)

import math

# High level API
map = safe_map


class Environment(dict):
    """A compute environment that stores intermediate computations."""

    def __getitem__(self, var: Atom | None) -> Optional[Array]:
        if isinstance(var, Literal):
            return var.val
        elif var in self:
            return super().__getitem__(var)
        else:
            return None

    def __setitem__(self, var: Atom | None, val: Array | None) -> None:
        if not isinstance(var, Literal):
            super().__setitem__(var, val)

    def read(self, var: Atom | None) -> Array | None:
        return self[var]

    def write(self, var: Atom | None, val: Array | None) -> None:
        self[var] = val

    def known(self, var: Atom | None) -> bool:
        return isinstance(var, Literal) or var in self


class ProcessingRule(ABC):
    """A processing rule for equations."""

    @abstractmethod
    def __call__(
        self,
        eqn: JaxprEqn,
        known_inputs: Sequence[Any | None] | None,
        known_outputs: Sequence[Any | None] | None,
    ) -> Tuple[Sequence[Any | None], Sequence[Any | None]]:
        pass


class ForwardProcessingRule(ProcessingRule):
    def __call__(
        self,
        eqn: JaxprEqn,
        known_inputs: Sequence[Array | None],
        _: Sequence[Array | None],
    ) -> Tuple[Sequence[Atom | None], Sequence[Array | None]]:
        # assert (
        #     (known_inputs != None) and (None not in known_inputs)
        # ), "All inputs must be known for the forward pass."
        primitive = eqn.primitive
        # `bind` is how a primitive is called
        outvals = bind_primitive(primitive, *known_inputs, params=eqn.params)
        # Primitives may return multiple outputs or not
        if not eqn.primitive.multiple_results:
            outvals = [outvals]

        return eqn.outvars, outvals  # type: ignore


# Some helper functions


def construct_jaxpr_graph(jaxpr: Jaxpr):
    neighbors = {}

    for i, eqn in enumerate(jaxpr.eqns):
        vars = eqn.invars + eqn.outvars
        for var in vars:
            if not isinstance(var, Literal):
                if var not in neighbors:
                    neighbors[var] = [i]
                else:
                    neighbors[var].append(i)

    return neighbors


def remove_closed_jaxpr_vars_with_suffix(closed_jaxpr, suffix="_"):
    jaxpr = closed_jaxpr.jaxpr
    new_jaxpr = remove_jaxpr_vars_with_suffix(jaxpr, suffix=suffix)
    return ClosedJaxpr(new_jaxpr, get_closed_jaxpr_consts(closed_jaxpr))


def remove_jaxpr_vars_with_suffix(jaxpr, suffix="_"):
    if not jaxpr.invars:
        return jaxpr

    sample_var = jaxpr.invars[0]
    if hasattr(sample_var, "suffix"):
        invars = [v for v in jaxpr.invars if v.suffix != suffix]
    else:
        invars = list(jaxpr.invars)
    return jaxpr.replace(invars=invars)


def jaxpr_returning_const(*consts, invars=[]):
    consts, const_tree = tree_flatten(consts)
    const_avals = tuple(map(shaped_abstractify, consts))
    const_vars = [make_var("_obs", c_aval) for c_aval in const_avals]
    new_jaxpr = Jaxpr(const_vars, invars, const_vars, [])
    new_closed_jaxpr = ClosedJaxpr(new_jaxpr, consts)
    return new_closed_jaxpr, const_tree
