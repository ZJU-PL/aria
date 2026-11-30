"""Regression tests for documented bounded and inductive k-safety results."""

from unittest.mock import Mock, patch

import pytest
import z3

from aria.efmc.engines.ksafety import (
    BaseKSafetyProver,
    EquivalenceProver,
    RefinementProver,
)
from aria.efmc.sts import TransitionSystem


def counter_system(init, trans):
    x, xp = z3.Ints("x x_p")
    return TransitionSystem(
        variables=[x],
        prime_variables=[xp],
        init=init(x),
        trans=trans(x, xp),
        post=z3.BoolVal(True),
    )


@pytest.mark.parametrize("prover_type", [EquivalenceProver, RefinementProver])
def test_two_system_checks_reach_later_divergence(prover_type):
    first = counter_system(lambda x: x == 0, lambda x, xp: xp == x + 1)
    second = counter_system(
        lambda x: x == 0, lambda x, xp: xp == z3.If(x == 0, 1, x + 2)
    )
    prover = prover_type(first, second, max_bound=3)
    if prover_type is EquivalenceProver:
        result = prover.verify_functional_equivalence([], ["x"])
    else:
        result = prover.verify_refinement([], ["x"])
    assert result.is_unsafe
    assert not result.is_safe
    assert result.counterexample is not None


def test_matching_systems_have_only_a_bounded_result():
    system = counter_system(lambda x: x == 0, lambda x, xp: xp == x + 1)
    result = EquivalenceProver(
        system, system, max_bound=3
    ).verify_functional_equivalence([], ["x"])
    assert result.is_unknown
    assert not result.is_safe
    assert not result.is_unsafe


def test_equivalence_checks_initial_outputs():
    first = counter_system(lambda x: x == 0, lambda x, xp: xp == 1)
    second = counter_system(lambda x: x == 2, lambda x, xp: xp == 1)
    result = EquivalenceProver(
        first, second, max_bound=2
    ).verify_functional_equivalence([], ["x"])
    assert result.is_unsafe


@pytest.mark.parametrize("method", ["bounded_model_checking", "k_induction"])
def test_initial_property_violation_is_not_hidden_by_later_states(method):
    system = counter_system(lambda x: x == 0, lambda x, xp: xp == 1)
    prover = BaseKSafetyProver(system, k=1, method=method, max_bound=2)
    x = prover.create_trace_variables()[0][0]
    prover.set_relational_property(x != 0)
    result = prover.solve()
    assert result.is_unsafe
    assert not result.is_safe


def test_induction_failure_is_not_a_reachable_counterexample():
    # Only 0 is reachable, but the arbitrary state 1 can transition to 2.
    system = counter_system(
        lambda x: x == 0, lambda x, xp: xp == z3.If(x == 0, 0, x + 1)
    )
    prover = BaseKSafetyProver(system, k=1, method="k_induction", max_bound=1)
    x = prover.create_trace_variables()[0][0]
    prover.set_relational_property(x != 2)
    result = prover.solve()
    assert result.is_unknown
    assert not result.is_unsafe
    assert result.counterexample is None


def test_induction_base_checks_shorter_paths_that_dead_end():
    system = counter_system(lambda x: x == 0, lambda x, xp: z3.And(x < 1, xp == x + 1))
    prover = BaseKSafetyProver(system, k=1)
    x = prover.create_trace_variables()[0][0]
    prover.set_relational_property(x == 0)
    # The violating step-1 path cannot extend to step 2.
    result = prover.k_induction(2)
    assert result.is_unsafe
    assert not result.is_safe


def test_induction_depth_is_independent_of_trace_count():
    # This property is 2-inductive, but not 1-inductive (2 -> 3).
    system = counter_system(lambda x: x == 0, lambda x, xp: xp == z3.If(x == 2, 3, 1))
    prover = BaseKSafetyProver(system, k=1, method="k_induction", max_bound=2)
    x = prover.create_trace_variables()[0][0]
    prover.set_relational_property(x != 3)
    result = prover.solve()
    assert result.is_safe
    assert not result.is_unsafe


def test_unknown_base_case_cannot_establish_safety():
    system = counter_system(lambda x: x == 0, lambda x, xp: xp == x)
    prover = BaseKSafetyProver(system, k=1, method="k_induction", max_bound=1)
    x = prover.create_trace_variables()[0][0]
    prover.set_relational_property(x == 0)
    unknown_solver = Mock()
    unknown_solver.check.return_value = z3.unknown
    with patch(
        "aria.efmc.engines.ksafety.base_prover.z3.Solver", return_value=unknown_solver
    ):
        result = prover.solve()
    assert result.is_unknown
    assert not result.is_safe
    assert result.timed_out
