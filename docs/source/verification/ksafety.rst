K-Safety Verification
=====================

Overview
--------

K-safety verification is a technique for verifying relational properties that relate multiple execution traces. Unlike traditional safety properties that hold for a single execution, k-safety properties express relationships between k different executions of a program.

The k-safety engine in EFMC supports verification of various hyperproperties including:

- **NonInterferenceProver**: Checks an equality implication between designated
  high and low variables (see the limitation below)
- **Determinism**: Ensures that identical inputs always produce identical outputs
- **Symmetry**: Verifies that outputs are permuted according to input permutations
- **Epsilon Sensitivity**: Checks bounded changes in numeric outputs under
  bounded changes in inputs; this is a deterministic analogue, not a
  probabilistic differential-privacy proof
- **Program Equivalence**: Verifies that two program versions are functionally equivalent
- **Refinement**: Uses the functional-equivalence encoding for two systems
- **HyperLTL Properties**: Supports temporal hyperproperties using a bounded HyperLTL logic

Architecture
------------

The k-safety engine is built on a base prover that:

1. Creates k copies of the transition system (one for each trace)
2. Encodes the relational property as a hyperproperty
3. Uses bounded model checking or k-induction to verify the property

Available Provers
-----------------

- **BaseKSafetyProver**: Base class for k-safety verification
- **NonInterferenceProver**: Verifies non-interference properties
- **DeterminismProver**: Verifies determinism properties
- **SymmetryProver**: Verifies symmetry properties
- **DifferentialPrivacyProver**: Verifies differential privacy properties
- **EquivalenceProver**: Verifies program equivalence
- **RefinementProver**: Verifies program refinement
- **HyperLTLProver**: Verifies HyperLTL temporal properties

Usage
-----

The k-safety engine is primarily used programmatically through the Python API:

.. code-block:: python

   from aria.efmc.engines.ksafety import NonInterferenceProver
   from aria.efmc.sts import TransitionSystem
   
   # Create transition system
   sts = TransitionSystem()
   # ... initialize sts ...
   
   # Create prover (non-interference always uses k=2 traces)
   prover = NonInterferenceProver(sts, method='bounded_model_checking', max_bound=10)
   
   # Verify, passing high/low security variable *names* (strings)
   result = prover.verify_non_interference(
       high_vars=['high'],
       low_vars=['low'],
   )

HyperLTL Example
----------------

.. code-block:: python

   from aria.efmc.engines.ksafety import HyperLTLProver
   from aria.efmc.engines.ksafety.hyperltl import Var, Atom, G, Implies
   from aria.efmc.sts import TransitionSystem

   sts = TransitionSystem()
   # ... initialize sts ...
   
   # Define HyperLTL formula: G(high0 == high1) -> G(low0 == low1)
   phi = Implies(
       G(Atom('==', Var('high', 0), Var('high', 1))),
       G(Atom('==', Var('low', 0), Var('low', 1)))
   )
   
   prover = HyperLTLProver(sts, k=2, method='bounded_model_checking', max_bound=10)
   prover.set_formula(phi)
   result = prover.solve()

Verification Methods
--------------------

**Bounded Model Checking (BMC)**

- Unrolls transitions up to a bound B
- Checks each bound from 0 through ``max_bound``, including the initial states
- Returns ``is_unsafe`` for a violation and ``is_unknown`` when no violation
  is found; a bounded search does not establish unbounded safety. This also
  applies to the two-system equivalence and refinement checkers.

**K-Induction**

- Base case: Check all reachable prefixes from step 0 through the induction
  depth, including paths that terminate before that depth
- Inductive step: If the property holds for the preceding states in an
  arbitrary path, it holds in the next state
- Returns ``is_safe`` only when both checks succeed. Failure of the inductive
  step alone returns ``is_unknown`` because its model may be unreachable.
- ``k`` is the number of traces. ``max_bound`` also controls the maximum
  induction depth; the two values are independent.

The two-system ``EquivalenceProver`` and ``RefinementProver`` currently support
only BMC. ``HyperLTLProver`` also supports only BMC.

Properties
----------

Non-Interference
~~~~~~~~~~~~~~~~

The current ``verify_non_interference`` implementation checks the following
implication at each explored state:

∀t₁, t₂. (high₁ = high₂) → (low₁ = low₂)

This is the implemented relation, not the standard security guarantee that
equal public inputs yield equal public observations despite differing secret
inputs. In particular, a program that copies ``high`` to ``low`` can satisfy
this implication. Do not interpret a successful check as a proof of standard
non-interference.

Determinism
~~~~~~~~~~~

Ensures that identical inputs always produce identical outputs:

∀t₁, t₂. (inputs₁ = inputs₂) → (outputs₁ = outputs₂)

Symmetry
~~~~~~~~

Verifies that outputs are permuted according to input permutations:

∀t₁, t₂. perm_in(inputs₁) = inputs₂ → perm_out(outputs₁) = outputs₂

Epsilon Sensitivity
~~~~~~~~~~~~~~~~~~~

Ensures bounded change in outputs under bounded change in inputs:

``∀t₁, t₂. |inputs₁ - inputs₂| ≤ δ → |outputs₁ - outputs₂| ≤ ε``

``DifferentialPrivacyProver.verify_epsilon_sensitivity`` supports integer and
real variables. It encodes a deterministic distance bound and does not model
output distributions or prove probabilistic differential privacy.

Program Equivalence
~~~~~~~~~~~~~~~~~~~

Checks output equality under matched inputs between two systems, up to the
configured bound:

∀t₁, t₂. (inputs₁ = inputs₂) → (outputs₁ = outputs₂)

``inputs_equal_all_steps=True`` requires input equality at every step;
``False`` requires it only initially. Outputs are compared at each explored
bound. ``RefinementProver`` uses the same equality relation with inputs matched
at every step; it does not encode general trace inclusion for nondeterministic
specifications.

Related Work
------------

- Clarkson, M.R. and Schneider, F.B. "Hyperproperties." Journal of Computer Security, 2010.
- Clarkson, M.R., Finkbeiner, B., Koleini, M., et al. "Temporal logics for hyperproperties." POST 2014.
- Terauchi, T. and Aiken, A. "Secure information flow as a safety problem." SAS 2005.
- Hsu, T.-C., Sánchez, C., and Bonakdarpour, B. "Bounded model checking for hyperproperties." TACAS 2021.

