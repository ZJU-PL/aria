BDD-Based Verification
======================

``aria.efmc.engines.bdd`` currently exposes ``BDDProver`` for symbolic
reachability-style verification over Boolean-flavored transition systems.

Current API
-----------

.. code-block:: python

   import z3
   from aria.efmc.engines.bdd import BDDProver
   from aria.efmc.sts import TransitionSystem

   x, x_p = z3.Bools("x x_p")
   sts = TransitionSystem(
       variables=[x], prime_variables=[x_p],
       init=z3.Not(x), trans=(x_p == x), post=z3.Not(x),
   )
   prover = BDDProver(sts, use_forward=True, max_iterations=1000)
   result = prover.solve()

High-level behavior
-------------------

The prover supports forward and backward reachability computations using Z3
formulas. It enumerates models to compute successor and predecessor states;
it does not currently construct or manipulate BDD data structures. Boolean and
bit-vector state spaces are finite, but this enumeration can still be costly.

Notes
-----

This page is intentionally package-focused rather than a full BDD tutorial.
For current behavior and tunable parameters, check
``aria/efmc/engines/bdd/bdd_prover.py`` and the EFMC CLI help.
