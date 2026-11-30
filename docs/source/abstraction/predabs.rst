Predicate Abstraction
=====================

This page covers the EFMC-facing predicate-abstraction engine rather than the
lower-level standalone symbolic-abstraction helpers documented elsewhere.

The current engine performs strongest-consequence abstraction over a fixed
predicate set and has no counterexample-guided refinement loop: if the computed
invariant does not imply the safety property, ``solve()`` returns
``VerificationResult(..., is_unknown=True)``.

Current engine surface
----------------------

``aria.efmc.engines.predabs`` currently exposes ``PredicateAbstractionProver``.

At a high level, predicate abstraction restricts reasoning to Boolean
combinations of a chosen predicate set, producing a finite abstraction that can
be used in verification workflows.

Programmatic usage
------------------

.. code-block:: python

   import z3
   from aria.efmc.engines.predabs import PredicateAbstractionProver
   from aria.efmc.sts import TransitionSystem

   x, x_p = z3.Ints("x x_p")
   sts = TransitionSystem(
       variables=[x], prime_variables=[x_p],
       init=(x == 0), trans=(x_p == x + 1), post=(x >= 0),
   )
   prover = PredicateAbstractionProver(sts)
   prover.set_predicates([x >= 0])  # Z3 formulas over sts.variables
   result = prover.solve()

Relationship to other docs
--------------------------

* :doc:`predicate_abstraction` covers the lower-level package under
  ``aria.symabs.predicate_abstraction``
* this page is about the verification-engine view inside EFMC
