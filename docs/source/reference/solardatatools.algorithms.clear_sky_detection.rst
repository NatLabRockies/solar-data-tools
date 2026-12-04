Clear Sky Detection
===================

See :ref:`clear-sky-labeling` for the ``DataHandler.detect_clear_sky`` workflow.
``ClearSkyDetection`` takes a signal and a fitted quantile on the same sample
grid, so it can also be used with a supplied reference.

Graded costs
------------

For a finite power sample :math:`p_t` and a finite positive fitted reference
:math:`q_t`, let :math:`r_t = p_t/q_t`. Let :math:`a < 1 < b` be the lower and
upper crossover ratios. With :math:`(u)_+ = \max(u, 0)`, the clear and non-clear
sample costs are

.. math::

   \ell_t(1) = \frac{1}{2}\left(\frac{(1-r_t)_+}{1-a}
                   + \frac{(r_t-1)_+}{b-1}\right),
   \qquad \ell_t(0) = (1-\ell_t(1))_+.

Both costs equal 0.5 at the crossovers. At the fitted reference, the clear
cost is zero and the non-clear cost is one. A nonfinite observation or a
nonfinite or nonpositive reference uses the binary cost rules with the
configured thresholds.

For a daylight segment of length :math:`n`, the detector minimizes

.. math::

   \sum_{t=1}^{n} \ell_t(z_t) + \sum_{t=2}^{n} C_{z_{t-1},z_t},
   \qquad z \in \{0,1\}^n.

State 1 means clear. Staying in either state is free. The off-diagonal costs
are :math:`C_{01}` (``stickiness_low``) and :math:`C_{10}`
(``stickiness_high``). Traceback favors state 0 when predecessor or terminal
path costs tie. A sample-cost tie at a crossover can receive either label,
depending on the neighboring samples and transition costs.

API
---

.. automodule:: solardatatools.algorithms.clear_sky_detection
   :members:
   :undoc-members:
   :show-inheritance:
