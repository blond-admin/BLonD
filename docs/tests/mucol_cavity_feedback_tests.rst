.. _mucol_cavity_feedback_tests:

Muon Collider Cavity-Feedback Test Suite
========================================

This page documents the test suite for the muon-collider RF cavity feedbacks.
Most of the files live in the source tree under::

    tests/unittests/physics/feedbacks/accelerators/mucol/

and exercise the longitudinal-beam-loading models used for the muon-collider
Rapid-Cycling Synchrotrons (RCS):

* the I/Q cavity-feedback timing model
  (``blond.physics.feedbacks.cavity_feedback.IQCavityFeedbackCoarseGrid``),
* the standalone PI generator-current controller
  (``blond.physics.feedbacks.generator_current_controller.GeneratorCurrentPIController``)
  and the feedback's controller-driven mode
  (``IQCavityFeedbackCoarseGrid(controller=...)``),
* the cavity-response solvers (``blond.physics.feedbacks.cavity_solvers``)
  and the beam-current demodulation
  (``blond.physics.feedbacks.beam_current``), and
* cross-checks of the feedback against the multi-turn resonator wake
  (``blond.physics.impedances.solvers.MultiPassResonatorSolver``).

The tests are written for the ``unittest`` framework but are collected and
run with ``pytest``. They share a small set of mock objects and numeric helpers
(see `Support modules`_), so the ``mucol`` directory is a package (it and every
directory above it carry an ``__init__.py``) and the test modules use
**package-relative imports** (``from .stubs import StubBeam``) for those shared
helpers.

The same production code is also unit-tested one directory higher, in
``tests/unittests/physics/feedbacks/`` itself. Those modules are documented
here too, under `Shared feedback-machinery tests`_, because they pin
invariants the mucol suites rely on and nothing else does. A few further
classes that the feedback depends on live with the subsystems they belong to
(profiles, resonator solvers, RF stations); they are documented under
`Guards tested outside the feedbacks tree`_ with their home paths.

The concepts these tests exercise -- the coarse and fine grids, the
demodulation frame, backfill versus reverse traversal, the kick frame and
the one resonance the beam- and generator-driven voltage share -- are
defined in
:ref:`mucol_cavity_feedback_overview`; this page assumes them, and adds only
the recurring test-side conventions of `Common physics context`_ below.

This inventory describes coverage, not general certification. Consult the
test's actual parameter choices and error threshold before applying its
result to a different machine. Backend parity and stored trajectories
complement, but do not replace, independent physical references.

The retuning tests in ``physics/impedances/test_solvers.py`` also check the
multiple-frequency advisory: retuning warns for two frequencies inside one
source or spread across two sources. A single retuned frequency and
multiple fixed frequencies do not emit that warning. This checks the
diagnostic only; it does not certify retuned multi-mode wake accuracy.

.. contents:: Contents
   :local:
   :depth: 3


Common physics context
-----------------------

Most tests are parametrised with RCS1-like single-cavity numbers: a shunt
impedance ratio ``R_over_Q = 518``, a loaded quality factor ``Q_L`` of order
``1e4`` (single-pass tests) or ``1.29e6`` (multi-turn tests), harmonic number
``25900``, ring circumference ``5990`` m, a ``mu_plus`` beam of intensity
``2.7e12`` and a design voltage ``V_design = 30`` MV near the ``63`` GeV
operating point.

Several recurring techniques are worth knowing when reading the tests:

Non-driven / operating-point cavity
    With the generator current set to zero (and ``initial_voltage = 0``) the
    feedback's antenna voltage is *only* the beam-induced voltage, so it can be
    compared directly with a resonator wake. When a full ``Simulation`` is
    tracked, the cavity is instead held at its operating point
    (``initial_voltage = V_design`` with the matched generator current
    ``I_g = V / (2 (R/Q) Q_L)``) and the beam-induced part is isolated by
    subtracting a **zero-intensity reference run** (exact, by linearity of the
    cavity equation).

Lab-frame projection
    The feedback works with the complex I/Q envelope of the antenna voltage,
    whereas the resonator solvers return a real, lab-frame induced voltage.
    The envelope is projected back with
    ``-Im[V_ant * exp(i omega_rf t)]`` -- the ``+pi/2`` demodulation
    convention of ``rf_beam_current``, and the only convention
    ``support.lab_frame_voltage`` implements.

Gap voltage
    The fine-grid (per-profile) accelerating voltage the bunch actually sees
    at the cavity gap: the feedback's fine-grid antenna voltage scaled by
    ``n_cavities``. Distinct from the coarse ``antenna_voltage_coarse_grid``,
    which is the envelope the loop regulates and which never kicks the beam.

Retuning reference
    ``MultiPassResonatorSolver`` can either hold its resonance fixed or
    follow the RF as the ring accelerates. The comparisons on this page use
    the *retuning* form, ``retune_to_rf=True``, with no ``delta_f``: the
    resonance is the design RF of every ring section, also between two
    passages, which is the resonance history of the feedback. (``delta_f`` is
    a pure frequency offset in Hz on top of the design frequency.) The two
    arguments are orthogonal: ``retune_to_rf`` alone decides whether the
    resonator follows the RF. The fixed-frequency form,
    ``retune_to_rf=False``, is the higher-order-mode wake of
    ``TestFixedFrequencyWakeWithSubsteppedFrame``; it also accepts a
    ``delta_f``, which offsets the constructed centre frequency once.

One resonance under acceleration
    The beam- and the generator-driven voltage of a cavity ring at the same
    frequency: the design RF ``omega_k`` of the ring segment ``k`` the beam
    is in, plus the constant ``delta_omega_cavity_resonance``. Between two
    passages of a station the carried voltage therefore advances by
    ``sum_k (omega_k + delta_omega_cavity_resonance) T_k`` over the segments
    in between, and not by one frequency times the elapsed time. The tests on
    a ramp compare the feedback with references that build this phase on their
    own: the lab-frame sum of all deposits, the generator energy balance, the
    analytic multi-pass wake and the retuning solver.


Test modules
------------

``test_mucol_cav_fdbk.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for the I/Q cavity-feedback timing class
(``IQCavityFeedbackCoarseGrid``): the coarse step on RCS1 parameters, a
single-turn benchmark of the beam-loading response, the cavity pre-fill /
injection matching, the exact exponential coarse propagator, the shared
coarse-step arithmetic behind both propagator paths, the constructor
validation of an explicit ``voltage_setpoint`` and the fine-grid seed.

``TestCavityFeedback``
~~~~~~~~~~~~~~~~~~~~~~

The coarse step on RCS1 parameters. ``setUp`` builds a feedback instance with
RCS1 four-station parameters on a mocked ``StaticProfile``.

``test_circuit_track_applies_delta_omega_phase_shift``
    Drives ``circuit_track`` with zero generator/beam current and a constant
    step grid, and checks the antenna voltage evolves purely by the per-step
    exact multiplier ``exp(-0.5 omega dt / Q_L + 1j delta_omega_cavity_resonance dt)``.

``TestFineGridResonatorBenchmark``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarks the single-turn (fine-grid) beam-loading response, with the
generator current zeroed, against an independent ``Resonators`` induced-voltage
model (``SingleTurnResonatorConvolutionSolver``) on a real Gaussian-plus-noise
``mu_plus`` beam. Agreement is checked on shape (correlation > 0.999),
amplitude scale (~1) and waveform (NRMSE < 1 %).

``test_fine_grid_matches_resonator_on_resonance``
    On resonance (``delta_omega_cavity_resonance = 0``).
``test_fine_grid_matches_resonator_positive_detuning``
    Positive detuning (``delta_omega_cavity_resonance = 5e6``); the phase shift matches a
    detuned resonator.
``test_fine_grid_matches_resonator_negative_detuning``
    Negative detuning (``delta_omega_cavity_resonance = -2e7``).

``TestCavityPrefill``
~~~~~~~~~~~~~~~~~~~~~

The feedforward cavity pre-fill / injection matching. The no-beam,
constant-current cavity fills from cold as ``V(t) = V_ss (1 - exp(lambda t))``;
the helper ``blond.physics.feedbacks.cavity_solvers.pretrack_fill_voltage``
returns the complex seed antenna voltage, and ``n_pretrack`` /
``injection_voltage`` on ``IQCavityFeedbackCoarseGrid`` route it through
``on_run_simulation``. The PI controller (if any) does not act during the fill.

``test_steady_state_fill_on_resonance_matches_two_r_q_ql_ig``
    Without ``injection_voltage`` the fill converges to
    ``V_ss = 2 (R/Q) Q_L I_g`` on resonance.
``test_injection_voltage_seeds_at_the_requested_magnitude``
    With ``injection_voltage`` the seed magnitude equals that target.
``test_unreachable_injection_voltage_raises``
    A target above the steady-state fill cannot be reached, so it raises.
``test_fill_seed_is_an_equilibrium_of_the_coarse_step``
    A no-beam cavity started at the fill seed does not drift (the seed is the
    exact fixed point of the coarse step).
``test_detuned_fill_seed_is_an_equilibrium_of_the_coarse_step``
    The phase companion of the test above. On resonance the fixed point is
    real and positive, so a seed in the wrong frame is indistinguishable from
    one in the right frame; with half a bandwidth of detuning it acquires
    ``arg(-1 / lambda)`` (~-27 deg here) and the seed must carry it, or turn
    0 opens with the injection transient the pre-fill exists to remove.
    Thirty no-beam coarse steps must reproduce the analytic fixed point in
    magnitude *and* phase to ``1e-9``.
``test_n_pretrack_seeds_init_voltage_with_the_fill``
    ``on_run_simulation`` replaces ``_init_voltage`` with the pre-fill seed.
``test_injection_voltage_without_n_pretrack_raises``
    ``injection_voltage`` without a ``n_pretrack`` budget raises.

``TestExactCoarsePropagator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The coarse-grid step is the exact exponential propagator. Over one step the
per-cavity envelope obeys ``dV/dt = lambda V + s`` with the source ``s`` held
constant, so ``V_{n+1} = e^L V_n + s dt (e^L - 1)/L`` with ``L = lambda dt``
(the derivation is in the Notes of
``IQCavityFeedbackCoarseGrid._advance_coarse_voltage``). The expected values
are spelled out by hand with ``np.exp``, on steps large enough that a
first-order truncation would be off by percent rather than by ULPs.

``test_default_reference_step_is_the_closed_form``
    One ``_advance_coarse_voltage`` step of a default-constructed feedback
    (``Q_L = 20``, ``delta_omega_cavity_resonance dt = 0.3``) equals
    ``e^L V + s dt (e^L - 1)/L`` to ``rtol = 1e-13``.
``test_default_kernel_and_reference_paths_advance_the_closed_form``
    Five cells of a hand-seeded single segment (``Q_L = 50``,
    ``delta_omega_cavity_resonance dt = 0.2``, a carried generator current on cell 0 and the
    bias afterwards, beam on cells 1-4) follow the exact recursion to
    ``rtol = 1e-12`` for both source components and their sum, on the numba
    kernel and on the Python reference path alike (one subtest each).
``test_pure_detuning_preserves_magnitude``
    Under pure detuning (``delta_omega_cavity_resonance dt = 0.5``, no decay, no drive) the
    exact step is a rotation by 0.5 rad with ``|V|`` preserved; a first-order
    step would grow ``|V|`` by ``sqrt(1.25)`` there.
``test_solver_switch_is_rejected``
    There is one coarse propagator: a keyword that selects another one
    (``True`` or ``False``) raises ``TypeError``.

``TestSharedCoarseStepArithmetic``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The per-cell and the vectorised coarse step must be *one* spelling. The
recursion exists twice -- ``_advance_coarse_voltage`` (per cell, the reference)
and ``_segment_step_multipliers`` (vectorised, feeding the numba kernel) -- and
both must be built from the module-level helpers in
``blond.physics.feedbacks.cavity_solvers`` (``coarse_step_exponent``,
``exponential_voltage_multiplier``, ``exponential_drive_weight``). Two
independent spellings are exactly how the two paths drifted apart before (the
vectorised one lacked the scalar zero-step guard), so these tests pin them to
the shared functions **bit-for-bit**, not to within a tolerance.

``test_step_exponent_is_shape_agnostic``
    A scalar step and a one-element array give the identical exponent
    ``L = -omega dt / (2 Q_L) + 1j relative_detuning omega dt``.
``test_exponential_update_is_the_shared_propagator``
    The per-cell exact update equals ``v * exponential_voltage_multiplier(L)
    + drive * exponential_drive_weight(L)`` exactly (``assertEqual``, no
    tolerance).
``test_segment_multipliers_match_the_per_cell_step``
    The invariant the numba-vs-Python bit-identity pin rests on: over three
    step sizes (``2 pi``, ``0.5 pi``, ``1e-6``, one subtest per cell),
    ``_segment_step_multipliers`` returns exactly the per-cell multiplier and
    drive weight.
``test_drive_weight_guards_the_scalar_zero_step_only``
    The removable singularity of ``W = (e^L - 1) / L`` is guarded only where
    it is reachable: a scalar zero step takes the limit ``1``, while an
    *array* zero deliberately still yields ``nan`` -- the vectorised path
    never sees one (a segment with a coincident coarse point is deferred to
    the per-cell loop), so an elementwise guard would only cost the hot
    recursion an extra pass.
``test_zero_step_leaves_the_voltage_untouched``
    A zero-length step returns exactly the input voltage.

``TestVoltageSetpointValidation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Constructor validation of the explicit ``voltage_setpoint``. The RF station's
phase correction is formed against the parent-derived
``station_voltage_coarse_grid``, whose phase is 0 by construction, so an
explicit setpoint with a non-zero phase would be regulated by the PI controller
but never reflected in the applied kick. The constructor therefore accepts only
real, positive setpoints (phase 0; rotate ``phi_rf`` on the station instead)
rather than silently splitting the two frames.

``test_real_positive_setpoint_accepted``
    A real, positive setpoint is stored unchanged, both as a plain float
    (``30e6``) and as a zero-imaginary complex (``30e6 + 0.0j``).
``test_none_setpoint_accepted``
    ``None`` (the parent-derived setpoint) stays supported and is stored
    as ``None``.
``test_complex_setpoint_raises``
    A setpoint with a non-zero imaginary part raises ``ValueError``, with
    a message naming the required phase 0.
``test_negative_setpoint_raises``
    A negative (phase pi) setpoint raises ``ValueError``.

``TestFineGridSeedPrecedesTheWindow``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fine-grid seed is the coarse state BEFORE the forward span: the centre
preceding the first forward cell, propagated beam-free to
``profile.cut_left``. That centre lies at or before the passage origin, so the
seed always predates the window -- and it predates every deposit of the
passage, the first forward cell's included, which is what lets a window begin
before the first forward centre. Driven on a hand-built 8-cell constant-step
grid whose centres are ``(k + 0.5) t_rf``.

``test_charge_before_first_coarse_centre_is_accepted``
    A window starting at ``0.5 pi`` (left of ``c0``) *with* charge is tracked
    and produces a fine-grid antenna voltage.
``test_first_cell_deposit_stays_out_of_the_seed``
    Undriven cavity with zero carried state, a 50 A deposit in the FIRST
    coarse cell and a charge-free fine window: the coarse grid shows the
    deposit (``> 1e4`` V) while the fine grid stays at zero. A seed taken AT
    ``c0`` would start from that deposit instead.
``test_charge_free_window_before_first_centre_is_allowed``
    The same early geometry with a zero fine-grid beam current completes
    and produces a fine-grid antenna voltage.
``test_charge_right_of_first_coarse_centre_is_allowed``
    The ordinary geometry (``cut_left = 1.5 pi >= c0``) with charge stays
    accepted.


``test_generator_current_controller.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for the standalone generator-current controller
(``blond.physics.feedbacks.generator_current_controller``): the
phase-preserving magnitude clamp, the klystron-power-to-current conversion, the
abstract controller interface, the saturating PI control law with its two
anti-windup schemes, the construction-time fixing of the loop delay and the
frame the PI error is handed over in. The controller is pure signal
processing, so all but the last of these drive it with plain numbers -- no
cavity, profile or ``Simulation``.

``TestClampMagnitude``
~~~~~~~~~~~~~~~~~~~~~~

The phase-preserving magnitude clamp ``clamp_magnitude``.

``test_preserves_phase_and_clamps_magnitude``
    Clamping sets the magnitude to the limit and keeps the phase.
``test_leaves_small_values_unchanged``
    A value below the limit passes through unchanged.
``test_handles_arrays_including_zero``
    Array input is clamped element-wise; zero entries stay zero.
``test_none_limit_is_a_no_op``
    With no limit the input is returned unchanged.

``TestCurrentLimitFromPower``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The klystron-power-to-current-limit conversion ``current_limit_from_power``.

``test_matched_generator_relation``
    ``I_max = sqrt(2 P / ((R/Q) Q_L))``.

``TestAbstractController``
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``GeneratorCurrentController`` interface.

``test_cannot_instantiate_abstract_base``
    The interface has an abstract ``update_generator_current`` and cannot be
    instantiated.
``test_default_limit_is_a_no_op``
    The base ``limit()`` applies no actuator limit.
``test_compiled_scan_interface_names_the_controller``
    A controller that does not advertise ``supports_envelope_scan`` must
    reject all three compiled-scan entry points -- ``envelope_scan_kernel``,
    ``envelope_scan_state`` and ``absorb_envelope_scan_state`` (one subtest
    each) -- with a ``NotImplementedError`` naming the offending class
    (``"_Trivial supplies no compiled envelope scan"``), so a feedback wired
    to the wrong controller fails loudly instead of running a
    half-implemented scan.

``TestGeneratorCurrentPIController``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The saturating PI control law mapping a voltage error to a generator current.

``test_constant_current_passthrough_with_zero_gains``
    With zero gains the output is the constant current bias, for any error.
``test_proportional_only``
    Pure P control returns ``I_bias + K_p * error``.
``test_loop_delay_holds_output_until_error_propagates``
    With ``n_delay`` samples the error acts only after ``n_delay`` updates.
``test_integral_accumulates_linearly``
    Pure I control integrates a constant error linearly.
``test_anti_windup_freezes_integral_while_saturated``
    The integrator does not wind up while the output is clamped.
``test_integral_resumes_after_desaturation``
    Once the output is back in range the integrator accumulates again.
``test_output_magnitude_is_clamped_with_phase_preserved``
    The returned command never exceeds the configured limit.
``test_limit_clamps_an_array_to_max_output``
    ``limit()`` enforces the klystron limit on an external current array.
``test_limit_is_a_no_op_without_a_limit``
    Without ``max_output``, ``limit()`` returns the input unchanged.
``test_negative_delay_is_rejected``
    A negative loop delay raises.

``TestLoopDelayIsFixedAtConstruction``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``n_delay`` is read-only. The delay line is a fixed-size circular buffer sized
once from the constructor value, so a later write could not change the delay;
it is refused instead of being ignored.

``test_n_delay_reads_back_the_constructor_value``
    ``n_delay`` returns the constructor value, for 0, 1 and 7.
``test_n_delay_is_a_property_over_private_storage``
    The value lives on ``_n_delay``; ``n_delay`` is a ``property``.
``test_assigning_n_delay_raises``
    Assigning ``n_delay`` on a built controller raises ``AttributeError``.
``test_delay_line_length_tracks_the_constructor_value``
    The delay line holds ``n_delay + 1`` errors, from the constructor value.
``test_int_coercion_still_applies``
    A float loop delay is coerced to ``int``.

``TestDelayLineStateHandoff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The delay line is a circular buffer and must behave exactly like a deque of
``n_delay + 1`` errors. The controller hands it to the compiled envelope scan
at every tracked span; a deque would have to be rebuilt element by element in
Python on the way back, which dominates at the delay of ~1300 samples of a
physically slow LLRF. These tests pin the observable behaviour.

``test_matches_the_deque_law_bit_for_bit``
    Buffer and deque agree exactly -- ``assertEqual``, not a tolerance --
    over ``n_delay`` 0, 1, 2, 5, 20 and 137, limited and unlimited.
``test_scan_state_round_trip_is_lossless``
    Marshalling to the kernel and absorbing the result back leaves the delay
    line and the integral unchanged.
``test_scan_state_hands_out_a_copy``
    The buffer handed to the kernel is a copy, not the live state, so
    scribbling over the handed-out buffer must not reach the controller.
``test_delay_line_reports_oldest_first``
    The deque view keeps oldest-to-newest order across a buffer wrap.

``TestDirectionalAntiWindup``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The opt-in anti-windup scheme ``anti_windup="directional"``. The klystron
clamp limits the magnitude of the command and leaves its phase free, so the
integrator can only wind up outward. On a clamped sample the scheme drops
the part of the integral increment that pushes the command further out and
keeps the rest; ``"conditional"``, the default, freezes the whole increment.
Most tests use a pure integral controller (``K_i = 1e-3``) whose bias of 2
is twice its limit of 1, so it is saturated from the first sample and the
command stays close to the real axis.

``test_the_default_is_the_conditional_freeze``
    Without the argument ``anti_windup`` reads ``"conditional"``.
``test_an_unknown_scheme_is_refused``
    ``anti_windup="freeze"`` raises ``ValueError`` naming the argument.
``test_a_tangential_increment_is_kept``
    An error of ``1j``, across the command. The directional integral equals
    the error minus its projection on the command, has no component along
    the command (both to 15 decimal places) and keeps nearly all of the
    increment (imaginary part 1 to 6 places). The conditional integral of
    the same step stays exactly zero.
``test_an_inward_increment_is_kept_whole``
    An error of ``-0.5`` pulls the command back towards the limit circle, so
    the integral is exactly ``-0.5``.
``test_an_outward_increment_is_dropped``
    Ten steps with an error of ``+10`` along the command leave the integral
    at zero to 12 decimal places. A failure means that the scheme winds up.
``test_outward_is_judged_by_the_integral_term``
    With ``K_i = -1e-3`` the error ``+0.5`` drives the command inward and is
    kept exactly: the direction is that of ``K_i`` times the increment, not
    that of the error.
``test_below_the_limit_it_is_the_conditional_law``
    200 random errors through a PI with a three-sample delay, without a limit
    and with one that is never reached (1e3): the outputs and the final
    integral of the two schemes are exactly equal.

``TestPIErrorFrame``
~~~~~~~~~~~~~~~~~~~~

The error must reach the controller in the frame the generator current acts in.
The coarse voltage is ``V = V_beam + V_gen exp(-i phi_rf_loop)`` and the error
is formed on it, ``e_kick = V_set - V``. The controller's output is a generator
current driving ``V_gen`` in the design frame, so ``dV / dI_gen`` carries
``exp(-i phi_rf_loop)``. Handing ``e_kick`` over unrotated would multiply the
open-loop gain by that rotation, which inverts the proportional path past a
phase-loop offset of ``pi / 2``. This is the one class in the module that builds
a feedback -- with a recording stub controller -- rather than driving the
controller alone. The station clock is set through a patched ``phi_rf_loop``.

``test_error_is_rotated_into_the_generator_frame``
    With ``phi_rf_loop = 0.9``, a unit antenna voltage and a zero setpoint,
    the recorded error is ``-exp(+i phi_rf_loop)`` to 12 decimal places.
``test_no_offset_leaves_the_error_untouched``
    Without a phase-loop offset the rotation is exactly unity, so the
    error is ``-1 + 0j``.


``test_generator_current_pi_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Integration tests for the controller-driven cavity feedback: an
``IQCavityFeedbackCoarseGrid`` with a ``GeneratorCurrentPIController`` attached
(``controller=``). Module helpers ``build_controller``, ``build_feedback`` and
``run_coarse_transient`` construct an RCS1-like loop at its no-beam steady state
and drive ``circuit_track`` on a hand-built constant-step grid with a beam
current switching on mid-turn. The diagnostic plots are gated by the module
switch ``PLOT_DIAGNOSTICS`` (``None`` disables them, the CI default; ``"save"``
writes a PNG next to the file; ``"show"`` also opens a window), so the
``test_plot_*`` methods below skip unless it is set.

``TestGeneratorPower``
~~~~~~~~~~~~~~~~~~~~~~

Klystron power from the generator current.

``test_generator_power_formula``
    Checks ``P = 0.5 (R/Q) Q_L |I|^2``.
``test_generator_power_defaults_to_the_coarse_grid``
    Called without an argument, ``generator_power()`` reads the stored
    ``generator_current_coarse_grid`` -- equal element-wise to passing that
    array explicitly, and carrying real watts (non-vacuous).

``TestReflectedPower``
~~~~~~~~~~~~~~~~~~~~~~

The reflected-power readout ``reflected_power()`` against analytic steady
states of the cavity. The solver drives the envelope with ``2 I_gen -
I_beam``, so the forward wave is ``V_for = (R/Q) Q_L I_gen``; total reflection
without beam and zero reflection at the matched point then leave no free
factor in the definition. The voltages are set by hand from the formulas,
nothing is tracked. The readout has to subtract the generator current in the
frame of the composed antenna voltage, which the last four tests check.

``test_superconducting_cavity_without_beam_reflects_everything``
    At ``V = 2 (R/Q) Q_L I_gen`` the ratio of reflected to forward power is 1
    to 9 decimal places: there are no wall losses and no beam to take power.
``test_detuned_cavity_without_beam_still_reflects_everything``
    The same with the detuned steady state ``2 (R/Q) Q_L I_gen / (1 - i tan
    psi)`` for ``tan psi`` of -2.071, -0.5, 0 and 1.3. Detuning turns the
    field but dissipates nothing.
``test_beam_matched_cavity_reflects_nothing``
    At ``V = (R/Q) Q_L I_gen``, where the beam takes the whole forward wave,
    the reflected power is 0 W to 9 decimal places.
``test_power_balance_forward_minus_reflected_is_beam_power``
    ``P_for - P_refl = 0.5 Re(V I_beam*)`` for five random pairs of complex
    currents at the on-resonance steady state ``V = (R/Q) Q_L (2 I_gen -
    I_beam)``, to ``1e-9`` of the forward power. A wrong factor in front of
    the antenna voltage fails here.
``test_reflected_power_defaults_to_the_coarse_grid``
    Without arguments the readout uses the stored coarse grids of generator
    current and antenna voltage; the result equals passing both arrays
    explicitly and is not zero.
``test_generator_current_is_rotated_into_the_antenna_frame``
    A beam-free steady state composed with a generator frame rotation ``r``
    of -20 degrees still reflects everything (12 decimal places). Passing a
    unit rotation explicitly gives ``|2 r - 1|^2`` instead, which must differ
    from 1 by more than 0.1: the unrotated readout reports more reflected
    than forward power.
``test_power_balance_holds_in_the_composed_frame``
    The power balance again, for five random frame rotations and current
    pairs with ``V = (R/Q) Q_L (2 r I_gen - I_beam)``, to ``1e-9`` of the
    forward power.
``test_default_rotation_is_the_feedbacks_current_one``
    Without backfill rotations ``reflected_current()`` uses the passage's
    generator frame rotation (``exp(0.4i)`` here), and a fresh feedback
    carries a rotation of exactly 1.
``test_default_rotation_is_per_cell_on_the_coarse_grid``
    A grid of two backfill cells and one forward cell, each with its own
    rotation. The default readout, and the readout of the stored coarse
    voltage array passed explicitly, equal the per-cell one exactly; a copy
    of that array gets the passage's rotation. The two readouts differ on
    both backfill cells and agree on the forward cell.

``TestFeedbackControllerDelegation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The feedback delegates the error-to-current conversion to its controller.

``test_update_delegates_error_and_step_to_controller``
    The controller update receives the correct antenna-voltage error and
    per-step time.
``test_update_before_circuit_track_is_rejected``
    The controller recovers its sampling time from
    ``omega_times_dt / omega_input``, and ``omega_input`` is set only by
    ``circuit_track``; reaching the update path first raises
    ``RuntimeError`` (``"called before circuit_track"``) and the controller
    is never consulted with an undefined step.
``test_no_controller_keeps_constant_current``
    Without a controller the generator current stays at the constant bias.

``TestHighIntensityBunchTransient``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One transient is run in ``setUpClass`` and shared. A constant RF beam current
switches on mid-turn; the beam loading sags the voltage, then after the loop
delay the PI controller restores it.

``test_steady_state_before_the_bunch``
    Voltage and current are stationary before the bunch arrives.
``test_generator_current_reacts_only_after_the_loop_delay``
    The generator current stays at the constant bias for ``n_delay`` samples,
    then moves.
``test_beam_loading_pulls_the_voltage_down_first``
    The antenna voltage sags within the delay window.
``test_voltage_vector_returns_to_setpoint``
    The integrator restores the complex (I and Q) voltage to its setpoint.
``test_generator_current_settles_at_compensation_value``
    The generator current ends at the beam-loading compensation
    ``I_ff + I_beam / 2``.
``test_generator_power_goes_up``
    The klystron power rises while the voltage is restored.
``test_plot_coarse_power_and_voltage``
    Opt-in diagnostic plot of the coarse power/voltage transient.

``TestKlystronPowerLimit``
~~~~~~~~~~~~~~~~~~~~~~~~~~

With the current clamped below the required compensation value, the loop
saturates.

``test_generator_current_never_exceeds_the_limit``
    ``|I_gen|`` stays at or below the configured maximum.
``test_generator_current_saturates_at_the_limit``
    The controller drives the klystron into saturation.
``test_voltage_does_not_return_to_setpoint``
    With saturated power the voltage cannot be restored.
``test_plot_coarse_power_and_voltage``
    Opt-in diagnostic plot of the power-limited (saturated) transient.

``TestSinglePulseBunchTransient``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single bunch passage (the beam current switched on and then off again)
contrasted with sustained loading, both with a clamped generator current.

``test_clamp_is_active_during_the_passage``
    While the bunch is present the generator current saturates.
``test_voltage_returns_to_setpoint_after_the_bunch``
    Once the bunch has passed, the voltage vector recovers to ``V0``.
``test_generator_power_returns_to_baseline``
    The klystron power rises during the bunch and then drops back.
``test_sustained_loading_does_not_recover``
    The contrast case keeps sagging instead of returning to ``V0``.
``test_plot_single_pulse_vs_sustained``
    Opt-in diagnostic plot contrasting a bunch passage with sustained load.

``TestLoopDelaySampleSemantics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``n_delay`` counts coarse-grid *samples*, not time: with a sub-stepped grid the
physical loop delay is ``n_delay * n_rf_periods_per_coarse_grid * t_rf`` and
shrinks with the sub-step.

``test_delay_is_counted_in_samples_not_time``
    The generator current first reacts at the same *sample* offset after
    beam-on for the standard (``n = 1``) and sub-stepped (``n = 0.5``) grid.

``TestFineGridCurrentInheritsTheKlystronLimit``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The klystron limit is enforced once, by the controller on every coarse
command. The fine-grid generator current is a linear interpolation of those
commands and therefore needs no clamp of its own.

``test_fine_grid_current_never_exceeds_the_limit``
    With the generator driven into saturation over many turns on the real
    ``circuit_track`` path, the coarse commands reach the limit and the
    interpolated fine-grid current never exceeds it.

``TestPerProfileVoltageOverTurns``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A multi-turn transient run once in ``setUpClass`` and shared; checks the
per-profile (fine-grid) gap voltage turn over turn.

``test_no_distortion_before_the_bunch``
    Before the bunch, the per-profile voltage sits at the setpoint.
``test_beam_loading_distorts_the_profile_voltage``
    The bunch produces a clear transient distortion of the voltage.
``test_distortion_peaks_right_after_the_bunch_arrives``
    The largest distortion is the beam-arrival transient, not a slow drift.
``test_per_profile_voltage_recovers_toward_setpoint``
    The final-turn distortion is well below the transient peak.
``test_plot_per_profile_voltage_over_turns``
    Opt-in diagnostic plot of the per-profile voltage over turns.


``test_pi_feedback_full_tracking.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The PI-controlled feedback inside a *real tracked* ``Simulation`` -- the
complement to the hand-built coarse grids above. A matched ``BiGaussian``
``mu_plus`` bunch with strong beam loading is tracked through a real ring
(half-drift / station / half-drift per section) with the backfill/forward
reference tracking, under acceleration, with a
``GeneratorCurrentPIController`` regulating every station. Each PI tracking
configuration asserts physical behaviour and then *pins* the end-of-turn
antenna-voltage and generator-current trajectories against hardcoded
reference values (characterization: any change of the tracked feedback
numerics shows up here first); the driven open-loop steady state, total
reflection on every cell, the continuity of the kick-frame voltage across
the backfill span, the zero-intensity phase neutrality, the per-station
phase-loop step (beam-induced field kept in place, generator walk-off,
closed-loop damping), the numba-kernel bit identity and the refusal of a
station RF-frequency offset are guarded end to end here as well.
Setting the ``PI_TRACKING_PRINT_PINS`` environment variable prints the
recorded trajectories, from which the pins are taken; without pins (``None``)
the pin tests skip.

``TestDrivenSteadyStateFastRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free cavity holds its steady state on the fast ramp. With the
matched generator bias and no beam the coarse recursion has the exact fixed
point ``V_ss = 2 (R/Q) Q_L I_gen = V_design``, independent of the RF frequency
and of the step size, so an on-resonance constant-drive cavity
(``use_controller=False``, zero intensity) must sit at ``V_ss`` however fast
the ramp moves and however many stations the ring has. A phase applied to the
carried voltage itself would turn the generator-driven field too, and the
constant drive would pull it back, which shows as a drift of ``|V_ant|``. Each
test gates the end-of-turn ``|V_ant|`` at ``1e-8`` relative over five fast-ramp
turns.

``test_single_section_holds_steady_state``
    Control: one station holds ``V_ss`` on the fast ramp.
``test_multi_section_holds_steady_state``
    Two stations, one backfill segment per passage.
``test_four_sections_hold_steady_state``
    Four stations: three backfill segments per passage.

``TestReflectedPowerIsTotalOnEveryCell``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free, on-resonance cavity with the matched bias reflects its
whole forward power on every coarse cell of every passage, backfill span
included: ``reflected_power() / generator_power()`` is gated at ``1e-8``
from ``1`` over three fast-ramp turns (``TestReflectedPower`` in
``test_generator_current_pi_feedback.py`` pins that limit on single
samples).

The grid composes the generator component of each cell with the phase-loop
offset in force there, so the default readout must subtract the generator
current with the same rotation. The two ramped tests step ``phi_rf_loop`` of
every station to 0.1 rad after turn 0. The backfill span of the next passage
still lies before that step; read with the passage's rotation, its cells would
reflect ``|2 exp(0.1i) - 1|^2``, i.e. 1.02 times the forward power. Each ramped
test therefore also reads the power with the passage's rotation passed
explicitly: that must hold on the forward span and deviate by more than
``1e-3`` somewhere on the backfill span, so a pass is not vacuous.

``test_two_sections_fast_ramp``
    Two sections: the backfill span is half of every passage.
``test_four_sections_fast_ramp``
    Four sections: three backfill segments per passage.
``test_no_offset_control_four_sections``
    Control: the same ramp without a phase-loop step. Every rotation is then
    unity, and the passage's rotation passes the ``1e-8`` gate on the backfill
    cells too: the ramp itself rotates nothing.

``TestKickFrameVoltageIsContinuousAcrossBackfill``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The kick-frame antenna voltage must not jump where nothing happens. Fast ramp,
three turns, beam on, on resonance. Without a deposit between two adjacent
coarse cells only the cavity decay changes the voltage; its phase against the
design RF of the segments stays.

A zero-gain, zero-bias recording controller, with zero feedforward bias and
initial voltage, keeps the generator component exactly zero, so the voltage of
each tracked cell is ``pi_setpoint - error``. These premises are asserted first
(one error per cell, silent generator, sum equal to the beam component,
``phi_rf_loop == 0``, charge-free edge cells). Checked from passage 1 on: every
passage boundary (last forward cell of passage ``m`` to first backfill cell of
``m + 1``), backfill segment boundary, backfill-to-forward step and step inside
a backfill segment, on cells holding more than ``1e5`` V.

The phase gate is ``1e-13`` rad, which is rounding. The magnitude gate is ten
times the decay over the longest coarse step of ``1.5 t_rf``, about ``3.7e-5``.
A resonance other than the design RF of the segment being replayed turns the
voltage inside the backfill span and fails the phase gate.

``test_two_sections_fast_ramp``
    Two sections, one backfill segment per passage; also asserts that the
    passage and backfill-to-forward steps were actually checked.
``test_four_sections_fast_ramp``
    Four sections, three backfill segments per passage, so the segment
    boundaries are checked (and counted) too.
``test_constant_energy_control_four_sections``
    Control: the same ring, recording and gates without a ramp, so a failure
    of the ramped cases alone comes from the ramp, not the fixture.
``test_single_section_control_fast_ramp``
    Control: one section has no backfill span on its later passages, so only
    the passage boundary is checked.


``TestDrivenFeedbackIsPhaseNeutralWithoutBeam``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free cavity on its setpoint must hand the station NO phase: the
readout is a no-op.
Two-section fast ramp (4 GeV + 20
MeV/turn), zero intensity, matched generator bias, six turns; each test gates
``max |phase_correction|`` over all turns at ``1e-12`` rad, the rounding of the
fine-grid solve. Any phase added to the design-locked drive at the readout
would walk the bucket off the design synchronous phase with no beam at all.

``test_matched_bias_applies_no_phase``
    Constant matched drive: the headline zero-intensity no-op.
``test_pi_loop_applies_no_phase``
    A PI loop holding the same setpoint must be phase-neutral too.

``TestDetunedLoopHoldsSetpointAcrossBackfillSpan``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A detuned, PI-regulated cavity must hold its setpoint for the *whole* turn,
backfill span included. With ``delta_omega_cavity_resonance != 0`` the matched
no-beam drive is not the feedforward bias but ``I_0 (1 - i tan psi)``, ``tan psi = 2 Q_L
delta_omega_cavity_resonance / omega_rf``: cancelling the detuning precession needs a reactive
standing current, which the PI finds on the forward span. A multi-section ring
then replays the remaining ``(N - 1) / N`` of the turn as no-beam backfill
segments, and ``reset_arrays`` seeds that span with the **last commanded**
generator current rather than the constant feedforward bias -- a zero-order
hold over an interval in which the loop issued no new command. Replaying it
with the bias instead lets the antenna voltage precess by the analytic
excursion ``|dV| / V_set ~ delta_omega_cavity_resonance * T`` (independent of ``Q_L`` and
``R/Q``) -- ``3.2e-2`` per turn for the two-section case -- on the very sample
that seeds the fine grid the bunch is solved on, so it is not self-correcting.
No beam is tracked on purpose: without beam loading the correct answer is
exactly the setpoint on every coarse sample, so the assertion has no tolerance
budget to hide in. Constant energy (63 GeV), five
turns, turn 1 skipped while the loop converges from ``initial_voltage``, gate
``1e-6`` relative.

``test_detuned_loop_holds_setpoint_over_the_whole_turn``
    Two sections, one half-bandwidth of detuning: the half-turn backfill
    span must not drive the cavity off its setpoint.
``test_four_sections_hold_setpoint_over_the_whole_turn``
    Four sections, so the backfill span is 3/4 of the turn rather than
    1/2. The excursion scales with the span duration, which makes this
    the direct fingerprint of the backfill reconstruction rather than of
    any forward-pass effect.
``test_matched_bias_control_case_still_exact``
    Control: on resonance the bias *is* the held current. Same ring, same
    loop, same assertion, only ``delta_omega_cavity_resonance = 0`` -- so a failure of the
    detuned cases comes from the detuning, not from a broken fixture.
``test_undriven_detuned_cavity_is_left_free_running``
    Control: with no controller attached the detuned cavity must still
    precess away from the setpoint (> 20 % by the last turn). Guards
    against "fixing" the above by writing a matched current into the grid
    unconditionally.

``TestPIFullTrackingSingleSectionFastRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One section on the fast (transition-adjacent, 4 GeV + 20 MeV/turn) ramp.

``test_reference_follows_energy_program``
    The reference energy gains exactly ``DELTA_E_TURN`` per turn.
``test_loop_acts_on_the_generator_current``
    The PI moves the generator current away from the pure feedforward bias.
``test_beam_loading_sags_the_voltage``
    The bunch passage visibly sags ``|V_ant|`` below the setpoint.
``test_voltage_recovers_by_turn_end``
    The loop restores ``|V_ant|`` to the setpoint by the end of a turn.
``test_bunch_stays_bounded``
    The bunch length stays finite and bounded (no blow-up).
``test_pinned_trajectories``
    Characterization pin of the exact recorded trajectories.

``TestPIFullTrackingMultiSectionSlowRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two sections on the operating-point (63 GeV, slow) ramp, so the pinned
trajectories characterise a representative production regime; the
transition-adjacent fast ramp is covered by
``TestPIFullTrackingMultiSectionFastRamp``. The pins hold at ``rtol = 1e-6``;
the behavioural tests are independent of them and assert that both stations
hold the setpoint and respond to the loading.

``test_reference_follows_energy_program``
    The reference energy gains exactly ``DELTA_E_TURN`` per turn.
``test_loop_acts_on_both_stations``
    Both stations' PI loops move their generator currents.
``test_beam_loading_sags_both_stations``
    The bunch passage sags ``|V_ant|`` at both stations.
``test_voltage_recovers_on_both_stations``
    The loops restore ``|V_ant|`` to the setpoint by the turn end.
``test_pinned_trajectories``
    Characterization pin of the exact recorded trajectories.

``TestPIStepsOnEveryTrackedCell``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The PI loop must act on **every** tracked coarse cell, the ``no_beam``
backfill reconstruction segments included. A real LLRF regulates
continuously; a loop confined to the forward passage is open-loop for
``(N - 1) / N`` of every turn on an ``N``-section ring and merely holds the
current the forward pass last commanded (a 6 % duty cycle on a 16-section
ring). The tests instrument the controller call count against
the recorded per-turn forward and total cell counts, and read the
generator current over the backfill span. All run in the regime where every
frame rotation is exactly unity (multi-section, constant energy, no
phase-loop offset), so the expectation does not depend on the frame; the
per-cell rotations of a backfill span are pinned by
``TestReflectedPowerIsTotalOnEveryCell``.

``test_controller_stepped_on_every_cell_two_sections``
    Two sections, constant energy: controller calls equal the *total* cell
    count, not the forward count.
``test_controller_stepped_on_every_cell_four_sections``
    Four sections: the backfill span is 3/4 of the turn and is stepped.
``test_single_section_turn0_backfill_is_stepped_too``
    A single-section ring reconstructs its first turn by backfill
    (``n_total > n_forward`` on turn 0); those cells are stepped as well.
``test_generator_current_is_regulated_on_the_backfill_span``
    Physical pin: the peak-to-peak generator-current magnitude over the
    backfill span is non-zero on the settled turns -- a forward-only loop
    leaves a zero-order hold there, exactly ``0.0``.

``TestPIFullTrackingMultiSectionFastRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two sections on the transition-adjacent fast (4 GeV + 20 MeV/turn) ramp -- 5x
steeper at 1/16 the energy of the slow-ramp pins. The pins characterise the
source-split coarse envelope, both parts ringing at the design RF of each ring
segment, under a PI that regulates the applied kick on every cell. They run at
``rtol = 1e-6``; the physics gates of the class -- sag, loop response, setpoint
recovery, bounded bunch -- are independent of them and sit at their own
thresholds. ``TestDrivenFeedbackIsPhaseNeutralWithoutBeam`` pins the
zero-intensity behaviour these numbers build on.

``test_reference_follows_energy_program``
    The reference energy gains exactly ``DELTA_E_TURN`` per turn.
``test_beam_loading_sags_both_stations``
    The bunch passage sags ``|V_ant|`` at both stations.
``test_loop_acts_on_both_stations``
    Both stations' PI loops move their generator currents.
``test_voltage_recovers_on_both_stations``
    The loops restore ``|V_ant|`` to the setpoint by the end of every turn.
``test_bunch_stays_bounded``
    The bunch length stays finite and bounded (no blow-up).
``test_pinned_trajectories``
    Characterization pin of the exact recorded fast-ramp trajectories.

``TestDemodulationFrameIsStatedNotDerived``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The beam current is demodulated at exactly ``pi``, not at the geometry. The
convention fixes the frame at ``omega_c * dT = pi`` (mod ``2 pi``) and the
coarse grid is built to deliver it, but the product is only approximately
that: ``dT`` is the tail left by the PRECEDING segment while ``omega_c`` is
THIS segment's carrier, so under a ramp the two part by the fractional
per-segment frequency change. The frame is therefore stated
(``demodulation_phase=np.pi``) and ``_assert_demodulation_frame_aligned``
checks the geometry against it instead of handing it over; ``dT`` keeps its
second role, the binning shift. The class wraps ``rf_beam_current`` in a mock
around tracked runs of the module's ``_run_config`` fixture (4 GeV,
20 MeV/turn, 3 turns).

``test_every_passage_is_demodulated_at_exactly_pi``
    All six passages of the two-section run are called with
    ``demodulation_phase == np.pi``.
``test_the_geometry_it_replaces_carries_the_ramp_lag``
    Non-vacuity: on the ramp the derived frame misses ``pi`` by more than
    ``1e-7 pi`` on every passage and stays below the guard's ``1e-3 pi``, at
    1, 2 and 4 sections (measured worst case ``3.5e-6``, ``1.7e-6`` and
    ``8.7e-7 pi`` -- more sections, smaller frequency step per segment).
``test_constant_energy_needs_no_correction``
    Control: without a ramp the geometry lands on ``pi`` to better than
    ``1e-9 pi`` (measured ``1.9e-11``).

``TestPhaseStepKeepsTheBeamInducedFieldInPlace``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A step of the station's RF phase must not move the beam-induced field, whether
a phase loop writes it to ``phi_rf_loop`` or a phase programme to
``phi_rf_design``. Either is a STEP of the RF reference, and the
demodulation/readout chain -- which keeps every deposit fixed relative to the
RF wave -- would otherwise apply every carried deposit ``step`` further along.
The feedback counter-rotates the carried beam-sourced envelope by ``exp(-i
step)`` once, at the cell where the offset changes (the per-cell beam step
rotation built by ``_update_frame_rotations``). Single section, constant 63
GeV, undriven (zero bias, zero initial voltage, no controller) so the readout
is the beam-induced field alone; the step (0.3 rad) is written after turn 1 and
the run compared with an identical unstepped one.

``test_readout_phase_is_continuous_across_the_step``
    One subtest each for a step of ``phi_rf_loop`` and of ``phi_rf_design``.
    The runs are identical before the step, and ``phi_rf`` really moves by it.
    The absolute readout phase ``phase_correction + phi_rf`` on the turn after
    the step agrees with the unstepped run within 0.03 rad (the residual is
    this passage's own deposit, demodulated in the new frame); without the
    counter-rotation it would move by the full 0.3 rad.

``TestPhaseStepWalksTheGeneratorFieldOff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The design-anchored generator field does not follow a step of the RF
reference, so a beam-free, matched-bias cavity must read out the driven
field at MINUS the step from the next passage on. The offset is the
station clock ``phi_rf_loop`` the frame rotations compose with. Single
section, constant 63 GeV, no controller, five turns, step 0.2 rad written
after turn 2.

``test_readout_reports_minus_the_step``
    ``phase_correction == -phi_rf_loop`` to ``atol=1e-9`` rad on every
    passage after the step, and zero to the same tolerance before it.

``TestClockedPhaseStepInsideTheWindowKeepsTheFieldInPlace``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A phase step that falls inside the profile window must not move the
beam-induced field either. ``TestPhaseStepKeepsTheBeamInducedFieldInPlace``
steps the phase at a passage boundary, where the step lands on the first
forward cell. A clocked loop can also step at a controller sample after that
cell and before the bunch. The fine solve starts from a seed taken before the
forward span and runs in the frame of the bunch's cell, so it has to be given
every step up to that cell.

Undriven cavity (no bias, initial voltage or controller), one section,
constant 63 GeV, four turns, so that the readout is the beam-induced field
alone. The window spans ``1.5 pi`` to ``6.5 pi`` and the bunch sits at 2
``t_rf``. A phase loop of gain zero carries an offset programme that steps by
0.3 rad one cell after the first forward cell of turn 2. The reference is the
same run without the programme. Nothing can move the field before the bunch of
that passage is kicked, so the phases are compared at ``1e-9`` rad.

``test_the_step_lands_inside_the_window_before_the_bunch``
    The premise: the bunch's cell is two cells after the first forward cell,
    the step lies after the first forward cell and not after the bunch's, the
    kick phases of the turns before are identical, and ``phi_rf`` at the
    bunch of turn 2 is 0.3 rad higher than in the reference.
``test_coarse_grid_at_the_bunch_cell_never_moved``
    Control: the lab-frame phase of the coarse grid at the bunch's cell is
    the reference's to ``1e-9`` rad.
``test_kick_phase_is_continuous_across_the_clocked_step``
    The charge-weighted absolute kick phase ``phi_rf + phase_correction`` on
    turn 2 is the reference's to ``1e-9`` rad. If only this test fails and
    the control passes, the step is missing from the fine solve.

``TestStationPhaseLoopOnTheRing``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The loop closed on a tracked ring. Two sections at constant 4 GeV with a
``StationPhaseLoop`` attached to each station, twelve turns, the matched
bunch launched 2 deg late (``dt_offset``), ``reference_phase`` set to the
launch phase of the unshifted bunch, gain 0.5 at zero latency: the field
the loop writes reaches the bunch a turn later, 0.9 rad of synchrotron
phase, in quadrature with the error. The observable is the scatter of
the recorded centroid error about its mean over the last eight passages
against the first eight.

``test_the_loop_damps_the_launch_error``
    The first error is the 2 deg launch error and the late scatter is
    below 15 % of the early one.
``test_without_the_loop_the_error_keeps_oscillating``
    Gain zero: the late scatter stays above half the early one.
``test_the_mirrored_gain_anti_damps``
    Gain -0.5: the late scatter exceeds 1.5x the early one (2.8 to 6.9
    deg), so the damping above is not a coincidence of the fixture.
``test_a_latency_of_a_turn_still_damps``
    A latency of a full turn makes the loop act on the previous
    passage's measurement, half a period older: 2.6 to 0.29 deg, still
    below 20 % of the early scatter.
``test_zero_gain_is_bit_neutral``
    Gain zero against no loop element at all: minimum voltage, current
    deviation, last voltage and readout phase agree bit for bit over
    four turns, so the loop's bookkeeping in the feedback is exactly
    inert while the offset does not change.

``TestKernelMatchesReferenceEndToEnd``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The numba coarse-envelope kernel (the default path) must reproduce the
pure-Python reference recursion bit-for-bit through a full tracked
``Simulation``, not just on the isolated hand-built grids of
``test_envelope_kernel.py``.

``test_multi_section_kernel_vs_python_bit_identical``
    A two-section, four-turn fast-ramp PI run on the default numba kernel
    and again on the pure-Python reference records byte-identical
    ``v_min``, ``v_last`` and ``i_max_dev`` trajectories -- covering the
    multi-section, turn >= 1 carried-state backfill segments inside the
    real turn loop.

``TestRfFrequencyOffsetIsRefused``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The MuCol feedback does not support a station RF-frequency offset: its
frames are anchored to the design RF, and a global frequency loop is
incompatible with the MuCol architecture, so a ``delta_omega_rf`` other
than zero is refused (``_refuse_rf_frequency_offset``), whether it is
preset before the run or written during it, e.g. by a beam feedback. Two
sections, constant 63 GeV, zero intensity.

``test_a_preset_offset_is_refused_at_run_start``
    An offset set on the stations before the run stops it with a
    ``NotImplementedError`` naming ``delta_omega_rf`` before any tracking.
``test_an_offset_written_during_the_run_is_refused``
    An offset written on a station by a per-turn hook stops the next
    passage with the same ``NotImplementedError``.

``TestPhaseLoopMeasuresTheBunchItKicks``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What the cavity feedback hands to its phase loop at a passage: the coarse cell
of the bunch and its centroid phase. One section, constant 4 GeV.

``test_the_bunch_cell_is_the_charged_forward_cell``
    The bunch sits at 1.3 ``t_rf`` in the default window, which starts at 0.75
    ``t_rf``. On each of three turns the cell whose frame the readout uses
    must be the forward cell with the largest beam current. Counting cells
    from the start of the window instead would be off by one here.
``test_escaped_particles_do_not_move_the_measured_centroid``
    Twelve macroparticles are moved 300 ns away just before the loop measures.
    The recorded phase error must stay within 0.01 degrees of the run without
    them, because the measurement covers the profile window only, as a pickup
    would. The mean over all macroparticles moves by 33.6 degrees.


``test_helpers.py``
^^^^^^^^^^^^^^^^^^^

Tests for the cavity-response solvers (first- and second-order, both in
``blond.physics.feedbacks.cavity_solvers``) and the
beam-current demodulation in ``blond.physics.feedbacks.beam_current``. The
solvers are driven directly on a static profile -- no ``Beam`` tracking and
no full ``Simulation``.

``TestCavityResponseSolverConvergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First-order forward Euler (``cavity_response_sparse_matrix``) versus
second-order Crank-Nicolson (``cavity_response_sparse_matrix_second_order``),
both integrating the same cavity-envelope ODE and converging to the multi-turn
resonator convolution.

``test_second_order_more_accurate_at_low_binning``
    At coarse binning the Crank-Nicolson solver beats Euler by orders of
    magnitude.
``test_solver_convergence_orders``
    Halving the bin size shrinks the error by ~2 for Euler (``O(dt)``) and
    ~4 for Crank-Nicolson (``O(dt^2)``).
``test_solvers_agree_as_predicted_by_convergence_rate``
    The two solvers differ by the (first-order) Euler truncation error, which
    halves as the bin count doubles.
``test_second_order_flag_routes_through_the_class``
    ``IQCavityFeedbackCoarseGrid(second_order_fine_grid_solver_enable=...)``
    reproduces the matching standalone solver bit-for-bit and lands far
    closer to the convolution.

An opt-in debug plot (``DEBUG_PLOT``, ``_plot_convergence``) shows the
convergence slopes and the residual against the convolution solver.

``TestRfBeamCurrentDownsampling``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Charge conservation of the coarse-grid downsampling in ``rf_beam_current``,
plus the argument and geometry guards around it. The charge past the last
coarse-cell boundary must be kept, and every write index must land inside the
coarse grid, or the call raises. The sweep positions
the bunch at 0.08, 0.2, 0.5 and 0.9 of a 1.5-``t_rf`` window on an RCS1-like
25900-cell grid.

``test_downsampling_conserves_demodulated_charge``
    Re-binning the fine-grid demodulated charge onto the coarse grid conserves
    the complex sum, for bunches swept across the cell boundaries.
``test_every_fine_bin_lands_in_the_coarse_cell_it_maps_to``
    Total charge cannot show a bin that is moved to a neighbouring cell. Here
    one fine bin at a time carries charge, on both sides of every coarse-cell
    boundary of a 48-bin window plus the first and last bin, and with ``dT =
    0`` only the cell that the bin's own time rounds to may be charged.
``test_lowpass_filter_attenuates_the_fine_current``
    The optional ``use_lowpass_filter`` (20 MHz cutoff against a 1 GHz
    carrier) genuinely acts: the filtered fine-grid current keeps the shape
    and stays finite, differs from the unfiltered one, and carries a smaller
    L2 norm.
``test_sampling_time_without_n_points_is_rejected``
    ``sampling_time`` with ``n_points=None`` cannot size the coarse grid and
    raises ``TypeError`` (``"n_points is required when sampling_time"``).
``test_raises_when_charged_bins_map_before_turn_zero``
    An underflow that *carries charge* raises rather than warns. With
    ``dT = -2 t_rf`` the whole bunch maps to ``ind_fine < 0``; NumPy negative
    indexing would deposit it in the *last* coarse cells (measured: 100 % of
    the fine-grid charge in negative-mapping bins, peak at index 25899 of
    25900) -- roughly a forward-segment span late, and reported by nothing
    else once it has wrapped. The message names
    ``before the start of the coarse grid``.
``test_warns_only_when_negative_bins_carry_no_charge``
    Anti-false-positive pin for that underflow guard: a small negative ``dT``
    pushes only the *leading, charge-free* bins below the grid start, so the
    ``before turn time 0`` warning is emitted without a raise
    -- and the charge must be conserved. The raise is reserved for bins
    that actually carry charge, using the same relative-threshold idiom as
    the last-coarse-cell guard.
``test_first_coarse_cell_carries_its_own_charge``
    A bunch in the first coarse cell is downsampled into it like any other.
    The feedback seeds the fine solve BEFORE that cell, so nothing
    double-counts it.
``test_first_coarse_cell_guard_is_gone``
    ``forbid_charge_in_first_coarse_cell`` is not an argument: passing it
    raises ``TypeError``.
``test_error_when_last_coarse_cell_populated``
    With ``forbid_charge_in_last_coarse_cell=True`` (used by the feedback),
    charge in the last coarse cell raises: a cell's beam current drives the
    step that ends at its own centre, and the step from this passage's last
    centre into the next passage's grid has no cell -- and no charge -- of
    its own. Downsampled onto three cells, so a late bunch sits in the last.
``test_no_error_when_last_coarse_cell_empty``
    A mid-window bunch leaves the last cell numerically empty (the guard uses
    a relative threshold, not ``!= 0``).
``test_last_coarse_cell_guard_is_opt_in``
    Without the flag a populated last cell is accepted.
``test_incomplete_capture_is_not_warned_about_here``
    Incomplete capture is NOT reported by this consumer. The check is in
    ``ProfileBaseClass._warn_if_beam_not_captured`` (see *Guards
    tested outside the feedbacks tree*), which owns the window and the
    histogram and warns once at fill time; a copy here would fire once
    per passage against that latch. Modelled by a density factor putting
    only half the macroparticles in the window.
``test_no_warning_when_profile_captures_full_beam``
    No warning when the window captures everything.
``test_raises_when_profile_longer_than_coarse_grid``
    A window longer than the coarse grid raises ``ValueError`` instead of
    wrapping. Folded onto a 3-cell grid, two bunches 3 ``t_rf`` apart in a
    5 ``t_rf`` window would share a cell and one would *overwrite* the other,
    losing 50 % of the demodulated charge silently. The guard is
    ``ProfileBaseClass.check_fits_in_span``.
``test_span_guard_still_raises_after_the_loss_check_moved``
    The two guards answer different questions -- "is the beam inside the
    profile?" versus "does the profile fit the span it is re-binned
    onto?" -- and the fold destroys charge even when the whole beam is
    captured. The first question is the profile's; this one is asked here and
    must raise, including for a profile whose capture is incomplete.
``test_raises_when_profile_starts_after_coarse_grid``
    A window entirely past the grid raises a ``ValueError`` naming the
    coarse-grid index, not a bare ``IndexError``. This one is raised by
    ``rf_beam_current`` itself, not by ``check_fits_in_span``.
``test_raises_when_profile_binning_is_coarser_than_the_grid``
    ``hist_step > sampling_time`` desyncs the downsampling loop: it walks
    ``ind_fine`` assuming it advances by at most 1 per fine bin, and the
    running group counter *is* the coarse index, so a rounded jump of 2
    leaves the counter behind and charge lands at the wrong **time** while
    the total stays conserved -- silent corruption. Measured on the fixture
    (3 ``t_rf`` window, 16 bins, ``sampling_time = t_rf / 8``, ratio 1.5):
    all charge went into coarse cells 0-7 instead of the true 0-23, with the
    complex total conserved to 1.8e-16 relative. Raises ``ValueError``, the
    message naming ``coarser than the coarse grid`` and
    ``n_rf_periods_per_coarse_grid``.
``test_binning_just_finer_than_the_grid_is_accepted``
    Anti-false-positive pin for that binning guard: sub-stepping
    (``n_rf_periods_per_coarse_grid < 1``) shrinks ``sampling_time``, so a
    legitimate profile can approach the bound from below. The worst ratio
    measured across ``tests/unittests/physics/`` is 0.12 (the ``n = 0.25``
    sub-stepped grid-geometry cases in ``test_rf_center_grid.py``), so a
    ratio of ~0.94 sits far beyond any real configuration and must still be
    accepted -- and still conserve charge.
``test_long_window_that_fits_still_conserves_charge``
    Anti-false-positive pin: the same 5 ``t_rf`` two-bunch window the
    3-cell grid rejects is perfectly valid on an 8-cell grid and must keep
    conserving charge. This is the geometry
    ``test_multibunch_beam_loading.py`` relies on (~8 ``t_rf`` window on a
    13-cell grid, window/span ratio
    0.62 -- the widest legitimate one in the suite), so the threshold may
    not creep below it.

``TestRfBeamCurrentDemodulationPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``demodulation_phase`` states the frame ``dT`` would otherwise derive. ``dT``
carries two roles -- it rotates the demodulation carrier by ``dT * omega_c``,
and it shifts the fine-to-coarse binning, which follows physical sample times.
The coarse-grid caller needs the frame to be exactly the convention value
``pi`` (its grid is built to deliver it, but the product of a tail measured
against one carrier with the next segment's carrier only approximates it)
while the binning must keep following the real tail; stating the phase
separates the two. The fixture demodulates a mid-window Gaussian with a tail
of a third of an RF period -- far enough from ``pi`` that the stated and the
derived rotation cannot coincide by accident.

``test_the_stated_phase_replaces_the_derived_rotation``
    With ``demodulation_phase=pi`` the fine-grid envelope is the derived one
    turned by ``exp(1j * (pi - dT * omega_c))`` to ``1e-12``, and the two
    really differ on this fixture.
``test_the_binning_still_follows_the_time``
    Stating the phase leaves every coarse cell's charge magnitude unchanged
    -- and, non-vacuously, changing ``dT`` by one RF period does move them.
``test_the_carrier_phase_offset_still_adds_on_top``
    ``carrier_phase_offset`` rotates the stated frame by exactly its own
    value (``1e-12``), independently of it.

``TestRfBeamCurrentCounterRotating``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Direction-signed charge in the RF beam current. In the symmetric muon-collider
ring the counter-rotating mu-minus beam has opposite charge *and* opposite
direction, so its gap current has the **same sign** as the co-rotating mu-plus
beam. The source side of ``rf_beam_current`` uses
``beam.signed_charge_with_direction()`` (charge negated for a counter-rotating
beam), matching the RF-kick and wake-kick conventions; for co-rotating beams it
equals the plain particle charge.

``test_counter_rotating_mu_minus_matches_co_rotating_mu_plus``
    CR mu-minus current is bit-identical to the mu-plus current on both the
    fine-grid and coarse (downsampled) paths of ``rf_beam_current``.
``test_co_rotating_mu_minus_flips_the_sign``
    Charge alone (same direction) flips the current -- ordinary
    opposite-charge physics untouched.
``test_counter_rotating_mu_plus_flips_the_sign``
    Direction alone (same charge) flips the current -- the complementary
    corner of the sign matrix.
``test_co_rotating_signed_charge_is_the_plain_charge``
    For any co-rotating beam the signed charge reduces to the plain particle
    charge, so the direction handling leaves co-rotating results bit-unchanged.

``TestUnifiedRfBeamCurrentMigrationPin``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Migration pin of the unified ``rf_beam_current`` coarse path. The recorded
values were produced by driving the pre-merge ``rf_beam_current_partial`` (the
timing-class forward-pass variant that was folded into ``rf_beam_current``) on
this exact fixture -- mid-window Gaussian, 1024 bins -- with ``dT`` and
``carrier_phase_offset`` both nonzero. The unified function must
reproduce them byte-exactly, pinning the merged coarse path (bin-centre offset
``sampling_time / 2``, carrier-phase rotation, downsampling loop, remainder
handling) to the pre-merge behaviour.

``test_unified_coarse_path_matches_recorded_partial_output``
    Exact equality (no tolerance) against the recorded outputs: the fine-grid
    complex sum, absolute sum and centre sample, plus the full recorded
    8-cell coarse grid.


``test_mtw_vs_nondriven_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compares the same single cavity modelled as a ``MultiPassResonatorSolver``
(multi-turn resonator convolution) and as a non-driven
``IQCavityFeedbackCoarseGrid`` whose antenna voltage, with the beam as the
only excitation, is the beam-induced voltage. ``make_noisy_profile`` builds the
shared noisy-Gaussian static profile (edge bins zeroed).

``TestSinglePassInducedVoltage``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Single pass, mock-driven, no ``Simulation``; the lab-frame induced voltages
agree to < 1 %.

``test_induced_voltage_matches_non_driven_feedback``
    Pointwise (within 1 % of peak), shape (relative L2 < 1 %) and peak
    amplitude (within 1 %) agreement.
``test_zeroed_profile_edges_remain_zero``
    Guards the precondition that the edge bins carry no charge.
``test_feedback_without_beam_or_generator_is_silent``
    A non-driven feedback with zero initial voltage induces nothing.

``TestMultiTurnFeedbackVsConvolution``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Full ``Simulation`` with a dummy particle-less beam driving static profiles
over several turns. The feedback's coarse grid is propagated turn over turn
through the backfill/forward reference tracking, and its beam-induced gap
voltage (minus a no-beam reference run) is compared per turn and per section
against the accumulating convolution voltage. Uses a high ``Q_L = 1.29e6`` so
the previous-pass wake survives (~88 % per turn). Results are cached per the
full config tuple (``n_sections``, ``acceleration``, ``n_rf_periods``,
``fast_ramp``, ``delta_omega_cavity_resonance`` and the turn/harmonic
overrides).

``test_multiturn_wake_accumulates_over_turns``
    The multi-pass wake genuinely builds up turn over turn (peaks ~1, 1.9, 2.8)
    and the first turn matches the feedback to single-pass accuracy.
``test_multiturn_feedback_propagation_matches_convolution``
    Coarse-grid propagation matches the convolution on every turn (single
    section, static cycle).
``test_multiturn_multiple_sections``
    Holds for multi-section rings (2, 3, 10 RF stations per turn), exercising
    the backfill/forward reference tracking across stations.
``test_multiturn_with_acceleration``
    Holds under acceleration (``MagneticCyclePerTurnAllRFStations``), where
    ``t_rev``, the RF frequency and the backfill segments vary turn over turn.
``test_multiturn_substepped_matches_convolution``
    Beam loading computed on a sub-stepped coarse grid
    (``n_rf_periods_per_coarse_grid < 1``) stays correct on a static cycle.
``test_multiturn_fast_ramp``
    A single section on the fast (transition-adjacent) ramp matches the
    retuning convolution.
``test_multiturn_fast_ramp_multisection``
    Multi-section (2 and 4 stations) on the fast ramp matches the retuning
    convolution. Between two passages both models follow the design RF of
    every ring segment; a feedback that rang at one frequency over the whole
    interval would drift away turn by turn. Measured over the five turns: at
    most 0.006 %, against the common 2 % gate.
``test_multiturn_fast_ramp_substepped``
    The sub-stepped (n = 0.5) carried wake holds on the fast ramp, on one
    section. The frame of a sub-stepped grid -- the ``dT`` the guard checks,
    not the value demodulated at -- is the gap between two segments of the
    tiling, a pure time.
``test_multiturn_fast_ramp_multisection_substepped``
    The full combination (2 sections, fast ramp, n = 0.5), which adds the
    backfill-to-forward handover between segments of different frequency.
``test_multiturn_secular_drift_long_horizon``
    Long-horizon guard for the shorter consistency tests: 2 sections on the
    fast ramp, undriven, for 20 turns. A phase error between the resonance
    histories of the two models adds up over the passages, so the fitted slope
    of the relative error over turns 2 to 19 must stay below 0.005 pp/turn and
    the last turn's error below 0.05 %. Measured: 0.00103 pp/turn and
    0.0198 %. Both sides must carry voltage and all errors must be finite, so
    the agreement is not vacuous.
``test_multiturn_nondivisible_harmonic_is_rejected``
    KNOWN LIMITATION, pinned as a contract. A harmonic not divisible by
    ``2 * n_sections`` leaves a quarter-period residual per half-drift, so
    ``omega_c * dT`` lands away from ``pi``: the beam-induced voltage would
    be rotated by that angle and, past ``0.5 pi``, sign-inverted -- the bunch
    accelerated by its own wake. The configuration is **refused** rather than
    computed. ``_assert_demodulation_frame_aligned`` (in
    ``cavity_feedback.py``, called unconditionally before every coarse
    demodulation) raises ``ValueError`` before any voltage is produced, and
    by root cause rather than by symptom: the same geometry also pushes
    charge into the first coarse cell, which is harmless (the fine solve is
    seeded before that cell), so nothing
    downstream would flag the geometry at all.
    The gap versus the geometry-agnostic solver is real, but it is a refusal,
    not a silently wrong answer. The test asserts that ``ValueError`` and
    that its message stays actionable (it must still name ``omega_c * dT``
    and ``not divisible by the number of``), for the static and the fast
    two-section config. It is deliberately *not* an ``expectedFailure``: an
    xfail passes on any error, so it would survive the limitation being
    replaced by an unrelated crash, and it would fail as an unexpected pass
    once the geometry is generalised. The other multi-section tests reduce
    the harmonic to a multiple of ``2 * n_sections`` to avoid this.
``test_multiturn_detuned_regression_lock``
    Regression-locks the proven-good static detuned-cavity regimes
    (``delta_omega_cavity_resonance`` of a few to ~10 half-bandwidths across static/fast x 1/2
    sections); the feedback tracks the detuned convolution to < 0.3 %.
``test_multiturn_driven_generator_beam_part_linearity``
    With a matched generator bias (``I_g = V / (2 (R/Q) Q_L)``) driving the
    cavity, the isolated beam-induced part (beam run minus no-beam reference)
    is independent of the drive to ~1e-6, and single-section ``|V_ant|`` holds
    at ``V_ss`` to ~1e-9 -- the linearity the reference-subtraction relies on.
``test_multiturn_substepped_detuned``
    Sub-stepping (n = 0.5) combined with a static detuning of +/- two
    half-bandwidths holds against the convolution on both the static and fast
    cycles.
``test_multiturn_counter_rotating_mu_minus_matches_mu_plus``
    The symmetric-ring counter-rotating requirement applied to the feedback:
    a counter-rotating mu-minus beam (opposite charge x opposite direction =
    identical direction-signed gap current) reproduces the co-rotating
    mu-plus run **bit-for-bit** through the full multi-turn Simulation --
    feedback gap voltage, no-beam reference and convolution induced voltage
    alike. Single section, static cycle, one beam per run (the
    two-simultaneous-beam mainloop is a separate open problem).

``TestExponentialSolverEndToEnd``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

End-to-end accuracy of the exact exponential coarse-grid propagator in the two
regimes where its exactness matters (the unit-level closed-form checks live in
``TestExactCoarsePropagator`` under ``test_mucol_cav_fdbk.py``). Reuses the
full-``Simulation`` harness of ``TestMultiTurnFeedbackVsConvolution`` --
convolution reference, beam feedback and no-beam feedback reference per
config; the low-``Q_L`` runs call ``_run_multiturn_case`` directly (the
``q_l_override`` is deliberately not part of the ``_feedback_vs_convolution``
cache key).

``test_exponential_solver_low_q_l_agreement``
    Low-``Q_L`` absolute accuracy pin: harmonic 20 and ``Q_L = 32`` give
    the largest per-step decay any end-to-end test exercises
    (``pi / Q_L ~ 0.098``) while ~14 % of the wake survives each turn.
    Gates: < 3 % vs the convolution per turn and < 5 % on the carried-wake
    increment ``v(k) - v(0)``. Honest caveat: a first-order and the exact
    coarse step share common ``O(1/Q_L)`` floors (IQ-envelope truncation,
    within-cell charge placement), so this observable does not rank their
    accuracy -- the discriminating test is the detuning one below.
``test_exponential_solver_large_detuning_matches_convolution``
    The discriminating regime: a static detuning of 3.5e6 rad/s (~1100
    half-bandwidths) at the standard operating point. The exact propagator
    rotates at magnitude 1 and stays < 1 % from the detuned convolution on
    every turn. The factor ``sqrt(1 + theta^2)`` of a first-order step would
    compound to ~10 % per turn on the carried wake here and fail the gate.


``test_energy_gain_ind_voltage_vs_nondriven_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Tracks an actual ``BiGaussian`` ``mu_plus`` bunch through a real one-turn
``Simulation`` (one ``DriftSimple`` + one ``SingleHarmonicRFStation``) and
checks that the induced-voltage *energy gain* applied to the particles is the
same whether it comes from the multi-turn resonator solver (a separate wake
kick) or from the operating-point feedback (beam-induced part isolated by the
zero-intensity reference run). Runs for a stationary ``ConstantMagneticCycle``
and an accelerating ``MagneticCyclePerTurn``.

``TestEnergyGainMTWvsNonDrivenFeedback``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_feedback_runs_in_full_simulation``
    The feedback tracks through a full ``Simulation`` (regression for the
    renamed ``_turn_counter`` attribute); the beam-induced kick is a few % of
    the design voltage.
``test_mtw_applies_charge_times_induced_voltage``
    The multi-turn wake applies exactly ``charge * V_induced(dt)`` per particle.
``test_applied_energy_gain_consistent``
    The wake and the feedback apply the same beam-induced energy gain
    (pointwise within ~3 % of peak, relative error < 2 %).
``test_applied_energy_gain_consistent_with_acceleration``
    Same under acceleration, after removing the common ``-delta_E_turn``
    acceleration offset; both paths reproduce the programmed reference-energy
    gain.

An opt-in debug plot (``_plot_energy_kick``) shows the applied energy kick
against arrival time; its file output is commented out (see
`Data and assets`_).


``test_beam_loading_sign_vs_design_rf_phase.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The fundamental theorem of beam loading, pinned against the design RF phase
and against the demodulation frame. The feedback demodulates the beam current
at the design carrier with an explicit ``carrier_phase_offset``, while the
station kicks at ``sin(omega_rf ts + phi_rf + phase_correction)`` with
``phi_rf = phi_rf_design + phi_rf_loop``; the demodulation must therefore
subtract the *whole* phase the station adds back, ``phi_rf``. Leaving
``phi_rf_design`` out would rotate the beam-induced voltage by
``-phi_rf_design`` and, at ``phi_rf_design = pi``, invert the loading outright.

Ring, cavity and bunch are those of
``test_energy_gain_ind_voltage_vs_nondriven_feedback.py``, which pins the
same induced kick against the independent ``MultiPassResonatorSolver`` at
``phi_rf_design = 0`` -- so here that already-validated case is the reference
the other design phases must reproduce. The beam-induced part is isolated
exactly, by linearity, as nominal-intensity minus zero-intensity on the same
operating-point cavity.

``TestBeamLoadingSignVsDesignRfPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The bunch must lose energy to its own wake at every design phase. Measured on
this fixture: the induced kick is negative for every macroparticle (mean
``-7.8483e5`` eV) and is the same array for ``phi_rf_design`` in ``{0, pi/2,
pi, -0.7}`` to ``2.6e-7`` eV, i.e. ``2e-13`` of the peak.

``test_feedback_forbids_charge_in_the_last_coarse_cell``
    Wraps ``rf_beam_current`` during one tracked turn and checks that every
    coarse demodulation of the timing class passes
    ``forbid_charge_in_last_coarse_cell=True`` and no guard for the first cell.
``test_bunch_loses_energy_to_its_own_wake_at_zero_design_phase``
    Control: at ``phi_rf_design = 0`` every particle is decelerated.
``test_bunch_loses_energy_to_its_own_wake_at_pi_design_phase``
    At ``phi_rf_design = pi``, where a missing design phase would invert the
    loading, every particle must still be
    decelerated.
``test_induced_kick_does_not_depend_on_the_design_rf_phase``
    Shifting ``phi_rf_design`` shifts the design wave and the induced field
    together, so the induced kick is the same array for
    ``pi``/``-0.7``/``0.7`` as for 0, to ``1e-9`` of the peak.
``test_design_rf_phase_flips_the_beam_free_kick_at_pi``
    Readout-side guard: a driven, beam-free cavity on its setpoint still
    reproduces ``V sin(omega_rf ts + phi_rf)``, so the ``pi`` kick is the
    exact negative of the ``0`` one (holds to ``4e-15``): the design phase is
    accounted for on the demodulation side only, not by rotating the generator
    frame.

``TestDemodulationFrameGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The coarse grid must sit an odd multiple of ``pi`` from the RF bucket. With
``carrier_phase_offset`` cancelling the station and readout phases, ``omega_c *
dT`` is the only phase left in the sign of beam loading, and the bunch loses
energy only while ``cos(omega_c * dT) < 0``. The coarse grid delivers that by
seeding every segment half an RF period in, but a sub-stepped grid tiles at
``omega_c * dT = 2 pi n``, which is an odd multiple of ``pi`` **only** for ``n
= 0.5``. So ``n = 0.9`` is an ordinary-looking input that would invert the
loading (measured on this fixture: the bunch would GAIN ``+8.43e4`` eV instead
of losing ``-7.87e4``), and ``_assert_demodulation_frame_aligned`` -- called
unconditionally before every coarse demodulation -- refuses it. The beam
current is demodulated at the *stated* convention value
``pi`` (``demodulation_phase``), so the guard is what keeps the geometry and
that value consistent: it checks the grid against ``pi`` rather than handing
the grid's own product over to the demodulation.

``test_aligned_steps_decelerate_the_bunch``
    ``n = 0.5`` and ``n = 1`` are both aligned: both decelerate, and they
    agree to within 1 eV.
``test_misaligned_sub_step_is_rejected``
    ``n = 0.9`` raises ``ValueError``, and the message must still name
    ``not aligned with the RF bucket`` and ``n_rf_periods_per_coarse_grid``.

``TestBunchInTheFirstCoarseCell``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A bunch in the first forward coarse cell is tracked, not refused. The fine
solve is seeded from the coarse state BEFORE the first forward centre and
propagated beam-free to ``cut_left``, so the seed predates every deposit of
the passage however early in the forward segment the bunch sits; that cell
is then an ordinary one, its charge driving the coarse step into its own
centre once and the fine solve integrating it once. On this fixture's grid the
forward centres sit at ``(k + 0.5) t_rf`` after a 0.5 ``t_rf`` residual, so the
first cell spans ``(-0.5, +0.5] t_rf``: a bunch at ``0.3 t_rf`` sits in it, and
the same bunch one RF period later sits in the second cell -- the geometry every
other test in this module runs, and therefore the reference.

``test_bunch_in_the_first_coarse_cell_is_downsampled_into_it``
    Non-vacuity: more than half of the demodulated coarse charge really
    lands in cell 0.
``test_bunch_in_the_first_coarse_cell_loses_energy_to_its_wake``
    The fundamental theorem holds there too: no particle gains energy and
    the mean induced kick is negative.
``test_induced_kick_does_not_depend_on_which_coarse_cell``
    Window and bunch shifted together by exactly one RF period give the
    same induced kick to ``1e-6`` of the peak, so the wake is a property of
    cavity and bunch, not of the cell the demodulation bins it into. A seed
    taken at the first forward centre instead of before it would count that
    cell's deposit twice and roughly double the kick.

``TestFirstPassageDemodulationFrame``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A station that opens the ring is demodulated like every other passage.
``calculate_rf_centers_for_backfill`` generates nothing on the first passage
of a station that is the ring's FIRST reference-altering element -- there is
no elapsed span to reconstruct -- so the tail that passage is binned against
is continued backwards out of the segment tiling instead: segments seed at
``t_rf / 2`` and step by ``n t_rf``, so the tail from the virtual centre one
step earlier is ``n t_rf - t_rf / 2``, i.e. ``omega_c * dT = 2 pi n - pi``,
which is ``pi`` (mod ``2 pi``) for integer ``n``. Without it turn 0 alone
would be demodulated exactly ``pi`` out of phase, and that wrongly signed
deposit decays only over ``2 Q_L / omega``. The rule lives in the grid
bookkeeping (``RFCenterGridMixin._close_previous_turn_grid``), which produces
every other segment tail as well. The fixture reuses
this module's cycle, profile and template bunch on a ring whose RF station
comes first, tracked three turns with ``rf_beam_current`` wrapped in a mock.

``test_first_passage_is_in_the_same_frame_as_the_later_ones``
    Every passage's ``omega_c * dT`` is within ``1e-6`` rad of ``pi``, and
    the first agrees with the second to ``1e-9``.
``test_the_feedback_has_no_run_start_seed_hook``
    ``IQCavityFeedbackCoarseGrid._seed_initial_demodulation_frame`` must
    stay absent -- the tail is produced by the grid, not by a run-start
    hook.


``test_feedback_phase_under_acceleration.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Validates the feedback's multi-turn wake **phase** under acceleration against
an independent analytic reference. A real *matched* ``BiGaussian`` beam is
accelerated just above transition (``gamma_t ~ 31`` at ~4 GeV), where the
revolution time changes by ~0.09 ``t_rf`` per turn -- far more than at the
operating point -- which exposes any phase-handling error.

The module function ``analytic_multipass_induced_voltage`` rebuilds the
induced voltage from first principles as a double sum of the resonator wake
``exp(-Phi / (2 Q_L)) * cos(Phi)`` over every past bunch passage, with the
integrated RF phase ``Phi = theta(t_o) - theta(t_e)`` between emission and
observation. The ``fixed_freq`` flag selects a fixed-frequency phase clock
instead and is used only to show that the comparison is sensitive to it.

``TestFeedbackPhaseUnderAcceleration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_feedback_matches_analytic_multipass_reference``
    The feedback reproduces the integrated-phase reference to < 5 % on every
    carried turn (after one overall scale fixed on the first, single-pass turn).
``test_integrated_phase_is_required``
    A fixed-frequency reference diverges (> 30 %), so the comparison does
    depend on integrating the frequency.
``test_setup_is_in_the_frame_slipping_regime``
    Guard: the arrival time slips by more than 0.2 ``t_rf`` against a constant
    revolution time, and the bunch stays in-window.

``TestSolverPhaseUnderAcceleration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_solver_matches_analytic_multipass_reference``
    Reusing the same matched-beam setup, the retuning
    ``MultiPassResonatorSolver`` (``retune_to_rf=True``, no ``delta_f``
    offset) also reproduces the integrated-phase reference: the phase of its
    carried wake is the integral of the RF frequency.

``TestFixedFrequencyWakeWithSubsteppedFrame``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The phase of a fixed-frequency (higher-order-mode) wake is its frequency times
the time between two passages, so the only acceleration error is that of the
arrival times. The solver is driven on a fixed profile
while the reference frame is advanced by ``DriftSubstepped`` (no beam
tracking).

``test_substepped_frame_makes_fixed_frequency_wake_exact``
    A single-beta frame (``n_substeps = 1``) diverges from the analytic
    fixed-frequency reference (> 30 %), while a sub-stepped frame reproduces it
    on every carried turn (relative error < 1 %) -- so the residual is
    frame-time granularity, fixable in the tracking rather than the resonator.

.. note::

   Like the other modules, this one defaults to ``DEBUG_PLOT = False``; set it
   to ``True`` to open the Matplotlib diagnostic plots (blocking), and leave it
   at ``False`` for a headless/CI run.


``test_wake_vs_feedback_dynamics.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A self-consistent multi-turn *dynamics* twin: the same matched ``BiGaussian``
``mu_plus`` bunch is tracked through two full ``Simulation`` rings that differ
**only** in the beam-induced-voltage model -- one uses the multi-pass resonator
wake (``MultiPassResonatorSolver``, ``retune_to_rf=True``), the other a
matched-bias non-driven ``IQCavityFeedbackCoarseGrid``
(``delta_omega_cavity_resonance = 0``). Where the neighbouring modules pin one slice of the
equivalence (one turn of applied
``dE``; the induced voltage against an analytic reference), this closes the loop
and compares the *self-consistent bunch evolution* many turns deep on the
transition-adjacent fast ramp (~4 GeV, strong beam loading). It borrows the matched-beam constants and ``_t_rf`` /
``_accelerating_cycle`` / ``_matched_template`` classmethods from
``test_feedback_phase_under_acceleration.py`` via an uncollected ``_MatchedBeam``
shim.

``TestWakeVsFeedbackDynamics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_centroid_tracks_between_wake_and_feedback``
    The coherent centroid of the two twin bunches stays far inside ``sigma_dt``
    on every turn.
``test_bunch_shape_tracks_between_wake_and_feedback``
    Per-turn ``sigma_dt`` and ``sigma_dE`` agree to well below 1 %.
``test_emittance_difference_stays_small_and_barely_grows``
    The rms-emittance difference stays tiny and its per-turn *slope* is small --
    a per-turn induced-voltage mismatch would pump the trajectories apart, so a
    bounded slope is the real content.
``test_design_kicks_are_identical_without_beam``
    With the beam removed the two rings coincide to machine precision (both
    apply the identical design kick), so any beam-loaded difference is purely
    the induced-voltage model.
``test_beam_loading_is_strong_and_bunch_stays_captured``
    Guard: the induced voltage reaches a sizable fraction of ``V_DESIGN``, the
    bunch executes real synchrotron dynamics (``sigma_dt`` breathes) and stays
    in-window.
``test_beam_loading_actually_drives_the_dynamics``
    Sensitivity: beam loading moves the centroid ~0.9 ``sigma`` off the
    design-only (no-beam) trajectory -- hundreds of times the wake-vs-feedback
    twin difference -- so the tight agreement is a genuine beam-loading
    cross-check, not two runs that both ignore it.
``test_debug_plot_opt_in``
    Opt-in diagnostic overlay (skipped unless ``DEBUG_PLOT``).


``test_multibunch_beam_loading.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Multi-bunch / multiple-populated-coarse-cell transient beam loading. Every
other feedback test holds a single bunch in a ~1.5 ``t_rf`` window, so only 1-2
of the ~25900 coarse cells are ever populated and the intra-turn wake
propagation *between* well-separated populated cells is never exercised. This
module widens the profile to several ``t_rf`` with two or three unevenly-spaced
Gaussian bunches and checks the trailing bunch, which rides the leading
bunch(es)' carried wake, against the ``MultiPassResonatorSolver``.

The local gates are anchored a few x above the measured feedback-vs-solver
discretization floor (trailing/leading/global ~0.19 %/0.46 %/0.11 %), not a
loose 2 %, so a sub-percent error in the carried inter-cell wake fails.

``TestSinglePassMultiBunch``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Solver vs non-driven feedback on one static multi-bunch profile (no ``Beam``
tracking, no ``Simulation``).

``test_two_bunch_trailing_matches_solver``
    Two bunches (2 and 6 ``t_rf``): feedback vs solver agree at the trailing
    bunch (gate 0.6 %), leading bunch (1.0 %) and whole train (0.3 %).
``test_three_bunch_trailing_matches_solver``
    Three unevenly-spaced bunches (2, 4, 7 ``t_rf``): the last bunch integrates
    two upstream wakes at different lags and still matches locally (gate 0.6 %).
``test_first_coarse_cell_is_empty_on_this_fixture``
    Drives the *real* mucol coarse downsampling and asserts the first coarse
    cell carries negligible charge -- the fixture's coarse alignment, not a
    re-read of the builder's zeroed fine bins. The feedback does not need the
    cell to be empty (the fine solve is seeded before it), but it is the
    alignment the convolution comparisons above are measured with.

``TestMultiBunchMultiTurn``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Full ``Simulation`` (a macroparticle-less dummy beam holds the static
multi-bunch profile); the coarse grid propagates turn over turn and the
beam-induced part (minus a no-beam reference) is compared per turn against the
convolution. Per-turn gates are parametrised and default to a few x above the
measured floors (trailing 0.6 %, leading 1.0 %, global 0.3 %).

``test_multibunch_static``
    Static single section: the coarse grid carries the leading-bunch wake
    across the empty gap to the trailing cell.
``test_multibunch_fast_ramp``
    Transition-adjacent fast ramp: the two populated cells shift as the grid is
    rebuilt each turn, and the carried multi-bunch wake still holds.


``test_two_beam_counterrotating_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two *simultaneous* counter-rotating beams (mu+ co-rotating, mu-
counter-rotating) through the cavity feedback, under
``MainloopCounterRotatingBeams`` (each station tracked once per beam per
turn; ``beams[1]`` traverses the elements in reverse order). Two regimes,
split by the station azimuth -- with the offset-passage regime covered on
the static cycle and under acceleration:

``TestTwoBeamOffsetPassages``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Stations away from the beams' meeting points (two sections: arrivals ``T_rev /
2`` apart, the true pattern of counter-rotating beams in the symmetric ring).
The per-passage grid machinery handles the alternating arrivals natively: each
``_track`` spans the half turn to that beam's next passage, so the envelope
paces at the physical rate and carries each beam's loading into the other's
passage.

``test_feedback_matches_two_beam_convolution``
    The two-beam beam-induced part (two-beam gap voltage minus the two-beam
    zero-intensity reference) matches the two-beam multi-pass convolution at
    every station and turn (gate 0.5 %; measured floors 0.13 % -> 0.04 %).
``test_two_beam_loading_exceeds_single_beam``
    Non-triviality guard: the two-beam convolution differs from the
    single-beam run by well more than the comparison gate, so the equality
    cannot hold with the counter-rotating beam silently ignored.
``test_both_stations_carry_comparable_loading``
    Symmetric ring: both stations see the full two-beam loading (peaks agree
    to a few percent; profiles differ only by their noise seed).

``TestTwoBeamAcceleratingOffsetPassages``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Offset two-beam passages under acceleration (two sections on the
transition-adjacent fast ramp, ~4 GeV, ``gamma_t ~ 31``). Covers the
composition the static class never exercises: a design RF that changes from
segment to segment together with the per-beam **reverse** traversal of the
two-beam mainloop. The
beam-induced part (two-beam gap voltage minus the two-beam zero-intensity
reference, which by linearity also cancels the common acceleration kick) is
compared over five turns against the two-beam multi-pass **retuning**
convolution (``retune_to_rf=True``, no ``delta_f`` offset).

``test_accel_feedback_matches_two_beam_convolution``
    After a non-degeneracy guard (the last-turn convolution carries real
    voltage), the beam-induced gap voltage matches the retuning
    convolution at every station and turn (gate 0.5 %; with bin-centred
    sampling, measured 0.00085 % on turn 0 and 0.00596 % on turn 4).
``test_accel_error_growth_stays_within_budget``
    Bounded growth: the worst-section error stays under the 0.5 %
    gate on every turn, the fitted slope over the post-transient turns
    1..4 stays below 0.05 pp/turn and total growth from the first to last
    turn stays below 0.01 percentage points. Strict monotonic decrease is
    not required.

``TestTwoBeamOffsetPassagesManySections``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same two-beam comparison beyond two sections. Two sections is a special
layout twice over: every station sees the beams exactly ``T_rev / 2`` apart,
and the backfill interval is empty at every station, so the backfill reference
walk is never entered. A 16-section RCS -- what ``rcs_two_beam_example``
actually runs -- has neither property, so these tests carry the validation into
the regime the shipped example uses. The 0.5 % gate is taken from the
two-section class rather than fitted to the measurement.

``test_arrival_spacing_is_never_half_a_turn``
    The premise: at four sections no station sees the beams half a turn apart
    (nor coincident), so narrowing the section counts back to the covered
    two-section layout fails here instead of silently shrinking the coverage.
``test_feedback_matches_two_beam_convolution``
    Static, at four AND six sections: the beam-induced part matches the
    two-beam convolution at every station and turn. Measured 0.128 % falling
    to 0.039 %, essentially identical to two sections.
``test_accelerating_feedback_matches_two_beam_convolution``
    Fast ramp at four sections: more sections mean more backfill segments per
    turn, each at the design RF of its own part of the ring. Bounded by the same absolute and accumulated-error budgets as the
    two-section accelerating test. This catches a backfill-walk
    defect the whole two-section class misses: dropping the last backfilled
    element leaves every two-section comparison green and fails this one --
    a mutation check made off-line, not a standing guard in the module.
``test_two_beam_loading_exceeds_single_beam``
    Non-vacuity: the four-section two-beam convolution differs from the
    single-beam run of the same ring by well over the gate, so the agreement
    above cannot hold with the counter-rotating beam silently dropped.


``TestSimultaneousPassageGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A station at a meeting azimuth (e.g. the single mid-ring station of a
one-section layout) sees both beams at the *same* reference time. The
per-passage machinery would silently serialize the coincident arrivals one full
projection window apart (envelope at twice the physical rate; measured ~47 % L2
waveform error on the first turn), so the feedback detects the coincident
opposite-direction passage (within half a coarse cell) and refuses it.

``test_single_section_two_beam_raises``
    The coincident second passage raises ``NotImplementedError``. The message
    points to the only supported fix -- move the station off the meeting
    azimuth -- and names the ``MultiPassResonatorSolver`` wakefield
    (``allow_delta_t_zero=True``) explicitly as *not* a substitute: that path
    deposits each coincident beam's kick before the other beam's profile is
    registered, so its kicks are wrong (0.5 and 1.5 times the correct mutual
    term, depending on track order). See the design doc's *Counter-rotating
    beams* warning.
``test_single_section_convolution_reference_needs_delta_t_zero``
    Pins that the solver *can* be made to accept a coincident passage: its
    monotonic-clock assertion rejects ``delta_t = 0`` unless
    ``allow_delta_t_zero=True``. This is used to build the single-beam
    convolution reference; it does not make the two-beam coincident kick
    correct (see the warning above).

.. note::

   Integrating two *coincident* beam currents in the feedback (deposit-sum
   into the same forward segment plus an envelope rewind/re-advance) is a
   known open extension; the offset-passage regime above is the physically
   relevant one for even section counts.

``TestBackfillWalkDirectionConsistency``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A structural invariant the physics comparisons above cannot see. Note the two
directions this module mixes: *backfill* is the time direction (reconstructing
the already elapsed stretch of grid), *reverse* is the space direction (the
counter-rotating beam's element traversal). The tests are about their
interaction. ``get_time_omega_array_backfill`` derives its element *order*, its
start index and the per-station section remap it hands ``track_reference`` from
ONE carried flag (``_last_tracked_beam_state_frwrd``), not from the beam being
tracked now; ``beam.is_counter_rotating`` is consulted only on the very first
turn, when nothing has been projected yet. Mixing the two would walk the ring in one beam's direction while applying the
other's energy program. In a single-beam run they always agree, so only a two-beam run
can make them differ, and the pairing itself is pinned directly by
``test_backfill_station_remap_follows_the_walk_direction`` in
``test_rf_center_grid.py``.

At ``n_sections == 2`` the walk is never even entered, because the interval
to backfill is exactly empty at every station: the forward projection spans
one section, ``t_rev / n``, while the other beam reaches station ``i`` a gap
``|n - 2 i - 1| / n * t_rev`` later, and the two coincide exactly when
``|n - 2 i - 1| == 1``. The reference times then match to the bit and the
early return in ``calculate_rf_centers_for_backfill`` fires before the walk.
That is a property of two sections, not a structural invariant of the
projection endpoint: ``|n - 2 i - 1|`` is odd, so beyond ``n == 2`` only the
two middle stations satisfy it -- 2 of 16 on the muon-collider RCS1 layout,
where the walk is therefore entered with a mismatched direction at 14
stations every turn, and is correct there. Both halves are pinned: the
empty-interval early return at two sections, and the fact that the
mismatched walk really is reached beyond it.

The three tests share the instrumented runs, cached per
``(regime, section count)``: they patch
``calculate_rf_centers_for_backfill`` and ``get_time_omega_array_backfill``
to record every call. The two-section tests cover both two-beam regimes
of this module as subtests (static, accelerating fast ramp), because each
moves the reference clock differently; the beyond-two-sections test adds static runs at 4 and 6 sections. Measured in
the static two-section case: 10 of 12 backfill calls carry a direction
mismatch and none reaches the walk; without the early return all 10 would.
The *outcome* cannot be compared instead -- the symmetric half-drift /
station / half-drift layout yields identical arrays for the matched and the
mismatched element order -- so at two sections the "never entered" property
and its gate are what is asserted.

``test_backfill_walk_never_entered_with_mismatched_direction``
    Two sections. Both halves matter: mismatched-direction calls must
    actually occur (otherwise the beams stopped alternating and the test no
    longer exercises the configuration it guards), and none of them may reach
    the element walk.
``test_walk_is_entered_with_a_mismatch_beyond_two_sections``
    The complement, at four and six sections: mismatched calls occur *and*
    reach the walk, and are correct there. The assertion fails
    if the empty-interval coincidence ever turns out to be wider than the
    ``|n - 2 i - 1| == 1`` geometry predicts.
``test_mismatched_calls_are_gated_by_exact_time_equality``
    Pins the mechanism behind the two-section case: every mismatched call
    carries a **bit-exact** zero backfill gap. The assertion is
    ``gap == 0.0``, not ``assertAlmostEqual`` -- the production early return
    uses ``==``, so a merely-approximate equality would not be safe. A
    companion assertion shows the measurement is live: at least one first
    passage (nothing projected yet) has a genuinely nonzero gap and
    legitimately walks.

``TestAsymmetricLayoutNamesTheCause``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two beams need a layout that is mirror-symmetric about the ring start. On any
other layout the backfill walk overshoots the arrival of the counter-rotating
beam. The test patches the drifts so that they take 0.3 and 0.7 of a section
before and after each of two stations, and tracks three turns.

``test_the_messages_name_the_layout``
    The run must stop with a ``ValueError`` whose message contains
    ``mirror-symmetric``, and at least one warning emitted before it must
    contain it as well, so the user is pointed at the layout both times.


``test_generator_current_p_controller.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for ``GeneratorCurrentPController``, the proportional law ``I =
clamp(I_0 + K_p e)`` acting on a delayed error. It is a law of its own, not a
PI with zero integral gain: it has no integral, no anti-windup and its own
compiled scan. The controller is driven with plain numbers (``K_p = 1.7``,
bias ``0.2 + 0.05i``); its compiled scan is compared with this reference in
``TestProportionalControllerKernel`` below.

``TestProportionalLaw``
~~~~~~~~~~~~~~~~~~~~~~~

The control law without a limit, except in the last test. All comparisons are
exact.

``test_is_a_controller_and_not_a_pi``
    It implements ``GeneratorCurrentController``, is no subclass of the PI
    controller and has neither ``gain_integral`` nor ``integral``.
``test_output_is_the_bias_plus_the_gain_times_the_error``
    One update without delay returns ``I_0 + K_p e``.
``test_a_constant_error_gives_a_constant_output``
    1000 updates with the same error return one value. An integral part would
    make the output grow.
``test_the_sample_time_does_not_enter``
    Sample times of 1 ps and 1 ms give the same output.
``test_the_delay_counts_samples``
    With ``n_delay = 3`` the first three updates return the bias and the
    fourth one acts on the error.
``test_no_state_outlives_the_delay_line``
    Two controllers with different histories (50 random errors against 7
    constant ones) are fed the same 40 errors. With ``n_delay = 4`` their
    outputs agree from the sixth shared sample on, so the delay line is the
    only memory.
``test_matches_a_deque_reference_bit_for_bit``
    300 random errors against a reference built from a deque and
    ``clamp_magnitude``, for delays of 0, 1, 5 and 137 samples, without a
    limit and with one of 0.5.

``TestProportionalClamp``
~~~~~~~~~~~~~~~~~~~~~~~~~

The klystron limit bounds the magnitude and keeps the phase.

``test_output_is_clamped_with_its_phase_kept``
    An error of ``1 + 1i`` against a limit of 0.5: the output has magnitude
    0.5 and the phase of the unclamped command, both to 14 decimal places.
``test_limit_clamps_an_array``
    ``limit()`` leaves an entry below the limit untouched and brings one
    above it to 0.5.
``test_limit_is_a_no_op_without_a_limit``
    Without ``max_output`` the array comes back unchanged.

``TestProportionalConstruction``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The delay is fixed at construction, as for the PI controller.

``test_negative_delay_is_refused``
    ``n_delay = -1`` raises ``ValueError``.
``test_n_delay_is_read_only``
    ``n_delay`` reads back the constructor value; assigning it raises
    ``AttributeError``.

``TestProportionalScanHandoff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The state the controller exchanges with its compiled scan.

``test_advertises_a_compiled_scan_of_its_own``
    ``supports_envelope_scan`` is set and ``envelope_scan_kernel()`` returns
    ``envelope_p_scan``, not the PI's scan.
``test_scan_state_carries_no_integral``
    The state is exactly gain, bias, delay buffer (``n_delay + 1`` entries),
    head, limit, klystron time constant (0) and held command (the bias).
``test_an_unlimited_controller_hands_the_kernel_infinity``
    Without ``max_output`` the limit in the state is ``inf``.
``test_scan_state_round_trip_is_lossless``
    After 25 random errors through a nine-sample delay, handing the state out
    and absorbing it again leaves the delay line unchanged.
``test_scan_state_hands_out_a_copy``
    Overwriting the buffer that was handed out does not reach the
    controller's delay line.


``test_klystron_pole.py``
^^^^^^^^^^^^^^^^^^^^^^^^^

The klystron as a low-pass on the RF envelope. Both controllers can carry one
real pole, ``klystron_time_constant``, between the clamped command and the
generator current that drives the cavity. The tracked tests drive the cell
loop of a feedback on a hand-built single segment of one-RF-period cells
(``T_RF = 1`` ns, ``Q_L = 1.29e4``, bias 20 mA) with a random beam current of
order 0.1 mA and a time constant of eight RF periods. ``RTOL = 1e-12`` covers
last-digit differences between numba's and NumPy's ``exp`` and complex
``abs``.

``TestKlystronTimeConstantFromBandwidth``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The conversion of a stated bandwidth into the time constant.

``test_the_pole_loses_the_stated_attenuation_at_the_band_edge``
    For 1 dB over 5 MHz and 3 dB over 2 MHz, the gain of a single pole with
    the returned time constant is evaluated at half the bandwidth from the
    carrier and equals the stated attenuation to 12 decimal places. The
    bandwidth is the full width; taking it as the half width fails here.
``test_one_db_at_five_megahertz_is_32_nanoseconds``
    With the default attenuation, 5 MHz gives 32.39 ns (to 0.01 ns).
``test_a_non_positive_bandwidth_is_refused``
    Zero and a negative bandwidth raise ``ValueError``.

``TestTheControllersCarryThePole``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pole as a constructor argument, on the PI and the P controller.

``test_no_pole_by_default``
    ``klystron_time_constant`` is 0.
``test_a_negative_time_constant_is_refused``
    A negative value raises ``ValueError``.
``test_the_held_command_round_trips_through_the_scan_state``
    The last two entries of the scan state are the time constant and the held
    command, which starts at the bias. A command absorbed from a scan is the
    one handed to the next.

``TestTheCavitySeesTheKlystronOutput``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The generator-current grid holds the klystron output, not the command. With
all gains at zero the controller commands its bias on every sample, so a
segment entered with another current (``35 - 12i`` mA) sees one step of the
command.

``test_the_grid_is_the_single_pole_step_response``
    Over 40 cells the grid equals ``I_0 + (I_carried - I_0) exp(-(c + 1) dt /
    tau)`` to ``RTOL``: for both controllers, on the kernel and the reference
    path, updating the controller every cell and every fourth. At an interval
    of four, a klystron that waited for the controller would give a
    staircase.
``test_the_cavity_is_driven_by_the_grid``
    The generator-sourced voltage of the PI run equals, to ``RTOL``, that of
    the open-loop cavity scan driven by the recorded current grid. A failure
    means that the cavity is driven by something else than what is recorded,
    e.g. the command before the pole.

``TestThePoleInTheClosedLoop``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A regulating loop through the pole: 48 cells, one controller update every four
cells, a two-sample delay.

``test_the_kernel_matches_the_reference_path``
    Generator current and antenna voltage of the kernel agree with the Python
    reference to ``RTOL``, for the P controller and for the PI with both
    anti-windup schemes, without a limit and with one of 20.01 mA, just above
    the bias.
``test_the_held_command_carries_across_spans``
    The segment is tracked as cells 0 to 17 and 18 to 47, a split between two
    controller samples, where only the held command drives the klystron.
    Kernel and reference agree to ``RTOL``. The same run with the held
    command reset to the bias between the spans must differ by more than
    ``1e-6``, so losing the command does not go unnoticed.
``test_the_pole_keeps_the_klystron_limit``
    PI with a proportional gain a hundred times higher (``1e-7``) and a limit
    of 20.01 mA, for both anti-windup schemes. The magnitude of the klystron
    output never exceeds the limit (to ``RTOL``) and reaches at least 99 % of
    it. The clamp comes before the pole, and a low-pass of values inside a
    circle stays inside it.
``test_a_zero_time_constant_is_the_loop_without_a_pole``
    An explicit zero gives exactly the current grid of a controller built
    without the argument, on both paths and for both controllers.


``test_feedforward_table.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The precomputed feedforward tables of the cavity feedback. BLonD only receives
a table; whatever computes it lives outside. Two tables exist. The drive-side
one, ``generator_current_feedforward`` [A], is added to the generator bias
inside the control law, before the klystron clamp. The reference-side one,
``setpoint_feedforward`` [V], is added to the setpoint. Both are indexed on the
feedback's cell clock, which keeps counting across spans, passages and turns.

``TestFeedforwardTable``
~~~~~~~~~~~~~~~~~~~~~~~~

The table object on its own: values, cells per entry and first cell.

``test_an_entry_covers_its_run_of_cells``
    With 16 cells per entry, cells 0 and 15 read the first entry, 16 the
    second and 47 the third.
``test_outside_the_table_nothing_is_fed_forward``
    A table starting at cell 8 returns exactly 0 before its first and after
    its last cell. This differs from a gain schedule, which holds its ends.
``test_over_cells_is_value_at_cell_by_cell``
    ``over_cells`` over a span that starts before and ends after the table
    equals ``value_at`` cell by cell and is ``complex128``.
``test_the_span_of_cells_it_covers``
    Five entries of 16 cells report ``n_entries = 5`` and ``n_cells = 80``.
``test_the_values_are_a_private_read_only_copy``
    Changing the input array afterwards does not change the table, and
    writing to ``values`` raises ``ValueError``.
``test_a_malformed_table_is_refused``
    An empty table, zero cells per entry and a two-dimensional array raise
    ``ValueError``.

``TestDriveFeedforwardInTheKernels``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The drive-side term in the compiled scans of both laws, called directly on 32
cells of a lossless, tuned, beam-free cavity that starts empty, against a
setpoint of 30 MV. The anti-windup test covers the PI only.

``test_a_zero_table_is_bit_neutral``
    An array of zeros in place of the default gives the identical current.
``test_a_uniform_table_is_a_raised_bias``
    A constant table equals raising the bias of the law by the same complex
    value, exactly. The current that seeds the first cell is left alone in
    both runs.
``test_the_clamp_acts_on_the_sum``
    A table entry of 0.5 A against a limit of 60 mA: every cell sits on the
    limit (``rtol = 1e-12``). Adding the table after the clamp would exceed
    it.
``test_the_anti_windup_sees_the_sum``
    The same table keeps the output clamped and the integral exactly at zero,
    while the run without a table accumulates one.
``test_it_is_read_on_controller_samples_only``
    With one controller update every eight cells, a table filled only on the
    samples acts like a uniform one, and a table filled only between them
    like none, both exactly. One entry per controller update is therefore
    enough.

``TestDriveFeedforwardInTheControllers``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Python controllers take the same term.

``test_a_fed_controller_is_one_with_a_raised_bias``
    40 random errors through a PI and a P controller with a two-sample delay
    and a 60 mA limit: feeding a constant forward returns exactly the output
    of a controller whose bias is higher by that constant.

``TestFeedbackReadsItsTablesOnTheCellClock``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The feedback expanding its tables onto the coarse cells: 24 cells with beam
current, one controller update every four cells, tables with one entry per
update. The tables are handed to the constructor of the feedback.

``test_the_tables_are_constructor_knobs_and_off_by_default``
    A feedback built without tables has ``None`` in both attributes. Handed to
    the constructor, each table is the object in its attribute, changes the
    current of the first cell, and gives bit for bit the run of the same table
    assigned to the attribute afterwards.
``test_no_table_and_a_zero_table_are_the_same_run``
    Two tables of zeros leave voltages, current, integral and delay line bit
    for bit as without tables, on the kernel and the reference path.
``test_the_drive_table_moves_the_command``
    A non-zero drive table changes the generator current, so the comparisons
    around it are not vacuous.
``test_the_two_paths_agree_with_both_tables``
    With both tables set, kernel and reference are bit-identical, for the PI
    and the P law.
``test_the_tables_follow_the_cell_clock_across_spans``
    The grid is tracked in spans of 6, 7 and 11 cells, whose boundaries fall
    between controller samples. For each table and path, a single non-zero
    entry (the fourth, then the fifth) must first change the current at
    exactly its own global cell, 12 or 16. A table indexed from the start of
    each span would act elsewhere or not at all.
``test_a_drive_table_without_a_controller_is_refused``
    Without a controller nothing would apply the table, so tracking raises
    ``ValueError`` naming ``generator_current_feedforward``.
``test_the_in_feedback_learner_is_gone``
    The feedback has no attribute or method of a built-in learner
    (four names, one subtest each): computing a table is the caller's task.

``TestWhatALearnerReadsBack``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The public readouts an external learner needs to place a measurement on the
cell clock. Same 24-cell grid, on the reference path, with a P controller that
records every error it is given.

``test_the_cell_clock_is_public_and_counts_tracked_cells``
    ``cell_clock`` is 0 on a new feedback and 24 after two spans that cover
    the grid.
``test_the_standing_grid_is_placed_on_the_clock``
    ``coarse_grid_first_cell`` is 0 for the first pass over the grid and 24
    for the second.
``test_the_error_grid_is_the_error_the_controller_was_handed``
    ``regulation_error_coarse_grid()``, read at every fourth cell, equals the
    recorded errors exactly, with and without a setpoint table. Under a
    phase-loop offset that differs from cell to cell it equals them to
    ``rtol = 1e-15``, the rounding of the extra rotation.
``test_the_error_against_the_setpoint_leaves_the_table_out``
    Run under a phase-loop offset that rises from 0.3 to 1.1 rad over the 24
    cells. ``error_frame_rotation_coarse_grid()`` is ``exp(+i offset)`` of
    each cell; the error without the feedforward is the setpoint minus the
    voltage times that rotation; and the error with it differs by the table
    times the same rotation (``rtol = 1e-9``). A table left in the kick frame
    fails the last comparison.


``test_beam_loading_feedforward.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The reference-side feedforward used against beam loading. A loop that regulates
to a fixed setpoint spends its authority on the voltage ripple of each bunch
passage, and once it is clamped the anti-windup also stops the integral. Adding
the predicted beam-induced voltage to the setpoint, cell by cell, leaves the
loop only the remaining error. The compiled PI scan is called directly, except
for the last test on a lossless, tuned cavity (propagator exactly 1), so what is
tested is the control arithmetic, not the cavity.

``TestFeedforwardEntersTheReference``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The term is added to the setpoint. No beam; comparisons are exact.

``test_a_zero_feedforward_is_bit_neutral``
    A table of zeros gives the current of the run without a table.
``test_the_feedforward_shifts_the_error_by_its_own_value``
    A uniform table of 100 kV equals raising the setpoint by 100 kV.
``test_it_is_read_per_cell_and_not_once_per_span``
    Eight cells with a table that is non-zero from cell 4 on: the current of
    cells 0 to 3 is unchanged and that of cell 5 differs.

``TestFeedforwardMakesTheLoopBlindToTheBeam``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

96 cells with a bunch every 32 cells. The span starts with the cavity at its
setpoint, so the beam is the only source of error. The table is the
beam-sourced voltage recorded in a first run without one.

``test_feeding_the_beam_voltage_forward_is_exactly_a_beam_free_loop``
    The beam-sourced component cancels out of the error, so the current equals
    that of a run without beam, exactly. Without the table the current differs
    from the beam-free one by more than 1 mA.
``test_it_takes_the_loop_off_the_clamp``
    With a limit of 54.8 mA over a bias of 50 mA, the loop without a table is
    clamped on more than 90 % of the cells; with the table it is clamped on
    none and keeps a margin everywhere.
``test_only_the_ripple_belongs_in_the_table_on_a_real_ring``
    Runs the loop with both tables on a cavity that decays by 1/200 per cell,
    in periodic steady state under 60 bunches 32 cells apart. The beam lowers
    the voltage by 20 % on average, and the generator bias is matched to that
    loaded operating point. Fed only the ripple -- the beam voltage minus its
    mean -- the loop stays at the bias (``rtol = 1e-9``) and the mean voltage
    of the last period is the setpoint (9 decimal places). Fed the whole beam
    voltage, the mean settles below the setpoint by the mean beam voltage (6
    decimal places of their ratio): the bias already replaces it, and the
    table tells the loop not to.


``test_envelope_kernel.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TestEnvelopeKernelBitIdentity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The numba coarse-envelope kernel (``envelope_pi_scan``) must reproduce the
pure-Python coarse recursion bit-for-bit. Each test drives both paths with
identical inputs and asserts exact equality across the regimes the kernel must
cover, except where the klystron clamp fires. The compared snapshot covers the
whole coarse state: the two source-split component grids
(``antenna_voltage_gen_coarse_grid`` and ``antenna_voltage_beam_coarse_grid``)
alongside the composed antenna voltage, the generator-current grid and, when a controller is attached, its integral and delay line.

``test_no_beam_constant_current``
    Backfill-style segment: no beam, no controller.
``test_forward_constant_current``
    Forward segment with beam but a constant generator current.
``test_forward_pi_no_delay``
    Forward segment driving a PI controller with no loop delay.
``test_forward_pi_with_delay``
    PI controller with a two-sample loop delay (the delay line).
``test_forward_pi_saturating``
    PI controller hitting the klystron clamp, with the conditional
    anti-windup. Compared to ``SATURATED_RTOL = 1e-12`` instead of bit for
    bit: once the clamp fires, numba's and NumPy's complex ``abs`` may differ
    in the last digits.
``test_forward_pi_saturating_directional``
    The same case with ``anti_windup="directional"``, to the same tolerance.
``test_the_saturating_case_tells_the_schemes_apart``
    On that case the two anti-windup schemes give different integrals and
    currents in the kernel. Without this, the agreement above would also hold
    if both paths ignored the argument.
``test_saturating_segment_is_not_deferred_to_python``
    Counts the calls of the Python cell loop while the kernel path runs the
    saturating case: none. The result agrees with the reference to
    ``SATURATED_RTOL``, and at least one cell reaches the limit. A segment
    handed back to Python would give the right answer at the per-cell cost.
``test_forward_pi_one_sample_delay``
    PI controller with a one-sample loop delay, below the klystron clamp.
``test_detuned_pi``
    Non-zero detuning with an active PI controller.
``test_no_beam_carried_generator_current_off_bias``
    Backfill segment whose carried generator current is off the bias. The
    reference drives carried cell 0 from ``last_val_generator_current``
    but every later cell from the reset-bias grid; a kernel that held the
    carried value for all cells would diverge.
``test_split_components_with_frame_rotations``
    Both carried components plus non-unit frame rotations, as under a
    phase-loop offset: the generator and beam
    components carry distinct nonzero state and the per-passage
    rotations are away from unity (``exp(-0.37j)`` / ``exp(0.21j)``),
    so the kernel's composition
    ``V_beam + V_gen * generator_frame_rotation`` must reproduce the
    reference multiply bit-for-bit.
``test_split_components_pi_with_frame_rotations``
    The same configuration with an active PI controller: the regulation
    of the composed sum under non-unit rotations is bit-identical.
``test_multi_section_backfill_then_forward``
    A two-segment (backfill + forward) run is bit-identical.
``test_multi_section_carried_state_off_trivial``
    Two segments with off-bias / nonzero carried state, reproducing the
    live multi-section turn >= 1 condition end to end.
``test_multi_section_per_cell_backfill_rotations``
    The condition of a clocked phase loop: each of the 20 backfill cells
    carries its own generator and PI-error rotation (offsets
    ``linspace(0, 0.28, 20)`` rad), the forward span the passage's (``0.3``
    rad), under a PI with a two-sample loop delay. The kernel takes the
    rotations as per-cell arrays and the reference reads them cell by
    cell; the two must agree bit-for-bit. Non-vacuous: the regulated
    backfill generator current differs from a run with the passage's
    rotation on every backfill cell.

``TestUndrivenGeneratorComponentNeedsNoGate``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An undriven generator component -- no controller, zero bias, no carried
generator current and no carried generator-sourced voltage -- needs no special
case: it is identically zero, and ``0 * rotation`` and ``x + 0`` are exact in
IEEE double, so the sum is the beam component. These tests pin that on both
paths. The frame rotation is deliberately away from unity (``exp(-0.7j)``), so
the equality is not an artefact of a trivial rotation.

``test_the_feedback_has_no_generator_active_gate``
    No attribute ``_generator_active`` switches the component off, on either
    path.
``test_undriven_generator_component_is_exactly_zero``
    Zero drive propagated from a zero seed gives exact zeros -- the
    premise everything else rests on.
``test_undriven_sum_is_exactly_the_beam_component``
    The composed sum equals the beam component bit-for-bit although the
    rotation is not unity. Non-vacuous: the beam component itself is nonzero.
``test_undriven_paths_stay_bit_identical``
    Kernel and reference agree byte-for-byte on the undriven segment.

``TestControllerUpdateInterval``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The loop may sample slower than the cavity model steps. The coarse grid is
the cavity model's step -- 1.3 GHz on an RCS at one RF period per cell --
and no LLRF runs that fast, so ``controller_update_interval`` coarse cells
pass between controller updates and the command is held (zero order) over
the cells in between. The clock free-runs across spans rather than
re-phasing at each segment boundary.

``test_the_interval_is_a_constructor_knob``
    The feedback carries and reports it; the default is 1.
``test_a_non_positive_interval_is_refused``
    Zero or a negative count is not a sampling rate and raises
    ``ValueError``.
``test_interval_one_is_the_undecimated_loop``
    The default is bit-for-bit the every-cell loop it replaces, on both
    paths -- the pin that made this change safe to introduce.
``test_the_command_is_held_between_updates``
    The generator-current grid is piecewise constant in blocks of the
    interval. Non-vacuous: every block's held value differs from its
    neighbours', so the loop is regulating rather than frozen.
``test_the_cavity_still_steps_every_cell``
    Decimating the loop must not decimate the cavity: no antenna-voltage
    step in the segment is zero.
``test_the_controller_steps_once_per_interval``
    The control law itself is evaluated once per update, counted on a
    controller that records its own calls.
``test_the_two_paths_agree_when_decimated``
    Kernel and reference stay bit-identical with the hold in place.
``test_the_update_clock_runs_free_across_spans``
    Two six-cell spans at an interval of four update at global cells 0, 4
    and 8 -- local cell 2 of the second span. A clock that restarted per
    span would update six times in twelve cells rather than three.

``TestPerSegmentCoarseStep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All cells of a segment after the first use one step, the spacing of the first
two centres, so the propagator is evaluated once per segment. The first cell
uses the step across the segment boundary. The fixture is a 64-cell beam-free
segment whose centres are moved off the uniform grid by up to ``1e-13 t_rf``:
inside the uniformity tolerance, but enough for cell-by-cell steps to change
the voltage.

``test_the_grid_really_jitters``
    The premise: the differences between the centres are not all equal.
``test_every_cell_after_the_first_steps_by_the_bulk_step``
    The expected grid is built with the per-cell ``cavity_response``: the first
    centre plus the previous segment's residual of 0.2 ``t_rf``, then the bulk
    step for every cell. Kernel and reference path reproduce it bit for bit.
``test_a_non_uniform_segment_is_refused``
    One centre moved by 0.3 ``t_rf`` makes both paths raise ``AssertionError``
    (``not uniform``) instead of tracking the segment with a wrong step.

``TestDegenerateCoarseSteps``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First-cell seeding, coincident points and empty segments. The per-cell
reference loop (``_circuit_track_cells_python``) and its vectorised twin
(``_coarse_step_sizes``) share the first-cell special cases, and a degenerate
(coincident / zero-step) grid must make the kernel path defer to the reference
loop -- the only one that duplicates the previous cell into the coincident one.
The shared fixture is a four-centre no-beam grid whose third centre repeats the
second (optionally offset by a few ULPs).

``test_first_turn_single_cell_segment_uses_own_period_step``
    A one-cell first-ever segment has no next centre to take the step proxy
    from, so the loop falls back to this segment's own coarse step
    ``n * t_rf`` at ``omega_input``. The single centre is parked *off* the
    coarse period (``0.3 t_rf``) so the wrong choice -- its local time -- is
    distinguishable, and both the expected and the wrong voltage are
    computed and compared.
``test_single_cell_segment_vectorised_step_matches_the_reference``
    ``_coarse_step_sizes`` uses the same one-cell period proxy.
``test_coincident_points_warn_and_duplicate_the_cell``
    Two identical consecutive centres carry zero elapsed time, so the
    correct voltage there is the previous cell's, ``V(t + 0) = V(t)``. The
    cell must hold that value (not the zeros prefill), the generator current
    likewise, and the following cell must advance from the real carried
    voltage; a ``double taking of rf_centers value, duplicating`` warning is
    required and the whole grid must stay finite.
``test_few_ulp_negative_step_is_clamped_not_asserted``
    A step a few ULPs below zero (offset ``-1e-10 t_rf``) is floating-point
    noise, not an ordering violation: it is clamped to zero and handled as a
    coincident point instead of tripping the hard ordering assertion.
``test_degenerate_segment_defers_the_kernel_to_the_reference``
    ``_coarse_step_sizes`` reports the degenerate segment with ``None``, and
    ``_circuit_track_cells_kernel`` then runs the pure-Python loop -- whose
    duplicate-and-warn behaviour *and* result must appear bit-for-bit.
``test_empty_segment_is_a_no_op_on_the_kernel_path``
    ``start_index == end_index`` leaves both coarse grids untouched (checked
    against a sentinel-filled voltage grid).

``TestControllerAbstractionContract``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The compiled path must honour the ``GeneratorCurrentController`` *interface*,
not a concrete PI class. Driven by ``_ProportionalOnlyController``, a minimal
non-PI implementation with no compiled scan, over one 32-cell forward segment.

``test_non_pi_controller_runs_on_the_default_path``
    The default (kernel) path steps the controller once per cell and
    produces finite voltage and current, so the compiled path reads no
    attribute that only the PI has.
``test_non_pi_controller_matches_the_python_path``
    A controller without a compiled scan still reproduces the pure-Python
    reference exactly (``np.array_equal`` on both coarse grids).

``TestProportionalControllerKernel``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The P controller's own compiled scan against its reference path, over one
48-cell forward segment with beam and a three-sample delay.

``test_kernel_matches_the_reference_path``
    Byte-identical over update intervals 1 and 4, with and without
    detuning, while the clamp is idle; to ``SATURATED_RTOL`` with a limit
    tight enough that the clamp fires (checked non-vacuously), numba's and
    numpy's complex ``abs`` differing by an ULP there. The delay line
    handed back agrees too.
``test_runs_on_the_compiled_path``
    It supplies its own scan, so no span falls back to Python.

``TestCavityModelCarriesNoControlLaw``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The layering: ``envelope_kernel`` is the cavity, ``control_law_kernels``
closes the loop around it.

``test_the_cavity_model_module_holds_no_closed_loop``
    The cavity module offers ``propagate_envelope_cell`` and
    ``envelope_open_loop_scan`` and no closed-loop scan.
``test_the_cavity_model_takes_no_control_argument``
    No parameter of either names a gain, integral, delay, setpoint or
    output limit.
``test_an_empty_cell_leaves_an_empty_cavity_at_positive_zero``
    No beam and no drive keep every component at exactly ``+0.0``, also
    under a phase-loop step of more than a quarter turn: the beam drive
    is ``0 - 0.5 I_b`` as in the reference, since a bare ``-0.5 I_b``
    leaves a ``-0.0`` there.
``test_both_laws_reduce_to_the_open_loop_cavity_at_zero_gain``
    With zero gains the PI and P scans command the bias throughout and
    reproduce the open-loop cavity bit for bit: the check that both
    propagate the one shared cavity model.


``test_coarse_grid_coverage.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``reset_arrays`` sizes the three coarse antenna-voltage grids (the sum and its
generator- and beam-sourced components) for a new passage without initialising
them, because the backfill replay and the forward span together write every
cell. The tests check that on a tracked ring: two stations, two turns, constant
63 GeV, harmonic 2590. The grids are filled with NaN right after they are sized
and the remaining NaN are counted after each passage. The bunch lies inside the
profile window, so the forward span has a charged cell.

``TestEveryAntennaCellIsWrittenEachPassage``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_every_cell_is_written``
    No NaN is left after any of the four passages, on the kernel and the
    reference path, with and without a PI controller. At least one passage
    must have replayed a backfill span, and on every passage the beam-sourced
    voltage must step by more than ``1e-3`` of the design voltage on the
    forward span. A failure means that uninitialised memory can reach the
    voltage.
``test_the_harness_finds_cells_left_unwritten``
    Self-check: with the backfill replay skipped, at least every backfill cell
    of all three grids is reported as unwritten.


``test_station_readout_edge_cases.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Four behaviours of the station readout. Nothing here is about the cavity
physics: it is the boundary between a feedback and the station (or observable)
that consumes its correction.

``TestZeroParentVoltageGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A harmonic driven at ``V = 0`` must not poison the summed gap voltage with
``NaN``. The readout divides the raw correction by the parent station's
voltage.

``test_zero_voltage_gives_a_zero_correction_not_nan``
    With the parent reporting no voltage the correction is finite and
    exactly zero, although the fine-grid voltage is not.
``test_non_zero_voltage_still_divides``
    The guard must not disturb the ordinary path: the correction is the
    magnitude of the fine-grid voltage over the station voltage (``rtol =
    1e-14``). The bunch in the window makes it vary by more than ``1e-4``
    from bin to bin, so a constant correction fails.

``TestMultipleFeedbackGridWarning``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every feedback's per-bin corrections are applied on the **first** feedback's
grid, so a station carrying several feedbacks on differing profile grids has to
say so -- once, not every turn.

``test_same_grid_is_silent``
    Feedbacks sharing one profile need no warning.
``test_different_grid_warns_exactly_once``
    A differing grid is reported on the first turn only (driven five turns).
``test_single_feedback_is_silent``
    One feedback cannot disagree with itself.

``TestTotalVoltageGridResolution``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``InducedVoltageObservationCR.total_voltage`` includes the feedback correction,
so all three grids it can meet are pinned.

``test_no_feedback_uses_the_plain_rf_drive``
    Without a feedback the uncorrected gap voltage is recorded.
``test_same_grid_uses_the_feedback_values_directly``
    A shared grid needs no interpolation and emits no warning.
``test_different_grid_interpolates_and_warns_once``
    A differing grid is interpolated onto the wakefield's grid (checked on a
    straight line, so the assertion is about the grid and not about
    interpolation error) and reported exactly once over four turns.

``TestReadoutPhaseReference``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``phase_correction`` is taken relative to the phase of the station voltage,
one number: 0 for a positive voltage and pi for a negative one. The readout is
called again on a tracked feedback. The bunch lies inside the profile window
and its beam loading turns the fine-grid phase from bin to bin; both tests
require a spread of more than ``1e-3`` rad, so a readout that ignores the
envelope fails.

``test_a_negative_voltage_is_referenced_to_exactly_pi``
    With the parent reporting ``-V_design``, the correction is the fine-grid
    phase minus exactly ``np.pi``, with coarse grids of 2590 and of 150 000
    cells. An average of that many copies of pi can miss it by rounding.
``test_a_positive_voltage_is_referenced_to_zero``
    With the design voltage the correction is the fine-grid phase itself,
    exactly.


``test_closed_loop_stability.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TestClosedLoopRobinsonStability``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Closed-loop (Robinson-style) check that the *driven* feedback is stable
over many synchrotron periods, not merely that two induced-voltage models
agree. What it pins is that the cavity detuning **sign** still reaches the
coherent dipole: the nominal (stabilising) sign damps hard while the flipped
sign is left only marginally stable.

The loop is deliberately backed off (``LOOP_AUTHORITY = 5e-3``,
``N_DELAY = 25``) because at the PI tracking tests' tuning this test cannot
exist -- since the controller began stepping on every tracked coarse cell it
regulates so completely that both detuning signs damp identically and the
differential collapses from ``5.8e-3`` to ``7e-8`` per turn. Both knobs are
load-bearing: reverting either one fails the assertion. That delay is
``19.3 ns``, NOT a realistic LLRF latency; a realistic one is unreachable
until the controller gains a klystron current limit and a longer integral
time (see the module docstring).

``test_setup_spans_many_synchrotron_periods``
    Guards that the run is long enough for a dipole oscillation to develop.
``test_bunch_stays_captured_and_loop_is_driven``
    The bunch stays captured and the PI loop actually acts on the voltage.
``test_initial_dipole_is_excited`` / ``test_nominal_dipole_stays_bounded``
    An initial dipole is excited and, under the stabilising detuning sign, it
    damps below ``-3e-3`` per turn and net-decays.
``test_detuning_sign_changes_the_damping_rate``
    Flipping the detuning sign costs at least ``3e-3`` per turn of damping --
    the check is sensitive to loop stability, not vacuous. The test compares
    the two rates and does not ask that the flipped sign grows: that envelope
    beats with a ~``200``-turn period and net-decays over the ``400`` turns.


``test_generator_power_conservation.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Energy/power self-consistency of the generator drive and the beam-loading
compensation, and the energy balance of a ramped ring.

``TestBeamLoadingCompensationSustainsSetpoint``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The compensation ``I_gen = I_ff + I_beam / 2`` is a fixed point of the coarse
step, in the real cavity solver.

``test_compensation_is_a_fixed_point_for_all_detunings``
    With the compensation applied the voltage never leaves ``V_SET``, for
    every detuning swept and every beam phasor.
``test_forgetting_the_factor_two_breaks_the_fixed_point``
    In-test mutation proving the ``/ 2`` is load-bearing: the correct
    compensation holds ``V_SET`` (residual at floating noise) while the raw
    over-compensation drifts by many volts.

``TestGeneratorPowerBeamPowerBalance``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The incremental klystron forward power against the power the beam extracts. The
expected beam power is derived analytically from the phasors, not mirrored from
the implementation.

``test_balance_closes_to_one_on_resonance``
    Beam power uses the *physical* fundamental current ``I_beam / 2``, so
    ``P_beam = 0.5 Re[V conj(I_beam / 2)]`` and the ratio is 1 to machine
    precision for every beam phasor.
``test_raw_beam_current_gives_the_factor_two_shortfall``
    The discriminator: computing the beam power from the *raw* ``I_beam``
    halves the balance, so a mis-accounted single-sideband factor 2 would
    read 0.5 rather than 1. Both values are pinned.
``test_balance_with_detuning_carries_only_the_reactive_term``
    With detuning the delivered power gains a purely reactive correction
    ``delta Q_L Im[V conj(I_beam / 2)]``; the real-power normalization is
    unchanged, so detuning smuggles in no spurious factor.

``TestPowerCurrentRoundTrip``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``current_limit_from_power`` inverts ``generator_power`` in watts.

``test_power_to_current_to_power_is_identity``
    Power to current back to power returns the same watts.
``test_current_to_power_to_current_is_identity``
    Current to power back to current returns the same amps.

``TestGeneratorEnergyBalanceOnAMultiSectionRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What the generator delivers is stored in the cavity or given to the beam. Per
passage and per cavity, ``int (P_for - P_refl) dt = dU + E_beam``, with ``U =
|V|^2 / (2 omega (R/Q))`` taken from the last cell of the previous passage to
the last cell of this one, so over the backfill and the forward span. The beam
energy is taken from the wave the station kicks with, not from the envelope.
The balance closes only if the beam- and the generator-driven part of the
voltage ring at one frequency.

``test_balance_closes_on_every_passage``
    Five turns of the ring of ``ramped_ring.py`` on its linear ramp, with a PI
    loop: two sections with one beam, and four sections with two
    counter-rotating beams. On every passage but a station's first the balance
    closes to ``1e-5`` of the generator's net energy, and the beam takes more
    than 5 J per cavity, so the generator does feed it. At least four passages
    per station must have a backfill span.


``test_beam_voltage_vs_lab_frame_sum.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The applied beam-induced voltage on a multi-section ramp, compared with a sum
over all earlier deposits that uses nothing of the feedback but the recorded
bunch profiles.

``TestBeamVoltageMatchesLabFrameSum``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cavities are undriven, so the station applies the beam-induced voltage
alone. In the reference every deposit rings at the design RF of the ring segment
the beam is in, plus the constant detuning, so between two passages its phase
advances by ``sum_k omega_k T_k``. The segments come from the energy programme
(``DesignClock`` in ``ramped_ring.py``).

``test_curved_ramp``
    Five turns on a ramp whose energy gain per turn grows, for two sections
    with one beam and four sections with two counter-rotating beams, each on
    resonance and detuned by -2 kHz. The passage times agree with the design
    clock to ``rtol = 1e-12``, and on every passage of every station the
    largest voltage error is below ``1e-5`` of the reference's peak. The
    curvature makes a wrong frequency in one segment visible, which a linear
    ramp can hide.


``test_backend_equivalence_numba_vs_cuda.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Whole-feedback equivalence of the numba and CUDA backends. The modules under
``tests/unittests/core/backends`` pin the backends against each other kernel
by kernel; nothing else checks that a *cavity feedback in a tracking loop*
produces the same physics on the GPU. The cheapest end-to-end fixture in the
package -- the one-section RCS1-like ring of
``test_beam_loading_sign_vs_design_rf_phase.py``, shrunk to 2000
macroparticles and run five turns so the loop (profile -> beam current ->
cavity -> kick -> profile) closes several times -- is built and tracked twice
in one process from bit-identical initial coordinates: once on ``Numpy64Bit``
with the ``numba`` specials, once on ``Cupy64Bit`` with the ``cuda`` ones. The
entry backend is restored in ``tearDownClass``. Requires CuPy
(``@pytest.mark.cupy``, skipped otherwise).

Bit identity of the *results* is deliberately not asserted: the numba kick
evaluates BLonD's ``fast_sin`` Cody-Waite polynomial (< 2 ULP) while the CUDA
kick calls libdevice ``sin``, and the two histogram kernels accumulate in a
different order. ``TOLERANCE = 1e-11`` keeps roughly four orders of margin
over the worst measured value (``dE`` at ``1.6e-15``) while still failing hard
on any real divergence -- a sign error reads 2.0e0 and even a 1 ppm scale
error reads 1.0e-6. Swept in turns, the error is flat, i.e. float64 round-off
rather than accumulation.

Scope: three of the five compared arrays -- the beam current and both antenna
voltages -- are host ``numpy`` arrays even during the CUDA run, because the
mucol feedback's signal processing is host-only by design and there is no CUDA
feedback kernel to compare against. What is pinned is the closed loop
*through* the device: GPU tracking, the GPU histogram that builds
``profile.hist_y``, and the transfers between them.

``TestCavityFeedbackNumbaVsCudaEquivalence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_gpu_reproduces_the_cpu_feedback_and_beam``
    One subtest per recorded quantity (``dt``, ``dE``, the fine-grid beam
    current, the coarse antenna voltage and the beam-induced antenna
    voltage): each must agree between the backends to below ``TOLERANCE``.


Shared feedback-machinery tests
-------------------------------

The modules below live one directory *above* the accelerator packages::

    tests/unittests/physics/feedbacks/

They carry no accelerator in their name, but they unit-test exactly the
production modules this page is about -- ``cavity_feedback.py``,
``rf_center_grid.py``, ``rf_center_segment.py``, ``envelope_inputs_kernel.py``
and ``station_phase_loop.py`` under ``blond/physics/feedbacks/``. The mucol
package holds the physics and integration half of that feature; these hold the
unit half, and several invariants the mucol suites lean on (the ">= 2 centres
per segment" rule, the per-segment residual, the coarse-cell step sizing) are
pinned *only* here. Documenting them on this page, rather than only pointing
at them, is the honest split: a reader chasing a mucol failure needs both
halves.

Two things differ from the mucol package: there is no ``conftest.py`` at
this level, so these tests are **not** marked ``backend_mutation`` (the ones
that need a specific backend set it themselves), and they use ordinary
absolute imports instead of the package-relative ``stubs`` / ``support``
helpers.


``test_fine_grid_initialization.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The handoff from the coarse to the fine grid, compared with analytic
envelopes at the histogram bin centres.

``TestFineGridInitialization``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A 1 ns window of 100 bins, by default starting at 101 ns, on a hand-built grid
of 200 coarse centres 1 ns apart, the first at 0.5 ns (``omega = 2 pi 1e9``
rad/s, ``R/Q = 1``, ``Q_L = 100``, initial voltage 1 V, zero bias). The fine
solve is called directly, except in the last test.

Two time origins are in play. The seed is the *carried* state, timestamped at
the centre that would precede the forward span, one coarse step before its
first centre (``seed_time = -0.5`` ns here); this lets the first cell carry its
own charge, and free evolution counts from there. A drive written onto the
grid starts to act at the first centre, because the command held over the step
into the first cell is the carried one. A test that fails by exactly one
coarse step of decay points to a change of the seed time, not to a numerical
tolerance.

``test_decay_and_detuning_use_actual_sample_times``
    The undriven voltage at every bin centre is ``exp((-omega / (2 Q_L) + i
    delta_omega) (t - seed_time))``, for windows starting at 0.5, 1 and 101 ns,
    without detuning and with ``2e7`` rad/s. Tolerance ``1e-9`` for the
    second-order fine solver and ``1e-5`` for the first-order one.
``test_carried_seed_is_composed_in_the_forward_frame``
    With zero drive the carried generator component is all there is. For a
    generator frame rotation of 1 and of ``i`` the fine voltage is the
    rotation times the decay (``1e-9``). This is the only test of the module
    with both a non-zero seed and a rotation away from 1.
``test_current_changes_in_gap_use_applied_history``
    A rectangular generator pulse on cells 10 to 19, long before the window,
    into an empty cavity: the fine voltage is the analytic response to the
    pulse, decayed since its end (``1e-9``).
``test_gap_drive_respects_frame_limit_and_cavity_count``
    Commands of 0.1 A against a limit of 0.01 A, a frame rotation of ``i`` and
    three cavities, starting empty: the result is three times the response to
    a drive of ``0.01i`` from the first centre on (``1e-9``). The controller's
    update raises if it is called, so the reconstruction must not step the
    loop.
``test_window_translation_preserves_overlapping_samples``
    Two empty windows starting half a nanosecond apart agree on the 50 bins
    they share (``1e-9``).
``test_first_bin_has_half_bin_self_loading``
    Charge in the first bin of an empty cavity: the voltage at that bin's
    centre is the beam loading of half a bin, to ``1e-4`` relative, for both
    solver orders.
``test_span_coarse_voltages_never_enter_the_fine_solve``
    Setting all three coarse voltage grids of the span to ``1e9i`` leaves the
    fine voltage exactly unchanged. Two checks keep this from being vacuous:
    the fine voltage is not zero, and changing the carried seed changes it.
``test_localized_charge_has_no_early_kick_and_is_counted_once``
    Lossless cavity, charge in bin 0 or 50, both solver orders: zero before
    the charged bin, half the kick at its centre and the full kick after it
    (``rtol = 1e-14``).
``test_zero_exponent_has_finite_driven_limit``
    A lossless, tuned cavity with constant drive: the voltage is the seed
    plus a linear rise from the first centre (``1e-14``), where dividing by
    the zero exponent would give NaN.
``test_circuit_track_hands_off_at_the_physical_seed_time``
    The full ``circuit_track`` over the 200 cells, detuned by ``2e7`` rad/s,
    without a drive, with a carried voltage and one charge that lies in one
    fine bin and in the first coarse cell. The fine voltage must be the
    carried voltage, propagated from its own time to the bin centres, plus
    that one deposit (``1e-6`` relative). A seed read from the first coarse
    centre would contain the deposit already and count it twice; the test
    checks that the coarse voltage there does contain it.


``test_cavity_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The multi-harmonic-station support of the timing class, the coarse-cell step
sizing, the per-harmonic refusal of an RF-frequency offset, the profile the
feedback fills for itself, and attribute contracts (documented under `Mixin
host contract`_ and `Attribute visibility contracts`_). The grid builder and
the segment value class have modules of their own, below. The diagnostic
switches documented next are tested in
``tests/unittests/testing/test_cavity_feedback.py``. The full-tracking tests
use a tiny ring (harmonic 5, circumference 5 m, one station plus one
``DriftSimple``) at 63 GeV/c.

``TestProductionFeedbackHasNoDiagnosticSwitches``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/testing/test_cavity_feedback.py``, like the three classes
after it.) The switches ``debug``, ``validate_grid_each_turn`` and
``grid_only_no_correction`` are consumed only by tests, so they live on the
test variant
``blond.testing.cavity_feedback.DiagnosticIQCavityFeedbackCoarseGrid``
and not on ``IQCavityFeedbackCoarseGrid``. The module's helper ``_track``
tracks one or two turns of an undriven, beam-loading-free cavity
(``R_over_Q = 0``, zero generator bias) on a single-station ring, harmonic
5 and 5 m at 63 GeV/c. Its antenna voltage simply decays from
``initial_voltage``, which is enough to tell a real readout (relative
voltage correction ~6) from the neutral one (exactly 1 with zero phase).

``test_constructor_rejects_every_switch``
    Each switch is an unexpected keyword of the production class
    (``TypeError``, one subtest per switch).
``test_tracking_never_validates_the_grid``
    Two production turns never call ``_validate_grid``.
``test_tracking_records_no_grid_snapshot``
    None of the five inspection-only snapshots appears on a production
    instance.

``TestDiagnosticsDoNotDisableTheFeedback``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only ``grid_only_no_correction`` switches the physics off; asking for
diagnostics does not.

``test_default_applies_a_real_correction``
    With no switch set the variant's readout is not the neutral one.
``test_snapshots_still_apply_a_real_correction``
    ``debug=True`` records without writing the neutral readout.
``test_grid_validation_still_applies_a_real_correction``
    Same for ``validate_grid_each_turn=True``.
``test_observing_switches_leave_the_production_result_unchanged``
    Over two turns, the variant with ``debug`` and
    ``validate_grid_each_turn`` both on reproduces the production class
    bit-for-bit in the relative voltage correction, the phase correction
    and the coarse antenna voltage.
``test_grid_only_mode_applies_no_correction``
    ``grid_only_no_correction=True`` gives the neutral readout, yet the
    grid is still built (``rf_centers`` non-empty) -- which is the point
    of the mode.

``TestGridValidationSwitch``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``_validate_grid`` is wrapped and counted over two turns of the one-station
ring.

``test_validates_every_passage``
    ``validate_grid_each_turn=True`` validates once per passage: two calls.
``test_off_by_default``
    Without the switch: no call.

``TestGridSnapshotSwitch``
~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_debug_records_the_forward_slice``
    ``debug=True`` records ``current_slice_elements_forward``, and the
    slice holds the feedback's own station. The backfill snapshots need a
    ring whose station is not the first reference-altering element, so
    their values are checked by the multi-section fixture of
    ``test_rf_center_grid.py``, which builds the variant.
``test_off_by_default``
    Without the switch no snapshot appears, over two turns.

``TestConstructorHarmonicIndexValidation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``harmonic_index`` handling at feedback construction, mirroring the attach-time
rules of ``TestAttachCavityFeedbackIndexValidation`` (both entry points share
``_coerce_harmonic_index``): plain ``int``, ``np.integer`` and integral floats
are accepted silently; a fractional value is a hard error, because a harmonic
index is a list slot, not a physical quantity to be rounded.

``test_fractional_harmonic_index_raises``
    ``harmonic_index=1.5`` raises ``ValueError`` naming the value.
``test_integral_float_harmonic_index_is_accepted_silently``
    ``1.0`` is stored as the plain ``int`` ``1`` with no warning (checked
    under ``warnings.simplefilter("error")``).
``test_numpy_integer_harmonic_index_is_accepted``
    ``np.int64(1)`` indexes per-harmonic arrays fine but is not an
    ``int``; the coercion must not reject it.
``test_non_numeric_harmonic_index_raises``
    A string index raises ``TypeError``.

``TestMultiHarmonicParentResolution``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The RF-parameter accessors when the parent is a multi-harmonic station. A stub
parent carrying per-harmonic arrays is assigned directly
(``set_parent_rf_station`` accepts only the real station classes, and only the
``isinstance`` dispatch of ``_resolve_main_harmonic`` is under test), with
``harmonic_index = 1``.

``test_harmonic_indexes_the_per_harmonic_array``
    ``feedback.harmonic`` picks slot 1 out of ``[3.0, 7.0]``.
``test_resolve_main_harmonic_indexes_the_value``
    ``omega_rf`` goes through ``_resolve_main_harmonic`` and must pick the
    tracked harmonic out of the per-harmonic array.

``TestDegenerateMultiHarmonicMatchesSingleHarmonic``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The physics anchor of the multi-harmonic support. A two-harmonic station whose
second harmonic has zero voltage *is* a single-harmonic station, so a feedback
regulating slot 0 must reproduce the equivalent ``SingleHarmonicRFStation``
run. Both three-turn runs are built once in ``setUpClass`` and compared at
``rtol = 1e-12``.

``test_antenna_voltage_matches``
    The coarse antenna voltage agrees.
``test_corrections_match``
    Relative voltage correction and phase correction agree.
``test_applied_kick_matches``
    The kick the beam actually received agrees, in both ``dE`` and ``dt``.
``test_correction_is_real_not_neutral``
    Guards the anchor against passing vacuously with a switched-off
    feedback.

``TestNonMainHarmonicAttachment``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A feedback attached *only* at a non-zero slot must run end to end. Slot 0 stays
empty, so a ``cavity_feedback_list[0]`` hardcoded in
``MultiHarmonicRFStation`` would crash with ``'NoneType' object has no
attribute 'profile'``.

``test_runs_and_applies_a_real_correction``
    Two tracked turns produce a non-neutral readout.
``test_grid_frequency_is_harmonic_1_design_frequency``
    The grid must run on *this* feedback's harmonic: the stored
    ``_forward_segment_omega_design`` is a scalar (not the station's
    per-harmonic array, whose slot 0 is the main harmonic) and equals
    ``calc_omega_rf_design(...)[1]``.

``TestAttachSetsHarmonicIndexFromSlot``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The blessed convenience case of slot-authoritative attachment: a feedback
constructed with the DEFAULT ``harmonic_index`` (0) and attached at slot 1 must
have its index overwritten from the slot, run end to end, and read harmonic 1's
RF parameters -- no construct-time index bookkeeping is required of the user.

``test_attach_overwrites_the_constructor_index``
    After the attach the feedback's ``harmonic_index`` is 1.
``test_runs_and_applies_a_real_correction``
    Two tracked turns produce a non-neutral readout.
``test_reads_harmonic_1_rf_parameters``
    The stored ``_forward_segment_omega_design`` equals harmonic 1's
    design frequency, not the constructor default's (slot 0, the main
    harmonic).

``TestHarmonicSlotAgreementIsEnforcedAtRunStart``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A feedback's ``harmonic_index`` must equal its list slot.
``calc_gap_voltage_with_feedbacks`` applies each feedback's corrections at its
LIST index while the feedback computes them from the RF parameters at its OWN
``harmonic_index``, so a disagreement silently applies harmonic A's corrections
to harmonic B. ``attach_cavity_feedback`` SETS the feedback's index from the
slot (see ``TestAttachCavityFeedbackIndexValidation`` below), so a mismatch
cannot arise through the attach; the run-start guard is reached only by
tampering with ``cavity_feedback_list`` *after* the attach -- which is what
these tests set up, and what the attach path cannot see.

``test_feedback_harmonic_1_in_slot_0_raises``
    ``on_run_simulation`` raises ``ValueError`` naming ``harmonic_index=1``
    and ``slot 0``. The remedy must be followable: re-attaching an
    already-owned feedback trips the ownership assert, so the message points
    at ``Construct the feedback with harmonic_index=0`` and must *not*
    mention ``attach_cavity_feedback``.
``test_feedback_harmonic_0_in_slot_1_raises``
    The mirror case, naming ``harmonic_index=0`` and ``slot 1``.
``test_matching_slot_passes_the_guard``
    A correctly placed feedback passes ``_validate_multi_harmonic_slot``.
``test_feedback_missing_from_parent_list_raises``
    A parent whose ``cavity_feedback_list`` does not contain this feedback at
    all (an identity check) raises, naming ``cavity_feedback_list``.

``TestRfFrequencyOffsetRefusalIsPerHarmonic``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The feedback refuses a station RF-frequency offset, but only at its own
harmonic; an offset on another harmonic does not reach it. A feedback is
attached to harmonic 1 of a two-harmonic station and the refusal is called
directly. The refusal during a tracked run is covered by
``TestRfFrequencyOffsetIsRefused`` in ``test_pi_feedback_full_tracking.py``.

``test_offset_on_another_harmonic_is_not_refused``
    50 rad/s on harmonic 0 passes.
``test_offset_on_the_own_harmonic_is_refused``
    50 rad/s on harmonic 1 raises ``NotImplementedError`` naming
    ``delta_omega_rf``.

``TestCoarseCellStepSizing``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-cell step sizing of the coarse recursion, driven on hand-built grids with
``omega = 2 pi`` (so an RF period is 1 s and the centre times read directly).

``test_single_cell_first_turn_uses_own_coarse_step``
    The first centre ever tracked *and* the only centre of the segment: there
    is no next centre to diff against, so the step proxy falls back to the
    segment's own coarse step ``n * t_rf``. Checked against a two-centre
    reference grid whose spacing *is* one coarse step, and guarded as
    non-vacuous (the cell decayed away from the initial voltage).
``test_ulp_negative_first_step_is_clamped_and_duplicated``
    A first-cell step a few ULPs below zero is floating-point noise, not an
    ordering violation: it is clamped to zero and handled as a coincident
    point (with the ``double taking of rf_centers value`` warning) instead of
    tripping the hard assertion. A coincident *first* cell has no predecessor
    in the grid, so the state it duplicates is the value carried over the
    turn boundary, and tracking completes for the next cell.
``test_coincident_centers_warn_and_duplicate_previous``
    A duplicated ``rf_centers`` value carries zero elapsed time, so the
    correct voltage there is exactly the previous cell's. The cell is
    **duplicated** rather than left at the zeros prefill, which would
    restart the envelope from ``V = 0``, so the following cell advances from
    the carried voltage; pinned against ``_advance_coarse_voltage`` and
    against the pure drive term a restart from zero would give.
``test_coincident_last_cell_does_not_poison_the_next_turn``
    ``reset_arrays`` carries the last coarse cell into the next turn, so a
    coincident *last* cell must hold the real voltage and current, not the
    prefill, or the whole next turn starts from a dead cavity.
``test_backfill_cells_hold_the_last_commanded_current``
    ``reset_arrays(n_backfill_cells=...)`` seeds the backfill cells with the
    **last commanded** generator current, not the feedforward bias: the
    interval they replay has already elapsed, and the klystron ran through it
    at whatever the controller last issued. Every tracked configuration runs
    a matched bias at ``delta_omega_cavity_resonance = 0``, where held and
    bias coincide, so the fixture deliberately makes them differ. The cells
    past the backfill must be the bias.
``test_without_backfill_cells_the_grid_is_all_bias``
    The default (no backfill segments this turn) leaves the whole grid on the
    bias.
``test_vectorised_first_turn_step_matches_reference_path``
    ``_coarse_step_sizes``, the vectorised twin, reproduces the first-turn
    single-cell fallback step.
``test_degenerate_segment_defers_to_the_reference_path``
    A coincident (zero) step makes the vectorised sizing return ``None``, and
    the kernel path must fall back to the reference loop -- reproducing its
    warning and its result exactly (``assert_array_equal``), with a
    non-vacuity check that something was tracked.
``test_kernel_empty_span_is_a_no_op``
    ``start_index == end_index``: the kernel must return before sizing the
    empty span (proceeding would index a zero-length step array) and leave
    the grids untouched.

``TestFeedbackHistogramsItsOwnProfile``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The feedback fills its own profile before reading it. The check of where
profiles are placed on a two-beam ring exempts such a profile on the strength
of the attribute ``histograms_own_profile``, so the attribute and the behaviour
are both pinned.

``test_the_feedback_declares_it``
    ``histograms_own_profile`` is ``True``.
``test_the_demodulation_histograms_the_passing_beam_first``
    ``calculate_rf_beam_current_partial`` is stopped at its frame check, the
    step before the demodulation. By then the profile has been tracked exactly
    once, with the beam that was passed in.


``test_rf_center_grid.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Coarse-grid (``rf_centers``) construction for the timing class, in
``RFCenterGridMixin``: the grid geometry on tracked rings and the backfill walk
that reconstructs the elapsed interval. ``TestForwardWalkReverseIndexIsPrivate``
is described under `Attribute visibility contracts`_.

``TestIQCavityFeedbackCoarseGrid``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Grid geometry, end to end through a real ``Simulation``. Two sweeps are shared
by its tests: three phase shifts x six ``(n_rf_periods_per_coarse_grid, Q_L)``
settings, covering integer ``n`` of 1/2/3 and the sub-stepping cases
0.25/0.4/0.6, and a section-count sweep. Neither the grid geometry nor the
matched fixed point depends on the ``Q_L`` values. No RF-frequency
offset is switched on (the feedback refuses one), so the distance checks
compare against the design period.

``test_fractional_n_below_one_is_supported_without_warning``
    ``n`` in ``(0, 1)`` is the deliberate sub-stepping mode, so construction
    must not emit the ``coupling between loops`` warning.
``test_non_integer_n_above_one_still_warns``
    A non-integer number of *whole* RF periods (``n = 1.5``) de-aligns the
    coarse grid from the RF buckets and must warn.
``test_non_positive_n_is_rejected``
    ``n = 0`` raises ``ValueError`` (``must be > 0``).
``test_for_discontinuity_distances_single_section_no_acceleration``
    The full sweep on a static cycle: consecutive coarse centres are spaced
    by exactly one coarse step, and the turn-to-turn seam
    (``rf_centers[turn][0] - rf_centers[turn - 1][-1]``) is that same step to
    ``1e-7`` relative -- i.e. the grid has no discontinuity at the turn
    boundary. The harmonic is raised to ``max(5, 2 ceil(n))`` so the
    single-segment turn holds at least two coarse centres.
``test_matched_generator_envelope_invariant_acceleration``
    Physics extension of the same sweep: on resonance with the generator
    matched to the setpoint, ``V_ss = 2 (R/Q) Q_L I_g`` is the *exact* fixed
    point of the exact coarse step. The design-anchored
    generator-sourced component must hold ``V_ss`` (phase included) under
    acceleration (``rtol = 1e-9``), and the magnitude of the summed antenna
    voltage must hold it too.
``test_for_discontinuity_distances_single_section_acceleration``
    The discontinuity sweep again on an accelerating cycle, where the coarse
    step itself changes turn over turn.
``test_fine_sectioning_below_two_coarse_cells_raises``
    A walked interval shorter than two coarse cells must surface the
    ">= 2 centres" ``ValueError`` from segment construction rather than
    silently build a degenerate grid (a single-centre forward segment would
    disarm the counter-rotating coincidence guard). Ten sections at harmonic
    20 give two RF periods per section, so the turn-0 backfill before station
    0 spans one coarse centre; the message must name both remedies,
    ``reduce n_rf_periods_per_coarse_grid`` and ``fewer/longer sections``.
``test_get_slice_of_elements_this_section_cnst_cycle_fwrd``
    Static cycle, forward stream (1/4/20 sections): each feedback projects the
    beam from its own station to the next one. The projected time is one
    section (``t_rev / n``), the grid has ``harmonic / n`` cells, and the walk
    stops at the next station. For 4 and 20 sections the elements walked are
    also checked: three, without the station it stops at. For a single section
    the next station is the station itself one turn later, and only the time,
    the grid and the stop element are checked.
``test_get_slice_of_elements_this_section_cnst_cycle_reverse``
    The same for the reverse (counter-rotating) element order. Every section
    is kept at ``>= 5`` RF buckets because the turn-0 backfill spans only
    half a section and every segment must hold at least two centres.
``test_get_slice_of_elements_this_section_accelerating_cycle_cycle_reverse``
    The reverse-order slice under acceleration (1/2/4/10 sections), where the
    per-section reference energies advance mid-turn.
``test_get_slice_of_elements_this_section_accelerating_cycle_cycle_reverse_rf_centers``
    The same configuration (1/2/4/10/20 sections) checked on the produced
    ``rf_centers`` themselves rather than on the element slice.
``test_rf_centers_full_counterrotation_equality``
    Symmetric-ring invariant (2/4/10 sections): the grid a station builds for
    the co-rotating stream equals the one its mirror station builds for the
    counter-rotating stream, turn by turn.

``TestBackfillWalkGuards``
~~~~~~~~~~~~~~~~~~~~~~~~~~

Error and warning guards of the backfill reference walk. Driven directly on the
mixin with stub station/reference/element/beam objects, so no ``Simulation`` is
needed.

``test_skipped_turn_is_rejected``
    The station's turn counter must never be *behind* the turn the last
    forward projection was made in; a lower value means a turn was skipped
    and the walk cannot reconstruct it, so
    ``get_time_omega_array_backfill`` raises ``RuntimeError``
    (``was a turn skipped``).
``test_reference_overshoot_warns_about_inconsistency``
    When the walked reference lands *above* the beam's reference time the two
    clocks disagree (the walked elements do not reproduce the beam's
    reference clock), which must be flagged with an ``Inconsistency with references``
    warning rather than silently accepted -- while the walk still completes
    and records the overshot interval in ``_backfill_time_array`` and
    ``_backfill_segment_omega_design_list``.
``test_backfill_station_remap_follows_the_walk_direction``
    The element order and the per-station section remap must describe the
    *same* beam: with the carried state laid down by a counter-rotating beam
    and a co-rotating beam tracked now, every ``track_reference`` call must
    receive the carried flag, never the current beam's. Only a two-beam run
    can make the two disagree, and there the walk early-returns on coincident
    reference times, so no end-to-end test can reach it -- hence the direct
    pin on stubs here. This is the contract
    ``TestBackfillWalkDirectionConsistency`` in
    ``test_two_beam_counterrotating_feedback.py`` reasons about.
``test_single_sample_backfill_records_a_duration``
    A walk that records exactly one reference time must store the *duration*
    since the walk's start, as the multi-sample branch does. Storing the
    absolute reference time instead makes the segment length grow with the
    simulation clock, so the grid built from it spans the whole elapsed run
    rather than one inter-passage stretch (2.0 s, not 12.0 s, on the
    fixture).

``TestBackfillWalkRestoresForeignTurnCounter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_turn_counter_restored_when_track_reference_raises``
    The walk temporarily decrements the turn counter of a **foreign** RF
    station (one the feedback does not own) so that station applies the
    previous turn's schedule, then restores it. If ``track_reference`` raises
    in between, an unprotected restore would leave that station -- and every
    element tracked after it -- on a corrupted turn counter, turning a clean
    error into cascading mis-tracking. The test injects a raising
    ``track_reference`` and asserts the counter is back at its original value.

``TestPrecedingSegmentResidualFallback``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The live-scalar fall-through of ``_preceding_segment_residual`` is legal only
when there are no segments at all.

``test_hand_built_grid_without_segments_uses_live_scalar``
    Documented fall-back: hand-built grids (tests, direct ``circuit_track``
    callers) carry no segment list and use the live-scalar value, bit for
    bit.
``test_mid_segment_start_index_on_real_grid_trips``
    A ``start_index`` landing *inside* a segment means the caller sliced the
    grid at a non-segment boundary. Returning the live scalar there would
    hand back this turn's forward tail -- a plausible-but-wrong coarse step
    -- so it raises ``AssertionError`` naming ``start_index``.

``TestGenerateRfCentersDegenerateSegment``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_zero_centre_interval_warns_and_returns_empty``
    The first centre sits half an RF period into a segment, so a segment
    shorter than that contains no centre at all. ``_generate_rf_centers``
    warns with the turn/section context the ">= 2 centres" ``ValueError`` of
    the ``RFCenterSegment`` built right afterwards cannot know
    (``no rf centers in turn 4``), returns an empty array, and leaves the
    tiling carry-over residual untouched so the next segment continues from
    it.


``test_rf_center_segment.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``RFCenterSegment`` value class, the flat arrays derived from it, and the
frequency and time span the walks read out of it. ``rf_centers`` are
segment-**local** times, which is what makes all of this delicate.

``TestRFCenterSegment``
~~~~~~~~~~~~~~~~~~~~~~~

Field guards and derived arrays. The flat ``rf_centers`` /
``rf_centers_lengths`` are *derived* from the segment list, so length
consistency holds by construction and only needs a focused check here.

``test_rejects_non_positive_omega``
    ``omega <= 0`` raises (``omega must be > 0``).
``test_rejects_negative_duration``
    ``duration < 0`` raises (``duration must be >= 0``).
``test_rejects_multidimensional_centers``
    ``centers`` must be 1-D.
``test_rejects_residual_outside_duration``
    The residual is the leftover after the segment's last centre, so it must
    lie in ``[0, duration]``.
``test_rejects_empty_centers``
    An empty segment would carry the previous segment's residual through
    without adding its own duration to the bridging coarse step, so it cannot
    be constructed. The message names the offending duration (``1e-06``) and
    both remedies (``reduce n_rf_periods_per_coarse_grid``,
    ``fewer/longer sections``).
``test_rejects_single_center``
    A single-centre segment is as degenerate as an empty one: the coincidence
    guard's tolerance ``rf_centers[-1] - rf_centers[-2]`` would cross the
    segment boundary, so it raises too.
``test_len_matches_centers``
    ``len(segment)`` is the centre count.
``test_flat_arrays_derived_from_segments``
    ``rf_centers`` is the concatenation and ``rf_centers_lengths`` the
    per-segment lengths -- purely derived, so they cannot desync -- and
    ``_validate_grid`` passes.
``test_clear_segments_empties_derived_arrays``
    ``_clear_segments`` empties both derived arrays and leaves the grid valid.
``test_validate_grid_detects_direct_mutation``
    Corrupting ``rf_centers_lengths`` directly (bypassing ``_append_segment``)
    must trip ``_validate_grid`` with ``out of sync``.
``test_segments_no_overlap_in_absolute_time``
    Offsetting each segment's local centres by the cumulative durations of the
    segments before it, the absolute centre times are strictly increasing --
    even when the raw local values repeat across segments.

``TestSegmentBoundaryStep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The coarse step across a segment boundary is a **per-segment** quantity.
Because centres are segment-local, the step into the first cell of segment
``j`` is that cell's local time plus the *preceding* segment's residual.
``_track`` generates the whole per-turn grid before walking any of it, so the
live ``_residual_time_last_rf_centers_calculation`` scalar holds the
last-generated (forward) segment's residual by the time the loop reads it -- a
value from the *future* of the walk. The fixture builds a backfill + forward
grid whose three residuals (previous turn 0.30, backfill 0.40, forward 0.50
``t_rf``) deliberately all differ, and the comparisons are made in the loop's
own ``omega * delta_t`` units so no ULP is lost.

``test_segment_boundary_step_vectorised``
    Into the forward segment, ``_coarse_step_sizes`` uses the **backfill**
    segment's tail, not the forward segment's own live-scalar one.
``test_segment_boundary_step_reference_loop``
    The scalar reference loop does the same.
``test_turn_boundary_step_vectorised``
    Into the first segment of the turn the step crosses the turn boundary, so
    it must use the residual the *previous turn* ended on.
``test_turn_boundary_step_reference_loop``
    The reference loop agrees there too.
``test_scalar_and_vectorised_paths_agree``
    Both start indices, exact equality -- the kernel-vs-Python byte-identity
    pin depends on both paths deriving the boundary step the same way.
``test_per_turn_grid_span_lives_with_the_value_types``
    ``PerTurnGridSpan`` is the per-turn coarse-grid value type, so its
    ``__module__`` must be ``blond.physics.feedbacks.rf_center_segment`` and
    the (much larger) feedback module must merely re-export it.
``test_hand_built_grid_without_segments_keeps_live_scalar``
    Byte-compat guard for the direct-call tests: a grid built by hand, with
    no segments at all, must keep reading the live host scalar.

``TestGuardCellWidthInvariant``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The coincidence-guard tolerance ``rf_centers[-1] - rf_centers[-2]``. The
simultaneous-passage guard compares arrival times against half a forward
coarse-cell width taken from the last two flat entries, so both must lie inside
the forward segment for that difference to be a genuine cell width -- which the
">= 2 centres" invariant guarantees.

``test_single_center_forward_segment_is_unconstructible``
    Appending a single-centre forward segment after a 3-centre backfill one
    would give a tolerance of ``-2.3 t_rf``, so ``abs(arrival difference) <
    0.5 * width`` could never fire and the guard would be silently disarmed.
    It raises (``at least two``).
``test_forward_cell_width_is_forward_segment_spacing``
    With the invariant holding, the tolerance is strictly positive and equals
    the forward segment's own cell spacing -- even when that differs from the
    backfill segment's.

``TestBackfillSpanWalksSegments``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The per-passage walks read the segment records rather than parallel arrays.
``RFCenterSegment`` carries the frequency and the time span its centres were
generated over, so the backfill replay takes ``omega_k`` and ``T_seg,k`` from
the segments themselves. The backfill segments of a passage are
``_segments[:-1]``: the grid is cleared at the start of every passage, the
backfill generation appends exactly one segment per elapsed frequency span,
and the forward generation then appends exactly one more. The fixture holds
three backfill segments at different frequencies (the middle one at the
two-centre minimum) plus the forward one, with ``circuit_track`` recorded
instead of executed.

``test_replay_walks_backfill_segments_only``
    ``_replay_backfill_span`` makes exactly one no-beam pass per backfill
    segment, at that segment's own ``omega`` and over exactly its own
    centres; the forward segment is left to the real forward pass. Pinned as
    an exact list of ``(omega, start, end, no_beam)`` tuples.
``test_replay_is_a_no_op_without_backfill_centers``
    The gate: a passage that generated no backfill centre must not walk
    anything.

``TestGridIsConcatenatedOncePerGeneration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The flat grid is the concatenation of all segments' centres. Rebuilding it
after every appended segment costs quadratically in the number of segments, so
a batch is appended in one step. The rebuilds are counted.

``test_a_batch_is_concatenated_once_and_equals_single_appends``
    Appending three segments as a batch rebuilds the arrays once and gives the
    same centres and lengths as three single appends; ``_validate_grid``
    passes.
``test_the_backfill_generation_concatenates_once``
    ``calculate_rf_centers_for_backfill`` over three spans of 40 RF periods at
    different frequencies creates three segments with one rebuild.


``test_envelope_inputs_kernel.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The compiled function that turns one phase per coarse cell, such as the
phase-loop offset, into unit phasors. The kernel and the Python path of the coarse recursion are compared
bit for bit elsewhere, so this function must equal its NumPy expression
exactly.

``TestUnitPhasors``
~~~~~~~~~~~~~~~~~~~

``unit_phasors(phases, sign)`` returns ``exp(sign i phase)``.

``test_bit_identical_to_the_numpy_expression``
    Equal to ``np.exp(sign * 1j * phases)`` without tolerance for both signs,
    on 10 000 phases in ``[-pi, pi)``, 5000 positive and 5000 negative ones
    with magnitudes from ``1e-12`` to ``1e4``, and 50 each of ``0.0`` and
    ``-0.0``.
``test_a_zero_phase_is_exactly_one_with_a_positive_zero``
    With ``sign = -1`` both zeros give a real part of 1 and an imaginary part
    of ``+0.0``, so an unrotated run keeps the sign of its zeros.
``test_outputs_are_complex128_shaped_like_the_phases``
    Five phases give a ``complex128`` array of five entries.


``test_station_phase_loop.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for the station attribute ``phi_rf_loop`` and for
``StationPhaseLoop`` (``blond.physics.feedbacks.station_phase_loop``), the beam
phase loop attached to a cavity feedback. The feedback is replaced by a mock
with a free ``phase_loop`` slot, since the loop never calls it; the tracked
behaviour is in ``test_pi_feedback_full_tracking.py`` above.

``TestPhiRfLoopEntersTheStationPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_default_is_zero_and_bit_neutral``
    A new station has ``phi_rf_loop == 0.0``, and ``phi_rf`` equals
    ``phi_rf_design + delta_phi_rf`` exactly.
``test_the_station_does_not_carry_the_loop``
    The station has no ``phase_loop`` attribute: the loop belongs to the
    feedback that clocks it, and the station only holds the resulting offset.
``test_offset_adds_to_the_actual_phase``
    An offset of 0.1 rad moves ``phi_rf`` by that amount and leaves
    ``phi_rf_design`` unchanged.

``TestStationPhaseLoop``
~~~~~~~~~~~~~~~~~~~~~~~~

The loop's own arithmetic: passages are recorded through ``measure`` and the
output is read through ``offsets_for_n_coarse_cells``, with one controller
sample every four cells unless stated otherwise.

``test_attaches_to_its_feedback_once``
    Construction sets the feedback's ``phase_loop``; a second loop on the same
    feedback raises ``ValueError``.
``test_the_station_is_the_feedbacks_own``
    ``loop.station`` is the parent station of the feedback it is attached to.
``test_negative_latency_is_refused``
    ``n_delay < 0`` raises ``ValueError``.
``test_measure_records_the_passage``
    Time, cell, wrapped error and the applied offset land in the record.
``test_error_is_wrapped_into_the_principal_range``
    A centroid a full RF period plus 0.1 rad from the reference is a
    0.1 rad error; ``wrap_phase(pi + 0.1)`` is ``-pi + 0.1``.
``test_output_steps_on_samples_and_holds_between``
    Over cells 0-11 with one sample of latency, a measurement at cell 1 is
    too recent at samples 0 and 4 and sets the output to ``-gain`` times its
    error from sample 8 on. A run that starts between two samples holds the
    carried value.
``test_latency_counts_controller_samples``
    Two samples of latency are eight cells: a measurement qualifies from
    the first sample at least eight cells after it, whichever bunch left it.
``test_zero_latency_acts_from_the_next_sample``
    With ``n_delay = 0`` a measurement at cell 2 acts from sample 4 on.
``test_zero_latency_never_acts_at_its_own_cell``
    A measurement stamped on a sample cell (cell 4) acts from sample 8, not
    from 4. The offset at the bunch's cell is the one this bunch is kicked
    with, so acting there would kick it with its own measurement.
``test_any_bunch_is_a_passage``
    The record belongs to the loop, not to a bunch: a second passage
    supersedes the first at the next sample.
``test_record_arrays_are_time_ordered``
    ``as_arrays`` sorts by time also when appended out of order, and
    ``newest_at_or_before`` finds the newest old-enough cell.
``test_a_shared_record_keeps_each_loops_delay_on_its_own_clock``
    Two loops write to one record, both at cell 100 of their own feedback's
    clock. With a delay of three samples, one per cell here, each loop acts on
    its own measurement and not on the later one of the other loop. The record
    still lists both passages.

``TestGainSchedule``
~~~~~~~~~~~~~~~~~~~~

``GainSchedule``, a piecewise-constant gain table read on the cell clock: three
gains of eight cells each.

``test_each_entry_spans_its_own_run_of_cells``
    Cells 0, 7, 8, 15 and 16 read the entry that covers them.
``test_it_holds_its_ends``
    Before the table the first gain applies and after it the last one, unlike
    a feedforward table, which is zero outside.
``test_it_starts_where_it_is_told``
    With ``first_cell = 100`` the second entry starts at cell 108.
``test_an_empty_or_unspanned_table_is_refused``
    An empty table or zero cells per entry raises ``ValueError``.
``test_it_is_built_from_a_sequence_of_any_kind``
    A NumPy array is accepted and stored as a tuple of floats.

``TestScheduledGain``
~~~~~~~~~~~~~~~~~~~~~

The loop reading its proportional gain from a schedule, at zero latency.

``test_the_schedule_overrides_the_constant_gain``
    With a schedule attached the output follows its two entries over 16 cells;
    the constant gain passed as well has no effect.
``test_one_span_steps_the_gain_cell_by_cell``
    A run of 12 cells across three entries takes each entry's gain on the
    cells it covers. A loop that read the gain once per run would apply one
    value throughout, which is wrong for a backfill span.
``test_gain_at_reports_what_acts``
    ``gain_at`` returns the scheduled gain, while ``gain`` still returns the
    constant one.
``test_without_a_schedule_the_constant_gain_acts``
    ``gain_schedule`` is ``None``, and both ``gain_at`` and the output use the
    constant gain.

``TestOffsetProgramme``
~~~~~~~~~~~~~~~~~~~~~~~

A precomputed phase programme (a ``FeedforwardTable``) added to the loop's
output: 0.01, -0.02 and 0.03 rad, one entry per controller sample of four
cells.

``test_it_is_off_by_default``
    Without a programme the attribute is ``None`` and a loop that has measured
    nothing returns zeros.
``test_alone_it_is_the_output_sample_by_sample``
    At zero gain the output is the programme exactly, and zero after its end.
``test_it_is_read_on_samples_and_held_between``
    A run starting at cell 2 holds the carried 0.7 rad until cell 4 and
    follows the programme from there.
``test_it_adds_to_the_loops_own_output``
    With a gain and one measurement, the output minus that of the same loop
    without programme is the programme (``atol = 1e-16``).
``test_it_can_be_attached_later``
    Assigning ``offset_programme`` after construction takes effect.
``test_a_phase_is_real``
    A programme with an imaginary part raises ``ValueError``.

``TestIntegral``
~~~~~~~~~~~~~~~~

The optional integral term. A static RF phase offset moves the bunch's fixed
point by minus itself, so the sign that damps the oscillation is positive
feedback on a static error: the proportional term alone holds the bunch ``1 /
(1 - gain)`` times as far off. The integral adds the running sum of the errors
with the opposite sign.

``test_it_is_off_by_default``
    ``integral_gain`` is 0, the integral stays 0 after a measurement, and the
    output is the proportional one.
``test_each_passage_adds_its_error_times_the_integral_gain``
    Errors of 0.2 and -0.1 rad at an integral gain of 0.25 give sums of 0.05
    and 0.025 rad.
``test_it_enters_with_the_opposite_sign_to_the_proportional_term``
    Gains of 0.5 and 0.25 on an error of 0.2 rad give ``-0.1 + 0.05`` rad from
    the next sample on.
``test_it_obeys_the_latency``
    With two samples of latency each sample uses the sum as it stood after the
    measurement that acts, not the newest sum.
``test_a_schedule_is_read_at_the_passage``
    With an integral gain schedule each passage is weighted with the gain at
    its own cell; the constant integral gain has no effect.
``test_every_passage_leaves_its_sum_in_the_record``
    One recorded sum per passage. With errors of 0.2, 0 and -0.1 rad and an
    integral gain of 0.25 the record is 0.05, 0.05 and 0.025 rad; without an
    integral gain it is three zeros.
``test_the_proportional_term_alone_drags_a_static_error``
    The loop is closed over 400 passages on a model bunch that sits at ``error
    - offset``. At a gain of 0.3 a static error of 0.1 rad settles at ``0.1 /
    0.7`` rad (9 decimal places).
``test_the_integral_term_removes_the_static_error``
    With an integral gain of 0.05 the same error settles at 0 and the integral
    at 0.1 rad, both to 6 decimal places.


``test_beam_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^

The constructor options of ``BeamFeedbackBase`` and two of its guards. Both
guards answer the same question -- "does this RF station carry a cavity
feedback?" -- and neither may answer it with the main-harmonic-only accessor
``get_main_harmonic_cavity_feedback``: a cavity feedback may be attached to a
**non-main** harmonic of a ``MultiHarmonicRFStation``, in which case the
main-harmonic slot is ``None`` while a feedback is regulating. For the guards
a minimal concrete subclass supplies the two abstract per-turn hooks as no-ops
and the guards are called directly, so nothing is tracked.

``TestBeamFeedbackBase``
~~~~~~~~~~~~~~~~~~~~~~~~

The constructor, checked on the four machine-specific beam controls (LHC, PS,
PSB and SPS, one subtest each).

``test___init___forwards_section_index_and_name``
    ``section_index`` and ``name`` reach the base class.
``test___init___stores_documented_options``
    ``delay``, ``window_coefficient``, ``time_offset`` and ``sample_de`` are
    stored.
``test___init___rejects_unknown_kwargs``
    A misspelt option (``dealy``) raises ``TypeError`` instead of being
    ignored.

``TestCavitySumPhaseGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``cavity_sum_phase`` must not skip its own ``NotImplementedError``. Coupling
the phase loop to the cavity feedback is a deliberate non-goal -- the two must
not couple at all -- so the raise is the permanent contract whenever a station
carries any cavity feedback, not a stub awaiting an implementation. The message is
checked on every raise but the later-station scan case: it must say ``not
supported``, name both APIs involved (``I_BEAM_COARSE``,
``antenna_voltage_coarse_grid``) and point to ``StationPhaseLoop``.

``test_raises_for_feedback_on_a_non_main_harmonic``
    With the feedback on slot 1 the main-harmonic accessor returns ``None``,
    so a guard that asks only that accessor would let the phase loop run as
    if no cavity feedback existed at all.
``test_raises_for_feedback_on_the_main_harmonic``
    Slot 0 raises as well.
``test_raises_for_feedback_on_a_single_harmonic_station``
    So does a ``SingleHarmonicRFStation`` carrying a feedback.
``test_raises_when_only_a_later_station_carries_a_feedback``
    The scan must not stop at the first feedback-free station.
``test_silent_without_any_cavity_feedback``
    Subtests over a multi-harmonic and a single-harmonic
    station: the LHC and SPS beam controls call ``cavity_sum_phase``
    unconditionally every turn, and a station without a cavity feedback is a
    normal supported setup, so the call must return ``None`` quietly.

``TestMixedCavityFeedbackWarning``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``check_main_rf_stations_with_cavity_feedback`` warns only on genuine mixtures.
The helper filters the caught warnings down to the ``do not have a cavity
feedback model`` fragment.

``test_no_warning_when_no_station_has_a_feedback``
    All-bare is a uniform setup, not a mixture.
``test_no_warning_when_every_station_has_a_feedback``
    The second station's feedback sits on a *non-main* harmonic, which the
    main-harmonic-only accessor reports as "no feedback".
``test_no_warning_for_a_single_station_with_a_feedback``
    A single covered station is not a mixture either.
``test_warns_when_only_some_stations_have_a_feedback``
    A genuine mixture emits exactly one warning.


Mixin host contract
^^^^^^^^^^^^^^^^^^^

``TestMixinsDeclareTheirHost``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) Both
feedback mixins are pure moves out of ``IQCavityFeedbackCoarseGrid``: their
methods run on a host instance and read host state they do not define. The
dependency is real either way; these tests pin that it is *stated* rather than
left for the reader to reconstruct from the attribute accesses.

``test_every_method_annotates_self_as_the_host``
    Every method of ``RFCenterGridMixin`` and ``GeneratorRegulationMixin``
    annotates its ``self`` as ``IQCavityFeedbackCoarseGrid``, one subtest per
    mixin, so neither can drift from the other.
``test_host_is_not_imported_at_runtime``
    The annotation stays type-checking-only. The host inherits from these
    mixins, so a runtime import of it would be a cycle; the test asserts the
    module exposes no such name at runtime.


Neighbouring modules in the same directory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These sit beside the module sections above but test different code, so they
are only listed here:

``test_base.py``
    ``TestLocalFeedbackBase``: a parent that is not an RF station is refused
    (``test_error_throwing_on_non_conformant_parent_cavity``) and a station is
    stored (``test_set_partent_rf_station_working``).
    ``TestGlobalFeedbackBase``: the cavity list of a global feedback holds
    every station of the ring (``test_cavities_in_list``). The code is
    ``blond.physics.feedbacks.base``.
``test_helpers.py``
    Helpers of the LHC-side feedbacks. ``TestLowPass`` (``test_1``) compares
    the low-pass filter with a stored value; ``TestIQ`` checks the I/Q
    conversions against cosine and sine (``test_1``, ``test_2``) and as round
    trips (``test_3``, ``test_4``); ``TestACSSparseModel``
    (``test_acs_model_vs_euler_forward_no_beam``) compares the sparse-matrix
    cavity response with a forward-Euler loop. ``TestRFBeamCurrent``
    (``test_setup`` and four numbered tests) is skipped as a whole. (The mucol
    suite's own ``test_helpers.py`` under ``accelerators/mucol/`` is a
    different module.)
``test_cavity_feedback_requires.py``
    ``TestTimingClassRequires``
    (``test_timing_on_run_simulation_carries_own_requires``): the timing class
    overrides ``on_run_simulation`` without calling ``super()``, so the
    decorated base method is dead code and the override that actually runs
    must carry its own ``requires`` metadata
    (``["RFStationBaseClass", "BeamBaseClass"]``) or the init-ordering
    constraint would be silently dropped.

The remaining packages under ``accelerators/`` -- ``lhc/``, ``ps/``, ``psb/``
and ``sps/``, each a single ``test_beam_feedback.py`` holding
``TestLHCBeamFeedback``, ``TestPSBeamFeedback``, ``TestPSBBeamFeedback`` and
``TestSPSBeamFeedback`` -- are the *beam*-feedback (phase/radial loop) suites
of the other machines. They are collected by a run of the whole feedback tree
but are not part of the muon-collider cavity feedback and are not documented
here.


Guards tested outside the feedbacks tree
-----------------------------------------

Three modules outside ``tests/unittests/physics/feedbacks/`` carry tests the
cavity feedback depends on. Unlike the shared machinery above, these modules
are *not* about the feedback: they belong to the profile, resonator-solver
and RF-station suites and are dominated by tests with nothing to do with this
page. Only the feedback-driven classes and method groups are documented here,
each with its home path; the rest of those modules is deliberately out of
scope.


The profile-window-versus-span guard
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Shared infrastructure, not mucol code: ``ProfileBaseClass.profile_duration``
(the outer-edge span ``cut_right - cut_left``, exactly
``n_bins * hist_step``) and ``ProfileBaseClass.check_fits_in_span``, which
**raises** ``ValueError`` with a one-``hist_step`` tolerance. The mucol-side consumer --
the coarse-grid re-binning in ``rf_beam_current`` -- is covered on this page
under ``TestRfBeamCurrentDownsampling``.

``TestProfileWindowFitsInSpan``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/physics/test_profiles.py``) One check for every consumer
that has to place a profile window inside a time span it does not control, and
the span means the same thing for both consumers: the interval between two
consecutive passages of the consuming element. A re-binning consumer (the
feedback's coarse grid) folds the window onto a fixed grid covering that
interval, so a window longer than the span puts two parts of the beam on the
same cell and one replaces the other; a per-passage consumer
(``MultiPassResonatorSolver``) shifts its stored deposits by that interval, so
an over-long window overlaps the previous deposit and the same charge is
deposited twice. Both destroy charge, so the guard raises for both.

``test_window_duration``
    The window duration is ``cut_right - cut_left``.
``test_window_duration_is_n_bins_times_hist_step``
    The window is the **outer-edge** span: ``cut_left``/``cut_right`` sit
    half a bin outside the first/last centre, so the duration is
    ``n_bins * hist_step`` -- exactly one ``hist_step`` more than the
    first-to-last-centre distance.
``test_raises_when_window_longer_than_span``
    A window longer than the span raises, naming the span.
``test_accepts_window_shorter_than_span``
    The ordinary case is silent.
``test_accepts_window_equal_to_span``
    A window matching the span exactly is legal, not an overlap --
    ``MultiTurnWake`` builds exactly that geometry.
``test_tolerance_defaults_to_one_bin``
    A sub-bin overshoot is discretisation noise (the window is derived from
    bin centres, so an equality case can miss by a fraction of a bin through
    float arithmetic) and stays silent.
``test_raises_when_overshoot_exceeds_the_tolerance``
    Beyond the one-bin slack the guard fires.
``test_message_names_both_durations_and_the_consumer``
    The message carries both numbers and the consumer's name -- a
    per-passage consumer has no ``span_description`` meaningful to the user,
    so the name is what identifies it.
``test_zero_span_is_not_judged``
    ``span <= 0`` means the consumer has coincident passages (the two-beam
    meeting-azimuth case), which its own guard already reports; this check
    must not pile a second failure on top.
``test_sentinel_span_below_one_bin_is_not_judged``
    Callers that must satisfy a strictly-positive clock assertion on a first
    deposit advance the reference by ``eps``. That is orders of magnitude
    below one bin, resolves no passage at all, and must not be read as a span
    the window overshoots.
``test_span_just_above_the_tolerance_is_judged_again``
    The boundary of the previous escape: a span above one bin is a real span,
    so an over-long window must still be rejected. The escape hatch is not a
    blanket bypass.


``TestProfileCapturesWholeBeam``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/physics/test_profiles.py``) The profile's second
self-check, and the sibling of the span guard above: that one asks whether
the window fits the span it is re-binned onto, this one whether the window
holds the beam at all. ``beam._dt.histogram`` drops every particle outside
``[cut_left, cut_right]`` silently, and consumers then scale ``hist_y`` by
``hist_y_to_density_factor`` and ``beam.intensity`` -- both describing the
*whole* beam -- so missing charge surfaces as a quietly wrong induced
voltage rather than an error. ``ProfileBaseClass._warn_if_beam_not_captured``
therefore warns from ``_track``, where the window and the histogram are both
in hand, and so covers every consumer of a profile.

``test_no_warning_when_every_particle_is_inside``
    A window holding the whole beam is silent.
``test_warns_when_a_particle_is_outside``
    A particle beyond ``cut_right`` is reported, and the message carries
    the captured fraction.
``test_warns_when_a_particle_is_below_the_window``
    The check is two-sided; ``cut_left`` is guarded as well.
``test_warning_is_emitted_only_once_per_profile``
    Latched, not per passage -- the same reasoning as
    ``test_coincident_passage_warns_only_once_per_solver`` below. The
    condition is a property of the window, not of the turn, so ten tracked
    turns of one mistake give one message instead of burying it.
``test_check_runs_on_power_of_two_passages``
    The check needs the histogram sum on the host, so it runs on passages 1,
    2, 4, 8, ... only. A beam that leaves the window at passage 3 is reported
    at passage 4.
``test_a_second_profile_warns_independently``
    The latch is per instance, so a multi-section ring still reports every
    profile that is affected -- once each.
``test_empty_beam_does_not_warn``
    A beam with no particles leaves the density factor at ``0.0``, which is
    a captured fraction of zero by arithmetic while saying nothing about the
    window. It is not a window mistake and must stay silent.


The solver call site
^^^^^^^^^^^^^^^^^^^^^

Eleven methods of ``TestMultiPassResonatorSolver``
(``tests/unittests/physics/impedances/test_solvers.py``) cover the
per-passage consumer of the same guard; the class's other tests are the
ordinary solver suite and are out of scope here. The shared helpers build the
solver against a *real* ``StaticProfile`` (21 bins of 1e-10 s, so
``profile_duration = 2.1e-9`` s) -- on the mocked profile the shared
``setUp`` installs, the guard would itself be a mock and never run -- and
seed a past deposit exactly the way ``_update_potential_sources`` records
one, including the depositing beam's rotation tag.

``test_profile_wider_than_the_passage_interval_raises``
    Stored past profiles are shifted by ``delta_t`` every passage, so a
    profile covering more time than that overlaps the *same beam's* previous
    window and the same charge is summed twice into the induced voltage. It
    raises rather than warns: the false-positive sweep over
    ``tests/unittests/physics/`` found the widest genuine window/span ratio
    to be 0.075, with every larger ratio belonging to the deliberate boundary
    pins in this class.
``test_first_deposit_mid_ring_is_not_judged``
    The very first passage cannot overlap anything, so it is exempt: a
    once-per-turn wakefield placed mid-ring first sees the beam a fraction of
    a revolution in, while the window it is given legitimately spans a full
    turn.
``test_interleaved_two_beam_deposits_are_not_judged``
    A second beam's deposit is measured against *its own* passages. Two
    counter-rotating beams deposit alternately, so the gap between
    consecutive deposits is the arrival offset of the two beams, not either
    beam's passage interval; overlapping deposits there carry different
    beams' charge, which is the cross-wake the solver exists to model.
``test_previous_passage_time_picks_the_same_beam_deposit``
    The direction tag, not recency, selects the passage compared against:
    with both beams' deposits stored each direction resolves to its own most
    recent one, and a beam that has not deposited yet resolves to ``None`` so
    the guard can skip it.
``test_profile_shorter_than_the_passage_interval_stays_silent``
    The ordinary case -- a bunch far shorter than a passage.
``test_passage_equal_to_the_window_is_accepted``
    Pins the threshold to the bin: with the window defined as the outer-edge span, a ``delta_t``
    equal to it places the new deposit exactly after the previous one.
``test_coincident_passage_does_not_add_a_span_failure``
    ``allow_delta_t_zero=True`` already warns at construction that the kicks
    become order-dependent; a ``delta_t`` of zero must not additionally
    produce a span failure and break a case the user explicitly opted into.
``test_coincident_passage_warns_that_the_result_is_wrong``
    The construction-time warning fires for *every* use of the flag,
    including the legitimate single-beam ones, so it can only say that
    something may go wrong. A deposit that actually lands on top of an
    earlier one at the same reference time is the broken case, and it is
    broken unconditionally -- the earlier passage's kick was returned
    before this profile existed, and this passage takes the earlier
    deposit's full ``W(0)`` where the beam-loading theorem gives
    ``W(0) / 2``. A second, runtime ``UserWarning`` therefore says the
    result is wrong at the point that becomes true, and must name the
    defect (``W(0)``) rather than merely assert badness.
``test_ordinary_passage_does_not_warn_about_wrong_results``
    The flag alone does not make every passage suspect: with a positive
    ``delta_t`` the run stays silent.
``test_first_passage_does_not_warn_about_wrong_results``
    A degenerate clock with nothing deposited yet is not the broken case --
    there is no earlier kick to have missed anything -- so it must not raise
    a false alarm.
``test_coincident_passage_warns_only_once_per_solver``
    One-shot, not one per passage: a meeting-azimuth station is coincident
    on every turn for every beam, so a per-passage warning would bury the
    message and pay the warnings-filter machinery inside the tracking loop.

One further method of the same class has nothing to do with the span guard
but is the other place the feedback leans on this solver:

``test_calc_induced_voltage_past_deques_stay_parallel``
    Guards a fixed memory leak. ``_past_charge_per_macroparticle`` is one
    of eight parallel deques but was the only one never popped when
    decayed profiles were evicted, so it grew without bound over a long
    run. Results were never wrong -- ``appendleft`` keeps the front
    indices aligned with the surviving profiles, so only unreachable tail
    entries accumulated. Note the eight are parallel *between* passages,
    not during one: ``calc_induced_voltage`` appends the charge entry
    after ``_update_potential_sources`` has already appended the other
    seven and run the eviction, so at pop time the charge deque is
    legitimately one shorter.


Attach-time harmonic-slot validation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TestAttachCavityFeedbackIndexValidation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/physics/test_rf_station.py``) The attach-time half of the
slot agreement whose run-start half is
``TestHarmonicSlotAgreementIsEnforcedAtRunStart`` above. The station applies
each feedback's corrections at its LIST slot while a feedback computes them
from the RF parameters at its own ``harmonic_index``, so a disagreement is
silently wrong physics rather than a crash. The slot is authoritative:
attaching SETS the feedback's ``harmonic_index`` from the slot it is placed at,
silently overriding any constructor value, so the two cannot disagree through
this path. A slot that does not exist is rejected, and a fractional slot is a
hard error -- a harmonic index is a list slot, not a physical quantity to be
rounded. The fixture is a three-harmonic station and a mocked ``LocalFeedback``
that optionally declares a ``harmonic_index``; every rejection additionally
asserts that nothing was attached (``any_feedback_not_none`` is false).

``test_negative_harmonic_index_raises``
    ``-1`` passes the ``> n_rf - 1`` bound check and would write to the LAST
    slot, so it raises ``ValueError`` naming ``harmonic_index``.
``test_integral_float_harmonic_index_is_coerced``
    A float ``2.0`` is coerced to the plain ``int`` slot 2; as a list index it
    would fail with ``list indices must be integers or slices, not float``.
``test_fractional_harmonic_index_raises``
    ``1.5`` raises ``ValueError`` naming the value: there is nothing
    meaningful to round a fractional list slot to.
``test_numpy_integer_harmonic_index_is_accepted``
    ``np.int64`` is a perfectly good list index but not an ``int``, so the
    coercion must not reject it.
``test_non_numeric_harmonic_index_raises``
    A string index raises ``TypeError``.
``test_mismatched_feedback_harmonic_index_is_set_from_slot``
    A feedback declaring ``harmonic_index=1`` attached at slot 0 lands in
    slot 0 with its ``harmonic_index`` overwritten to 0 -- a mismatch
    cannot survive the attach.
``test_feedback_without_harmonic_index_still_attaches``
    Duck-typed feedbacks that never declare a harmonic attach, and do not
    have one grafted on.
``test_matching_feedback_harmonic_index_attaches``
    A matching pair attaches (and stays matched).
``test_list_path_sets_feedback_harmonic_index_from_position``
    The whole-list form of ``attach_cavity_feedback`` sets indexes too: a
    feedback declaring slot 2 placed at list position 1 is overwritten to
    slot 1.
``test_list_path_accepts_matching_feedback_harmonic_index``
    The matching whole-list form attaches.


Gapped profiles are refused
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TestCavityFeedbackSparseProfileIntegration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/physics/test_rf_station.py``) The feedback's fine grid is
one uniform window, while the time axis of a multi-bunch profile has gaps
between the filled buckets.

``test_a_gapped_profile_is_refused``
    Building the feedback on an ``EquidistantMultiProfile`` with a pattern of
    two filled and two empty buckets raises ``AssertionError`` (``require
    static profiles``). The criterion is the profile's class: anything but a
    ``StaticProfile`` is refused.


Attribute visibility contracts
------------------------------

Which attributes of the feedback classes are public, read-only or private is
pinned where a wrong access would corrupt a run silently, and some names are
pinned absent.

``TestCoarseGridAccessorsAreStatedPublic``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``)
    ``IQCavityFeedbackObservation`` needs the flat grid and the offset of the
    forward segment, so the feedback exposes ``rf_centers``,
    ``rf_centers_lengths`` and ``forward_offset`` as read-only properties. The
    storage stays private because the flat arrays are derived from
    ``_segments``, and a write would desync them. On a grid of 8 backfill and
    4 forward cells the first two return the stored arrays themselves
    (``test_rf_centers_returns_the_stored_array``,
    ``test_rf_centers_lengths_returns_the_stored_array``), and
    ``forward_offset`` is the grid length minus the last segment's, 8
    (``test_forward_offset_equals_the_open_coded_expression``), as a NumPy
    integer (``test_forward_offset_is_a_numpy_integer``). Before the first
    passage there is no segment and it raises ``IndexError``
    (``test_forward_offset_raises_before_the_grid_is_built``). Assigning any
    of the three raises ``AttributeError``
    (``test_accessor_rejects_assignment``).
``TestForwardWalkReverseIndexIsPrivate``
    (``tests/unittests/physics/feedbacks/test_rf_center_grid.py``) The index
    at which the counter-rotating backfill walk starts is written by the
    forward projection and read only by that walk. A write in between would
    start the walk at the wrong element. After a forward projection over a
    ring of three elements the walk has stopped at the third one, index 2 in
    ring order and 0 in the reversed order
    (``test_forward_walk_writes_the_private_reverse_index``), and no public
    attribute of that name exists (``test_public_reverse_index_name_is_gone``).
``test_len_coarse_max_is_readable_but_not_assignable``
    (``tests/unittests/handle_results/test_observables.py``) The recorder
    width is derived once in ``on_run_simulation`` and the buffers are
    allocated from it, so a later write would disagree with the arrays
    already in memory. It is private storage behind a read-only property.
``test_on_wakefield_init_stores_circumference_privately``
    (``tests/unittests/physics/impedances/test_solvers.py``)
    ``MultiPassResonatorSolver.circumference`` is derived late-init state
    with a single in-class reader, stored as ``_circumference``. It has no
    ``__init__`` default on purpose: the attribute exists only once the
    wakefield-init hook has run, so a hand-wired solver that never got
    that hook fails loudly instead of retuning against a silent ``None``.
``TestLoopDelayIsFixedAtConstruction``
    (``tests/.../mucol/test_generator_current_controller.py``, documented
    with its module above) ``GeneratorCurrentPIController.n_delay`` is read
    exactly once, inside ``__init__``, to size the delay-line buffer, so a
    later write would have no effect. The read-only property makes that
    mistake raise.
``TestVestigialPhaseOffsetsStayDeleted``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) The
    feedback tracks no phase offset under the names ``_phase_offset_frwrd``
    and ``_phase_offset_frwrd_next``. A new instance has neither
    (``test_phase_offset_frwrd_is_not_an_instance_attribute``,
    ``test_phase_offset_frwrd_next_is_not_an_instance_attribute``), and the
    module source does not contain them
    (``test_module_source_never_mentions_the_names``), which also catches a
    write outside the constructor.
``TestNoPhaseBetweenBeamAndGeneratorHistories``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) The beam-
    and the generator-driven voltage ring at the same frequency, so the
    feedback keeps no phase between them. Seven names of such a phase, of its
    bookkeeping and of a rotation into the kick frame are absent from an
    instance (``test_feedback_has_none_of_the_removed_names``) and from the
    module source (``test_module_source_never_mentions_the_removed_names``).


Support modules
---------------

These are imported by the test modules and are not collected as tests
themselves.

``stubs.py``
    Lightweight, deepcopy-able mock objects that expose only the few
    attributes the solvers read, so the cavity-response and multi-turn
    resonator solvers can run without a full ``Beam`` or ``Simulation``:
    ``StubReference`` (reference time/beta), ``StubBeam`` (intensity,
    particle type, rotation direction and the direction-signed charge
    ``signed_charge_with_direction()``) and ``StubRFStation`` (fixed design
    RF frequency and a no-op reference tracking).
``support.py``
    Numeric helpers shared across the test modules: ``rel_err`` (relative L2
    error ``||a - b|| / ||b||``) and ``lab_frame_voltage`` (projects the
    complex antenna-voltage envelope back to the real lab frame as
    ``-Im[V_ant exp(i omega_rf t)]``, the ``+pi/2`` demodulation convention
    of ``rf_beam_current``; it takes no convention argument).
``ramped_ring.py``
    A ramped muon ring with cavity feedbacks and its independent design
    clock, for ``test_beam_voltage_vs_lab_frame_sum.py`` and
    ``test_generator_power_conservation.py``. ``DesignClock`` computes the
    time of every station visit and the design RF of every ring segment from
    the energy programme alone. ``track_ramped_ring`` tracks one beam or two
    counter-rotating ones and returns a ``RampedRing`` with one ``Passage``
    record per station passage; ``lab_frame_beam_voltage`` sums all earlier
    deposits of such a record. The ring has a circumference of 5990 m and
    harmonic 25896 and ramps from 63 GeV by 14.76 GeV per turn.
``mucol_cav_fdbk.py``
    Not a ``pytest`` module: a standalone driver for the full muon-collider
    RCS cavity-feedback simulation. ``setup_and_run`` builds an RCS
    (``RCS1``/``RCS2``/``RCS4``) ring with per-station profiles and either the
    convolution wake (``MTW=True``) or the I/Q feedback, derives the cavity
    parameters (``Q_L``, generator current ``I_g``, detuning ``delta_omega_cavity_resonance``)
    from the working point, optionally matches the beam with the
    ``SemiEmpiricMatcher`` (``match_beam``) and runs the cycle. Run directly,
    it compares the wake and feedback runs interactively (plots from
    ``plotting.py``). The single-turn fine-grid versus resonator benchmark is in
    ``TestFineGridResonatorBenchmark``.
``plotting.py``
    Interactive/diagnostic plotting helpers for the driver's observations:
    ``plot_results`` (bunch statistics of the MTW vs feedback runs),
    ``plot_ind_volt_cav_fdbk_voltage`` (induced voltage against the
    cavity-feedback voltage per station) and
    ``plot_generator_power_and_voltage`` (klystron power and antenna-voltage
    swing of a PI-feedback run) and ``plot_antenna_voltage`` (coarse-grid
    antenna-voltage evolution of a feedback instance). Not a test module.
``conftest.py``
    Loaded automatically by ``pytest``; it pins the backend for the whole
    package. The mucol suites are written against the import-time default
    (``Numpy64Bit`` with the ``python`` specials) -- the feedback signal
    processing is host-only by design and the tests build profile arrays
    with plain NumPy -- but in a full-suite session the global backend can
    arrive in any state, so every test re-pins it first. The pin is
    applied from ``pytest_runtest_setup`` because it has to land *before*
    ``setUpClass``, where several suites build their profiles, beams and
    simulations; the autouse fixture only re-applies it per test (a
    fixture alone would run too late). Setting ``BLOND_BACKEND_MODE=cuda``
    pins to the GPU backend instead, which is how the package's
    CuPy-safety is validated. Pinning without restoring is itself a
    backend mutation, so the same file marks every test in the package
    ``backend_mutation`` (see the warning under `Running the tests`_).
``__init__.py``
    Marks the directory as a package so the test modules can use the
    package-relative imports of ``stubs`` and ``support``.


Data and assets
---------------

``accelerators/mucol/fdbk_testing/init_distr_convol_RCS1_n_stations_1.npz``
    Cached matched initial beam distribution (``dt``/``dE`` arrays) for the
    single-station RCS1 setup, loaded by ``mucol_cav_fdbk.setup_and_run`` (via
    ``load_beam_coordinates_from_file``) to skip the expensive beam matching.
    The directory lies next to ``mucol_cav_fdbk.py``, whatever the working
    directory of the run, and is not tracked by git. A run with ``MTW=True``
    creates the file if it is missing and rewrites it with
    ``force_rematch=True``; a run with ``MTW=False`` only reads it, so on a
    fresh checkout run ``setup_and_run(..., MTW=True)`` first.
``energy_kick_over_time.png``
    Not written by default. The opt-in debug plot in
    ``test_energy_gain_ind_voltage_vs_nondriven_feedback.py``
    (``_plot_energy_kick``, the applied energy kick versus arrival time for
    the wake and feedback paths) only calls ``plt.show()``; its
    ``plt.savefig`` under this name is commented out next to a note on how to
    re-enable it. Nothing in the suite writes files to the source tree.


Running the tests
-----------------

From the ``BLonD`` project root, run the whole suite with ``pytest``:

.. code-block:: bash

   pytest tests/unittests/physics/feedbacks/accelerators/mucol/

or a single module / test, for example:

.. code-block:: bash

   pytest tests/unittests/physics/feedbacks/accelerators/mucol/test_helpers.py
   pytest "tests/unittests/physics/feedbacks/accelerators/mucol/test_mucol_cav_fdbk.py::TestFineGridResonatorBenchmark"

To include the shared machinery of `Shared feedback-machinery tests`_, run
the whole feedback tree instead -- which also picks up the other
accelerators' beam-feedback tests:

.. code-block:: bash

   pytest tests/unittests/physics/feedbacks/

.. warning::

   The mucol package's ``conftest.py`` marks **every** test *of that
   package* ``backend_mutation`` (it re-pins the global backend without
   restoring it). A run filtered with the repo's standard
   ``-m "not backend_mutation"`` therefore deselects the whole mucol
   suite and reports zero tests -- silently, with no error. Drop it, or
   select the suite explicitly with ``-m "backend_mutation"``, when you
   mean to run these tests. The marker is applied per collected item and
   only for items under the mucol directory, so the shared modules one
   level up are *not* marked and survive that filter; a few of them carry
   the marker individually, on their own decorator.

By default the pin is the import-time host backend (``Numpy64Bit`` with
the ``python`` specials), which is what these suites are written and
validated against. Setting ``BLOND_BACKEND_MODE=cuda`` pins to the GPU
backend instead -- that is how the package's CuPy safety is validated;
any other value keeps the host pin.

The debug plots are opt-in via the ``DEBUG_PLOT`` module constant (and
``PLOT_DIAGNOSTICS`` in ``test_generator_current_pi_feedback.py``); both default
to off in every module, so nothing opens in a headless/CI run.
