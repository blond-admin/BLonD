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
invariants the mucol suites rely on and nothing else does. Three further
classes that the feedback depends on live with the subsystems they belong to
(profiles, resonator solvers, RF stations); they are documented under
`Guards tested outside the feedbacks tree`_ with their home paths.

The concepts these tests exercise -- the coarse and fine grids, the
demodulation frame, backfill versus reverse traversal, the kick frame and
the multi-section registration phase -- are defined in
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
    tracked, the cavity is instead held at its operating point -- chosen
    while a cold cavity still tripped the coarse-grid beam-kick check,
    removed on 2026-09-11 --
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
    the *retuning* form, ``retune_to_rf=True``, with ``delta_f`` a pure
    frequency offset in Hz on top of the design frequency: no ``delta_f`` at
    all for a plain ramp, ``delta_f = delta_omega_rf / (2 pi)`` when the
    station carries an RF-frequency offset. The two arguments are
    orthogonal: ``retune_to_rf`` alone decides whether the resonator
    follows the RF, and no spelling of ``delta_f`` switches it on. The
    fixed-frequency form, ``retune_to_rf=False``, is the higher-order-mode
    wake of ``TestFixedFrequencyWakeWithSubsteppedFrame``; it also accepts
    a ``delta_f``, which offsets the constructed centre frequency once.

Accumulated phase under acceleration
    When the beam accelerates, the RF frequency slips turn to turn, so the
    carried cavity wake winds up the *accumulated* phase
    :math:`\theta(t) = \int \omega(t)\,dt` rather than a fixed
    :math:`\omega_0 t`. The phase-under-acceleration tests check exactly this.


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
RCS1 four-station parameters on a mocked ``StaticProfile``. The step-size and
beam-kick tripwire tests that used to live here were deleted with the
forward-Euler validity guard on 2026-09-11.

``test_circuit_track_applies_delta_omega_phase_shift``
    Drives ``circuit_track`` with zero generator/beam current and a constant
    step grid, and checks the antenna voltage evolves purely by the per-step
    exact multiplier ``exp(-0.5 omega dt / Q_L + 1j delta_omega dt)``.

``TestFineGridResonatorBenchmark``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarks the single-turn (fine-grid) beam-loading response, with the
generator current zeroed, against an independent ``Resonators`` induced-voltage
model (``SingleTurnResonatorConvolutionSolver``) on a real Gaussian-plus-noise
``mu_plus`` beam. Agreement is checked on shape (correlation > 0.999),
amplitude scale (~1) and waveform (NRMSE < 1 %).

``test_fine_grid_matches_resonator_on_resonance``
    On resonance (``delta_omega = 0``).
``test_fine_grid_matches_resonator_positive_detuning``
    Positive detuning (``delta_omega = 5e6``); the phase shift matches a
    detuned resonator.
``test_fine_grid_matches_resonator_negative_detuning``
    Negative detuning (``delta_omega = -2e7``).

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
``test_fill_seed_uses_the_design_clock_under_an_rf_offset``
    The seed is the **design-clock** fixed point
    ``V* = -(R/Q) omega_design I_gen / lambda(omega_design)``, not the
    one at the actual RF frequency: the coarse recursion drives every
    step at ``calc_omega_rf_design``, so evaluating the fill at
    ``omega_design + delta_omega_rf`` misses the fixed point by
    ``O(delta_omega_rf / omega)`` and reintroduces the injection
    transient the pre-fill exists to remove. A detuning
    (``delta_omega = 3e5``) is what makes the seed frequency-dependent at
    all -- on resonance ``V_ss = 2 (R/Q) Q_L I_g`` carries no ``omega``.
    With a one-permille offset programmed on the station (and a guard
    that the two clocks really disagree), 300 no-beam coarse steps must
    leave the voltage at the seed to ``1e-9`` relative.

``TestExactCoarsePropagator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The coarse-grid step is the exact exponential propagator. Over one step the
per-cavity envelope obeys ``dV/dt = lambda V + s`` with the source ``s`` held
constant, so ``V_{n+1} = e^L V_n + s dt (e^L - 1)/L`` with ``L = lambda dt``
(the derivation, and why the retired forward-Euler step was only its
first-order truncation, is in the Notes of
``IQCavityFeedbackCoarseGrid._advance_coarse_voltage``). The expected values
are spelled out by hand with ``np.exp``, on steps large enough that a
first-order truncation would be off by percent rather than by ULPs.

``test_default_reference_step_is_the_closed_form``
    One ``_advance_coarse_voltage`` step of a default-constructed feedback
    (``Q_L = 20``, ``delta_omega dt = 0.3``) equals
    ``e^L V + s dt (e^L - 1)/L`` to ``rtol = 1e-13``.
``test_default_kernel_and_reference_paths_advance_the_closed_form``
    Five cells of a hand-seeded single segment (``Q_L = 50``,
    ``delta_omega dt = 0.2``, a carried generator current on cell 0 and the
    bias afterwards, beam on cells 1-4) follow the exact recursion to
    ``rtol = 1e-12`` for both source components and their sum, on the numba
    kernel and on the Python reference path alike (one subtest each).
``test_pure_detuning_preserves_magnitude``
    Under pure detuning (``delta_omega dt = 0.5``, no decay, no drive) the
    exact step is a rotation by 0.5 rad with ``|V|`` preserved; the retired
    forward-Euler step grew ``|V|`` by ``sqrt(1.25)`` there.
``test_solver_switch_is_rejected``
    Passing the retired coarse-solver switch keyword (``True`` or ``False``)
    to the constructor raises ``TypeError``.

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
    and produces a fine-grid antenna voltage. Until 2026-09-12 it raised.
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
abstract controller interface, the saturating PI control law, the
construction-time fixing of the loop delay and the frame the PI error is handed
over in. The controller is pure signal processing, so all but the last of these
drive it with plain numbers -- no cavity, profile or ``Simulation``.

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
once from the constructor value, so a post-construction write used to be
silently ignored: a user retuning the loop delay got neither a delay change nor
a complaint.

``test_n_delay_reads_back_the_constructor_value``
    The documented read surface is unchanged, for ``n_delay`` 0, 1 and 7.
``test_n_delay_is_a_property_over_private_storage``
    The value lives on ``_n_delay``; ``n_delay`` is a ``property``.
``test_assigning_n_delay_raises``
    A post-construction retune raises ``AttributeError`` instead of being
    dropped.
``test_delay_line_length_tracks_the_constructor_value``
    The delay line holds ``n_delay + 1`` errors, from the constructor value.
``test_int_coercion_still_applies``
    A float loop delay is still coerced to ``int``.

``TestDelayLineStateHandoff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The delay line is a circular buffer, and must behave exactly like the deque it
replaced. The representation is a performance decision: the controller hands
its delay line to the compiled envelope scan once per tracked span, and a deque
has to be rebuilt element by element in Python on the way back -- O(``n_delay``)
per span. That is invisible at the 2-sample delay of a fast trim loop and
dominates once a physically slow LLRF pushes the delay to ~1300 samples
(measured 12.9 ms per turn against 0.10 ms, a 132x difference). These tests pin
the observable behaviour the refactor must not change.

``test_matches_the_deque_law_bit_for_bit``
    Buffer and deque agree exactly -- ``assertEqual``, not a tolerance --
    over ``n_delay`` 0, 1, 2, 5, 20 and 137, limited and unlimited.
``test_scan_state_round_trip_is_lossless``
    Marshalling to the kernel and absorbing the result back leaves the delay
    line and the integral unchanged.
``test_scan_state_hands_out_a_copy``
    The buffer handed to the kernel is a copy, not the live state, so
    scribbling over the handed-out buffer must not reach the controller.
    The contract was motivated by the (since removed) saturation fallback,
    under which a kernel result could be thrown away and the span re-run on
    the reference path; a copy is still the right contract without it.
``test_delay_line_reports_oldest_first``
    The deque view keeps oldest-to-newest order across a buffer wrap.

``TestPIErrorFrame``
~~~~~~~~~~~~~~~~~~~~

The error must reach the controller in the frame the generator current acts in.
The composed coarse voltage is ``V = V_beam + V_gen exp(-i (delta_phi_rf +
gap))`` and the error is read out in the kick frame, ``e_kick = V_set - V
exp(+i gap)``; the controller's output is a generator current driving ``V_gen``
in the design frame, so ``d(V_kick) / d(I_gen)`` carries ``exp(-i
delta_phi_rf)``. Handing ``e_kick`` over unrotated would multiply the open-loop
gain by that rotation, which grows without bound while an RF-frequency offset
is applied. This is the one class in the module that builds a feedback -- with
a recording stub controller -- rather than driving the controller alone.

``test_error_is_rotated_into_the_generator_frame``
    With ``delta_phi_rf = 0.9``, a unit antenna voltage, a zero setpoint and
    no gap, the recorded error is exactly ``-exp(+i delta_phi_rf)``.
``test_no_offset_leaves_the_error_untouched``
    Without an RF-frequency offset the rotation is exactly unity, so the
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
the backfill span, the zero-intensity phase neutrality, the design-locked
drive walk-off under an RF-frequency offset, the per-station phase-loop
step (beam-induced field kept in place, generator walk-off, closed-loop
damping) and the numba-kernel bit identity are guarded end to end here as
well.
Setting the ``PI_TRACKING_PRINT_PINS`` environment variable prints the
recorded trajectories instead (used to regenerate the pins); while the pins
are unrecorded (``None``) the pin tests skip.

``TestDrivenSteadyStateFastRamp``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free cavity holds its steady state on the fast ramp. With the
matched generator bias and no beam the coarse recursion has the exact fixed
point ``V_ss = 2 (R/Q) Q_L I_gen = V_design``, independent of the RF frequency
and of the step size, so an on-resonance constant-drive cavity
(``use_controller=False``, zero intensity) must sit at ``V_ss`` however fast
the ramp moves and however many stations the ring has. Multi-section used to
rotate the carried antenna-voltage *state* by the per-turn grid-vs-carrier
registration phase (per passage ``dPsi = sum_k (omega_prev - omega_k)
T_seg,k``, with ``omega_prev`` the previous passage's forward-segment design
frequency), which also hit the generator-driven field and dragged ``|V_ant|``
off ``V_ss`` by ~0.6 % per turn; the phase is now carried on the
demodulation/readout carrier, leaving the driven steady state exact. Each test
gates the end-of-turn ``|V_ant|`` at ``1e-8`` relative over five fast-ramp
turns -- far above the ~2e-12 single-section floor and far below the ~3e-2 the
state rotation produced.

``test_single_section_holds_steady_state``
    Control: one station holds ``V_ss`` on the fast ramp (the ~2e-12
    floor, asserted at the shared ``1e-8`` gate).
``test_multi_section_holds_steady_state``
    Two stations must hold it too -- the regression under test.
``test_four_sections_hold_steady_state``
    Four stations: three backfill segments per passage.

``TestReflectedPowerIsTotalOnEveryCell``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free, on-resonance cavity with the matched bias reflects its
whole forward power on every coarse cell of every passage, backfill span
included: ``reflected_power() / generator_power()`` is gated at ``1e-8``
from ``1`` over three fast-ramp turns (``TestReflectedPower`` in
``test_generator_current_pi_feedback.py`` pins that limit on single
samples). The grid composes the generator component with each cell's own
rotation, so the default readout must subtract the generator current with
the same one; with the passage's rotation on a backfill cell the ratio
becomes ``|2 exp(i delta) - 1|^2 ~ 1 + 2 delta^2``, ``delta`` being the phase
still to accumulate there. Measured with the passage's rotation as the
default: 1.038 to 1.039 on two sections and 1.084 to 1.089 on four, on the
first backfill cell of every station's second and later passages; with the
per-cell default the ratio is within 2.2e-15 of 1 on every cell. The
forward span must pass under both readouts, and each ramped test requires
the readout with the passage's rotation passed explicitly to deviate by
more than ``1e-3`` somewhere on the backfill span, so a pass is not
vacuous.

``test_two_sections_fast_ramp``
    Two sections: the backfill span is half of every passage.
``test_four_sections_fast_ramp``
    Four sections: three backfill segments per passage.
``test_constant_energy_control_four_sections``
    Control: without a ramp every rotation is exactly unity, so the
    passage's rotation must pass the ``1e-8`` gate on the backfill cells
    too; a failure of the ramped cases then comes from the ramp.

``TestTrackReadsTheForwardSegmentPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Records every passage of a driven, beam-free fast ramp and checks where the
accumulated phase comes from; beam-free because the phase bookkeeping is the
only thing under test.

``test_carrier_phase_is_the_forward_segment_phase``
    On two sections, every passage's ``_carrier_slip_gap`` is exactly the
    kick-clock gap plus the forward segment's ``accumulated_phase``.
``test_forward_phase_grows_by_the_backfill_increment``
    From one passage to the next the forward segment's phase grows by exactly
    ``sum_k (omega_prev - omega_k) T_seg,k`` over the backfill segment
    records, ``omega_prev`` being the previous forward segment's frequency;
    the ramp really accumulates a non-zero phase.
``test_single_section_accumulates_exactly_zero``
    With one section every segment of every passage stores exactly ``0.0``.

``TestKickFrameVoltageIsContinuousAcrossBackfill``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The kick-frame antenna voltage must not jump where the grid only changes
hands. Fast ramp, three turns, beam on, on resonance, no RF-frequency
offset. A zero-gain, zero-bias recording controller, with zero feedforward
bias and initial voltage, keeps the generator component exactly zero, so
the kick-frame voltage of each tracked cell is ``pi_setpoint - error``; the
premises (one error per cell, silent generator, sum equal to the beam
component, ``delta_phi_rf == 0``, charge-free edge cells) are asserted
first. Between adjacent deposit-free cells only the cavity decay and the
drift ``(omega_carrier - omega_k) dt`` of the accumulated phase may change
it. Checked from passage 1 on: every passage boundary (last forward cell of
passage ``m`` to first backfill cell of ``m + 1``), backfill segment
boundary, backfill-to-forward step and step inside a backfill segment. The
gates sit ``GATE_FACTOR = 10`` above the bounds the class docstring derives
from a largest coarse step of ``1.5 t_rf`` and the one-turn frequency
change: about ``3.3e-4`` rad in phase and ``3.7e-5`` in magnitude, on cells
holding more than ``1e5`` V. Composing and regulating the backfill span
with the passage's final phase made the voltage jump at the passage
boundary by the whole per-passage increment, 0.136 to 0.140 rad on two
sections and 0.203 to 0.211 rad on four, 400 to 650 times the phase gate.

``test_two_sections_fast_ramp``
    Two sections, one backfill segment per passage; also asserts that the
    passage and backfill-to-forward steps were actually checked.
``test_four_sections_fast_ramp``
    Four sections, three backfill segments per passage, so the segment
    boundaries are checked (and counted) too.
``test_constant_energy_control_four_sections``
    Control: without a ramp the accumulated phase is exactly zero; same
    ring, recording and gates, so a failure of the ramped cases comes from
    the ramp, not the fixture.
``test_single_section_control_fast_ramp``
    Control: one section accumulates no phase and has no backfill span on
    its later passages, so only the passage boundary is checked.

``TestDrivenFeedbackIsPhaseNeutralWithoutBeam``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A driven, beam-free cavity on its setpoint must hand the station NO phase: the
zero-intensity phase-neutrality guarantee of the split coarse envelope, and the
in-repo counterpart of the RCS example's
``test_feedback_is_a_no_op_without_beam``. Two-section fast ramp (4 GeV + 20
MeV/turn), zero intensity, matched generator bias, six turns; each test gates
``max |phase_correction|`` over all turns at ``1e-12`` rad -- FP dust of the
fine-grid solve, against the ~0.3 rad/turn the fixed bug produced on this ring
(the registration phase ``Psi`` handed to the design-locked generator drive at
readout).

``test_matched_bias_applies_no_phase``
    Constant matched drive: the headline zero-intensity no-op.
``test_pi_loop_applies_no_phase``
    A PI loop holding the same setpoint must be phase-neutral too.

``TestDesignLockedDriveWalkOffUnderRFOffset``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under a station RF-frequency offset the design-locked drive walks off the
actual RF. The klystron drive follows the DESIGN frequency, so with
``delta_omega_rf`` set the actual RF accumulates the kick-clock slip relative
to the design clock and the driven (generator) field must appear at MINUS that
slip relative to the actual RF -- real physics, not a bookkeeping artefact.
Single section, constant 63 GeV, beam-free, constant matched bias, offset
``1e-7 * omega_rf`` (~0.016 rad of slip per turn -- far above the readout's FP
floor, far below a wrap), six turns.

``test_driven_field_appears_at_minus_the_kick_clock_slip``
    Per turn, ``phase_correction == -delta_phi_rf`` to ``atol=1e-9``
    rad, after asserting the premise has teeth
    (``|delta_phi_rf|`` really accumulates past 0.05 rad by the last
    turn).

``TestDetunedLoopHoldsSetpointAcrossBackfillSpan``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A detuned, PI-regulated cavity must hold its setpoint for the *whole* turn,
backfill span included. With ``delta_omega != 0`` the matched no-beam drive is
no longer the feedforward bias but ``I_0 (1 - i tan psi)``, ``tan psi = 2 Q_L
delta_omega / omega_rf``: cancelling the detuning precession needs a reactive
standing current, which the PI finds on the forward span. A multi-section ring
then replays the remaining ``(N - 1) / N`` of the turn as no-beam backfill
segments, and ``reset_arrays`` seeds that span with the **last commanded**
generator current rather than the constant feedforward bias -- a zero-order
hold over an interval in which the loop issued no new command. Replaying it
with the bias instead lets the antenna voltage precess by the analytic
excursion ``|dV| / V_set ~ delta_omega * T`` (independent of ``Q_L`` and
``R/Q``) -- ``3.2e-2`` per turn for the two-section case -- on the very sample
that seeds the fine grid the bunch is solved on, so it is not self-correcting.
No beam is tracked on purpose: without beam loading the correct answer is
exactly the setpoint on every coarse sample, so the assertion has no tolerance
budget to hide in. Constant energy (63 GeV, no ramp and no frame slip), five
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
    loop, same assertion, only ``delta_omega = 0`` -- so a failure of the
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
``TestPIFullTrackingMultiSectionFastRamp``. The pins were last regenerated when
the coarse envelope was split into its generator- and beam-sourced components
and the PI error moved to the KICK-frame sum: the loop now regulates the
applied kick, whose difference from the former raw state is ``V_beam (1 - e^{i
Psi})`` with this slow ramp's registration phase ``Psi ~ 7e-6`` rad/turn. That
moved ``|V_ant|`` by <= 2.4e-6 relative and the current response by <= 1.7e-6
-- marginally beyond the 1e-6 pin tolerance, a real (declared) modelling shift,
not FP noise; the behavioural tests below independently assert that both
stations still hold the setpoint and respond to the loading. (An earlier
regeneration moved the registration phase from a rotation of the
antenna-voltage state onto the demodulation/readout carrier; see
``TestDrivenSteadyStateFastRamp``.)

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
current the forward pass last commanded (a 6 % duty cycle on 16-section
RCS1, which is what pinned the generator at the klystron limit for 100 % of
the recorded cells). The tests instrument the controller call count against
the recorded per-turn forward and total cell counts, and read the
generator current over the backfill span. All run in the regime where every
frame rotation is exactly unity (multi-section, constant energy, no
RF-frequency offset), so the expectation does not depend on the frame; the
per-cell rotations of a ramped backfill span are pinned by
``TestKickFrameVoltageIsContinuousAcrossBackfill``. Replaces the inverted
``TestPIBackfillSpanFrameConsistency``.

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
steeper at 1/16 the energy of the slow-ramp pins. What the pins characterise
**now**: the split coarse envelope with a design-anchored generator component,
the PI regulating the kick-frame sum, the registration-phase increment
referred to the PREVIOUS passage's design carrier (see
``RFCenterSegment.accumulated_phase``), per-cell frame rotations on the
backfill span and the exact exponential coarse step. The pin runs at
``rtol=1e-6``; the four physics gates in the class -- sag, loop response,
setpoint recovery, bounded bunch -- are independent of it and sit at their
own thresholds.
``TestDrivenFeedbackIsPhaseNeutralWithoutBeam`` pins the zero-intensity
behaviour these numbers build on.

This is the only pin in the whole feedback suite that the registration-phase
reference fix moved: a driven, accelerating, two-section fast ramp is exactly
the path that fix acts on, and the surviving curvature term feeds through the
demodulation/readout carrier into the beam-loading sag the PI regulates
against. The shift is small -- ``v_min`` by at most ``4913 V`` on
~``2.98e7 V`` (``1.65e-4`` relative), ``i_max_dev`` by at most ``0.049 A``
on ~``50 A`` (``9.81e-4`` relative) -- and **turn 0 is unchanged to
roundoff** (``1.3e-16`` relative in both), which is an independent
confirmation from a tracked run that a station's first passage contributes
exactly zero registration phase.

The states the pins passed through before that, for anyone reading an older
recording: the configuration was excluded outright while the registration
phase was applied as a rotation of the antenna-voltage *state*, because it
dragged the driven field off its steady state (see
``TestDrivenSteadyStateFastRamp``) and a pinned trajectory would have
characterised that drift rather than the loop; the first pins taken after
that still encoded the driven readout-phase artefact this configuration
exists to expose (``Psi ~ 0.14`` rad/turn/station handed to the
generator-driven field too, with the PI partially fighting the bookkeeping
rotation), and design-anchoring the generator component moved ``|V_ant|`` by
up to 1.8e-2 relative and the current response by up to ~9 %.

The latest regeneration, on 2026-09-11, is for the per-cell backfill frame
rotations and the exact exponential coarse step: ``v_min`` moved by at most
``3.46e-6`` relative (101.7 V, turn 5, section 1) and ``i_max_dev`` by at
most ``1.03e-4`` (5.8 mA, turn 4, section 0). The exact step accounts for
``4.0e-8`` / ``1.22e-6`` of that, including the whole turn-0 move; the rest
is the per-cell rotation, which has no accumulated phase to act on before
turn 1.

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
20 MeV/turn, 3 turns). Stating the frame moved the pinned trajectories by at
most ``4.8e-7`` (``v_min``) and ``8.3e-8`` (``i_max_dev``) relative, inside
the ``1e-6`` pin tolerance, so no pin was regenerated; ``phi_corr``, which no
pin covers, moved by up to ``1.1e-5`` relative of ~``0.029`` rad.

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

A per-station phase-loop step of the RF reference must not move the
beam-induced field. The station's ``phi_rf_loop`` is a STEP, unlike the
slip ``delta_phi_rf`` accumulates, and the demodulation/readout chain --
which keeps every deposit fixed relative to the RF wave, right for a slip
the tuner follows -- would otherwise apply every carried deposit ``step``
further along. ``_absorb_phase_loop_step`` counter-rotates the carried
beam-sourced envelope once, at the passage that first sees the change.
Single section, constant 63 GeV, undriven (zero bias, zero initial voltage,
no controller) so the readout is the beam-induced field alone; the step
(0.3 rad) is written after turn 1 and the run compared with an identical
unstepped one.

``test_readout_phase_is_continuous_across_the_step``
    The absolute readout phase ``phase_correction + phi_rf`` on the turn
    after the step agrees with the unstepped run within 0.03 rad (the
    residual is this passage's own deposit, demodulated in the new frame);
    without the counter-rotation it would move by the full 0.3 rad.

``TestPhaseStepWalksTheGeneratorFieldOff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The phase-step twin of ``TestDesignLockedDriveWalkOffUnderRFOffset``: the
design-anchored generator field does not follow a step of the RF
reference either, so a beam-free, matched-bias cavity must read out the
driven field at MINUS the step from the next passage on. The offset is
the second term of the station clock ``delta_phi_rf + phi_rf_loop`` the
frame rotations compose with. Single section, constant 63 GeV, no
controller, five turns, step 0.2 rad written after turn 2.

``test_readout_reports_minus_the_step``
    ``phase_correction == -phi_rf_loop`` to ``atol=1e-9`` rad on every
    passage after the step, and zero to the same tolerance before it.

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
plus the argument and geometry guards around it. Regression test for a dropped
remainder that used to silently discard demodulated charge past the last
coarse-cell boundary (up to the whole bunch, depending on its phase), and for
the span/index guards that replaced the ``% n_points`` wrap: every write index
must now land inside the coarse grid, or the call raises. The sweep positions
the bunch at 0.08, 0.2, 0.5 and 0.9 of a 1.5-``t_rf`` window on an RCS1-like
25900-cell grid.

``test_downsampling_conserves_demodulated_charge``
    Re-binning the fine-grid demodulated charge onto the coarse grid conserves
    the complex sum, for bunches swept across the cell boundaries.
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
    ``before the start of the coarse grid``. This method previously pinned
    the warn-only behaviour; it became a raise-test once the charge fraction
    in the negative-mapping bins was measured to be 1.0.
``test_warns_only_when_negative_bins_carry_no_charge``
    Anti-false-positive pin for that underflow guard: a small negative ``dT``
    pushes only the *leading, charge-free* bins below the grid start, so the
    long-standing ``before turn time 0`` warning must survive without a raise
    -- and the charge must still be conserved. The raise is reserved for bins
    that actually carry charge, using the same relative-threshold idiom as
    the last-coarse-cell guard.
``test_first_coarse_cell_carries_its_own_charge``
    A bunch in the first coarse cell is downsampled into it like any other.
    The feedback seeds the fine solve BEFORE that cell, so nothing
    double-counts it; the guard that used to reject it is retired.
``test_first_coarse_cell_guard_is_gone``
    Passing ``forbid_charge_in_first_coarse_cell`` now raises ``TypeError``.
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
    Incomplete capture is NOT reported by this consumer. The check moved
    to ``ProfileBaseClass._warn_if_beam_not_captured`` (see *Guards
    tested outside the feedbacks tree*), which owns the window and the
    histogram and warns once at fill time; a copy here would fire once
    per passage against that latch. Modelled by a density factor putting
    only half the macroparticles in the window.
``test_no_warning_when_profile_captures_full_beam``
    No warning when the window captures everything.
``test_raises_when_profile_longer_than_coarse_grid``
    A window longer than the coarse grid raises ``ValueError`` instead of
    wrapping. The ``% n_points`` wrap is gone: two bunches 3 ``t_rf``
    apart in a 5 ``t_rf`` window folded onto a 3-cell grid used to put the
    trailing bunch's index onto the leading bunch's cell and *overwrite*
    it, losing 50 % of the demodulated charge silently. The guard is
    ``ProfileBaseClass.check_fits_in_span``.
``test_span_guard_still_raises_after_the_loss_check_moved``
    The two guards answer different questions -- "is the beam inside the
    profile?" versus "does the profile fit the span it is re-binned
    onto?" -- and the fold destroys charge even when the whole beam is
    captured. The first question is now the profile's; this one stays
    here and must still raise, including for a profile whose capture is
    incomplete.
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
equals the plain particle charge, so co-rotating behaviour is unchanged.

``test_counter_rotating_mu_minus_matches_co_rotating_mu_plus``
    CR mu-minus current is bit-identical to the mu-plus current on both the
    fine-grid and coarse (downsampled) paths of ``rf_beam_current`` (was
    exactly sign-flipped before the fix).
``test_co_rotating_mu_minus_flips_the_sign``
    Charge alone (same direction) still flips the current -- ordinary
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
``fast_ramp``, ``delta_omega``, ``delta_omega_rf`` and the turn/harmonic
overrides).

``test_multiturn_wake_accumulates_over_turns``
    The multi-pass wake genuinely builds up turn over turn (peaks ~1, 1.9, 2.8)
    and the first turn matches the feedback to single-pass accuracy.
``test_multiturn_feedback_propagation_matches_convolution``
    Coarse-grid propagation matches the convolution on every turn (regression
    for the dropped downsample remainder, single section, static cycle).
``test_multiturn_multiple_sections``
    Holds for multi-section rings (2, 3, 10 RF stations per turn), exercising
    the backfill/forward reference tracking across stations.
``test_multiturn_with_acceleration``
    Holds under acceleration (``MagneticCyclePerTurnAllRFStations``), where
    ``t_rev``, the carrier frequency and the backfill-tracking frame slip vary
    turn over turn.
``test_multiturn_substepped_matches_convolution``
    Beam loading computed on a sub-stepped coarse grid
    (``n_rf_periods_per_coarse_grid < 1``) stays correct on a static cycle.
``test_multiturn_fast_ramp``
    Single section on the fast (transition-adjacent) ramp still matches the
    retuning convolution in the fast frame-slip regime.
``test_multiturn_fast_ramp_multisection``
    Multi-section (2 and 4 stations) on the fast ramp matches the retuning
    convolution: the grid-vs-carrier phase the other stations' mid-turn
    grid re-seeding accumulates, ``sum_k (omega_prev - omega_k) T_seg,k``
    per passage and stored on the segment records as
    ``RFCenterSegment.accumulated_phase``, is carried on the
    demodulation/readout carrier -- *not* applied as a rotation of the
    antenna-voltage state (see ``TestDrivenSteadyStateFastRamp`` in
    ``test_pi_feedback_full_tracking.py``). Uncorrected, the arrival time
    drifted ~0.023 ``t_rf`` per turn; corrected, the error stays ~0.2 %.
``test_multiturn_fast_ramp_substepped``
    Sub-stepped (n = 0.5) carried wake holds on the fast ramp: the stale
    backfill-segment re-pass is removed (it corrupted the demodulation frame
    by ``-(turn+1) * 2 pi S`` per turn for single-section rings) and the
    sub-stepped grid's own frame -- the ``dT`` the guard checks, since
    2026-09-12 no longer the value demodulated at -- is the tiling boundary
    gap (a pure time, immune to the float-bistable residual landing flip).
    ~0.1 %, was ~40 %.
``test_multiturn_fast_ramp_multisection_substepped``
    The full combination (2 sections, fast ramp, n = 0.5) passes: the
    tiling-gap frame also covers the multi-section backfill-to-forward
    handover.
``test_multiturn_delta_omega_rf_with_beam``
    A beam-driven RF-frequency offset ``delta_omega_rf`` is *exercised* and
    stays consistent. Two checks: (1) a **non-triviality guard** that the offset
    genuinely moves the feedback's beam-induced voltage above the discretization
    floor (last-turn ``|fb(offset) - fb(no offset)|/|fb| ~ 3.4 %`` vs a ~0.1 %
    floor) -- a regression that dropped ``delta_omega_rf`` on the beam path
    collapses this to ~0 and fails, which a plain per-turn gate cannot catch
    (with the offset ignored the reference-subtracted voltage still sits at the
    baseline, ~88 % of the 2 % gate, and passes); (2) the small offset still
    tracks the retuning convolution to the 2 % gate.
``test_multiturn_delta_omega_rf_large_offset_consistency``
    A 2e3 rad/s offset (past half the cavity half-bandwidth) tracks the
    retuning convolution to the 2 % per-turn gate. Before the demodulation
    carrier was anchored to the accumulated actual RF phase this failed
    within two turns (the former lab-frame slip grew by
    ``delta_omega_rf * t_rev``, ~4 % vector error, per turn); anchored, the
    residual sits at the discretization floor. (The test itself asserts only
    the 2 % per-turn gate; the net carrier-phase error of <= 2e-5 rad per
    turn, offset-independent, was measured off-line while the anchor was
    validated and is not regression-guarded.)
``test_multiturn_delta_omega_rf_differential``
    Difference-of-differences at the small offset: the offset-induced move
    ``fb(offset) - fb(no offset)`` matches the convolution's move to
    < 0.5 % of ``|V|`` per turn (the baseline discretization error cancels
    in each difference, isolating the offset chain). Unanchored, the
    spurious move was 0.9-1.7 % of ``|V|``.
``test_multiturn_delta_omega_rf_substepped``
    The large offset also holds on the sub-stepped grid (n = 0.5): tiling
    residual carry-over and the tiling-gap frame compose with the carrier
    anchoring.
``test_multiturn_delta_omega_rf_multisection``
    The large offset also holds with two RF stations: backfill-tracked
    segments, per-station kick clocks and the multi-section frame
    correction stay consistent with the carrier anchoring. All four offset
    tests were mutation-checked off-line while the anchor was validated
    (flipping its sign failed every one); nothing in the module records
    that, so it is a one-off measurement and not a standing guard.
``test_multiturn_secular_drift_long_horizon``
    Long-horizon guard for the shorter consistency tests: the most drift-prone
    case (2 sections, fast undriven) run for 20 turns must have a bounded
    per-turn relative-error slope and a bounded endpoint. This is now also the
    regression guard for the registration-phase reference fix. The
    ``~0.03 pp/turn`` this test used to document as a healthy bounded drift
    **was the bug** -- the registration-phase increment referenced to the
    current passage's carrier instead of the previous one -- and it is gone:
    slope ``+0.03184`` -> ``-0.00255`` pp/turn, turn-19 error ``0.66788 %``
    -> ``0.02149 %``, which is below the single-section control
    (``0.02618 %``, slope ``-0.00225``). Both gates were therefore tightened
    from the values the old drift forced: slope ``0.05`` -> ``0.005``
    pp/turn, endpoint ``1 %`` -> ``0.05 %``. The new gates fail the old
    expression loudly -- by 6.4x on the slope and 13x on the endpoint,
    against the pre-fix numbers recorded in the test's own docstring --
    while keeping ordinary headroom: the
    slope gate still admits a mildly *positive* drift, since the measurement
    is negative and the meaningful bound is "not growing", and the endpoint
    gate sits 2.3x above the measured value and above the single-section
    control that bounds the irreducible residual from below.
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
    charge into the first coarse cell, which has been harmless since
    2026-09-12 (the fine solve is seeded before that cell), so nothing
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
    (``delta_omega`` of a few to ~10 half-bandwidths across static/fast x 1/2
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
``test_multiturn_counter_rotating_mu_minus_matches_mu_plus_with_delta_omega_rf``
    Extends the bit-for-bit counter-rotating invariant to a nonzero
    ``delta_omega_rf`` (2e3 and 8e2 rad/s, swept over the feedback beam
    run, the no-beam reference and the retuning convolution): the
    demodulation-anchoring slip chain (design-clock grid plus accumulated
    ``-(delta_phi_rf + live gap)``) was validated on the co-rotating
    stream only, so a direction-dependent sign or value in the slip
    anchor would surface here while the zero-offset invariant stayed
    green. Single section, static cycle.

``TestExponentialSolverEndToEnd``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

End-to-end accuracy of the exact exponential coarse-grid propagator in the two
regimes where its exactness matters (the unit-level closed-form checks live in
``TestExactCoarsePropagator`` under ``test_mucol_cav_fdbk.py``). Reuses the
full-``Simulation`` harness of ``TestMultiTurnFeedbackVsConvolution`` --
convolution reference, beam feedback and no-beam feedback reference per
config; the low-``Q_L`` runs call ``_run_multiturn_case`` directly (the
``q_l_override`` is deliberately not part of the ``_feedback_vs_convolution``
cache key). A third test, which compared the exponential run at the standard
operating point with the then-default forward-Euler run, was deleted with the
Euler step on 2026-09-11; its convolution gate is the one the undetuned
multi-turn tests above already hold.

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
    every turn. The retired forward-Euler step's per-step factor
    ``sqrt(1 + theta^2)`` compounded to ~10 % per turn on the carried wake
    here, so the gate would fail a reintroduced first-order step by ~13x on
    the last turn.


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
``phi_rf = phi_rf_design + delta_phi_rf``; the demodulation must therefore
subtract the *whole* phase the readout and the station add back --
``phi_rf + _carrier_slip_gap``. Leaving ``phi_rf_design`` out rotates the
beam-induced voltage by ``-phi_rf_design`` and, at ``phi_rf_design = pi``,
inverts the loading outright.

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
    ``forbid_charge_in_last_coarse_cell=True`` and no longer passes the
    retired first-cell guard.
``test_bunch_loses_energy_to_its_own_wake_at_zero_design_phase``
    Control: at ``phi_rf_design = 0`` every particle is decelerated.
``test_bunch_loses_energy_to_its_own_wake_at_pi_design_phase``
    The sign flip: at ``phi_rf_design = pi`` every particle must still be
    decelerated (before the fix the mean was ``+7.8483e5`` eV -- a *gain*).
``test_induced_kick_does_not_depend_on_the_design_rf_phase``
    Shifting ``phi_rf_design`` shifts the design wave and the induced field
    together, so the induced kick is the same array for
    ``pi``/``-0.7``/``0.7`` as for 0, to ``1e-9`` of the peak.
``test_design_rf_phase_flips_the_beam_free_kick_at_pi``
    Readout-side guard: a driven, beam-free cavity on its setpoint still
    reproduces ``V sin(omega_rf ts + phi_rf)``, so the ``pi`` kick is the
    exact negative of the ``0`` one (holds to ``4e-15``). The fix belongs on
    the demodulation side only and must not be "balanced" by rotating the
    generator frame.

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
unconditionally before every coarse demodulation -- refuses it. Since
2026-09-12 the beam current is demodulated at the *stated* convention value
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
centre once and the fine solve integrating it once. The window used to be
constrained to ``cut_left >= first forward centre`` with a charge-free first
cell; this replaces both. On this fixture's grid the forward centres sit at
``(k + 0.5) t_rf`` after a 0.5 ``t_rf`` residual, so the first cell spans
``(-0.5, +0.5] t_rf``: a bunch at ``0.3 t_rf`` sits in it, and the same
bunch one RF period later sits in the second cell -- the geometry every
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
deposit decays only over ``2 Q_L / omega``. Since 2026-09-12 the rule lives
in the grid bookkeeping (``RFCenterGridMixin._close_previous_turn_grid``),
which produces every other segment tail, instead of in a run-start hook that
had to be ordered by hand against the first ``_track``. The fixture reuses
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
accelerated just above transition (``gamma_t ~ 31`` at ~4 GeV) so the RF frame
slips ~0.09 ``t_rf`` per turn -- far more than at the operating point -- which
exposes any phase-handling error.

The module function ``analytic_multipass_induced_voltage`` rebuilds the
induced voltage from first principles as a double sum of the resonator wake
``exp(-Phi / (2 Q_L)) * cos(Phi)`` over every past bunch passage, with the
accumulated phase ``Phi = theta(t_o) - theta(t_e)``. The ``fixed_freq`` flag
selects the *wrong* fixed-frequency phase clock and is used only to show the
test is sensitive to the accumulated-phase handling.

``TestFeedbackPhaseUnderAcceleration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_feedback_matches_analytic_multipass_reference``
    The feedback reproduces the integrated-phase reference to < 5 % on every
    carried turn (after one overall scale fixed on the first, single-pass turn).
``test_integrated_phase_is_required``
    A fixed-frequency reference diverges (> 30 %), proving the comparison is
    sensitive to the accumulated-phase handling.
``test_setup_is_in_the_frame_slipping_regime``
    Guard: the frame slips meaningfully (> 0.2 ``t_rf``) and the bunch stays
    in-window.

``TestSolverPhaseUnderAcceleration``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_solver_matches_analytic_multipass_reference``
    Reusing the same matched-beam setup, the retuning
    ``MultiPassResonatorSolver`` (``retune_to_rf=True``, no ``delta_f``
    offset) also reproduces the integrated-phase reference, i.e. it
    accumulates the carried-wake phase as ``integral of omega dt``.

``TestFixedFrequencyWakeWithSubsteppedFrame``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fixed-frequency (higher-order-mode) wake does not retune with the RF, so its
carried-wake phase-clock rotation is identically zero and the only acceleration
error left is the frame (arrival) time. The solver is driven on a fixed profile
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
(``delta_omega = 0``). Where the neighbouring modules pin one slice of the
equivalence (one turn of applied
``dE``; the induced voltage against an analytic reference), this closes the loop
and compares the *self-consistent bunch evolution* many turns deep on the
transition-adjacent fast ramp (~4 GeV, ~0.09 ``t_rf``/turn frame slip, strong
beam loading). It borrows the matched-beam constants and ``_t_rf`` /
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
    re-read of the builder's zeroed fine bins. No longer a constraint (the
    fine solve is seeded before that cell), but it is the alignment the
    convolution comparisons above are measured against.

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
the static cycle, under acceleration and with an RF-frequency offset:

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
transition-adjacent fast ramp, ~4 GeV, ``gamma_t ~ 31``: the RF frame slips
~0.09 ``t_rf`` per turn). Covers the composition the static class never
exercises: the single-beam accelerating multi-section frame-slip correction
composed with the per-beam **reverse** traversal of the two-beam mainloop. The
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
    not required: the corrected first sample removes the formerly dominant
    turn-0 error. A mis-composed frame-slip x
    reverse-traversal correction would instead ramp several pp/turn.

``TestTwoBeamDeltaOmegaRfOffsetPassages``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Offset two-beam passages with a static RF-frequency offset (``delta_omega_rf =
2000`` rad/s, two sections, static cycle -- no acceleration, isolating the
offset's frame slip from the ramp slip covered above). The last untested corner
of the ``delta_omega_rf`` demodulation slip anchor: a lone beam is tracked
*forward* by ``MainloopSingleBeam`` regardless of direction, so only the
two-beam mainloop's **reverse** element order exercises the anchor's sign/value
for the reverse stream. The beam-induced part (both runs carry the offset, so
its rotation of the empty-cavity voltage cancels by linearity) is compared over
five turns against the retuning convolution (``retune_to_rf=True``, ``delta_f =
delta_omega_rf / (2 pi)``).

``test_delta_omega_rf_feedback_matches_two_beam_convolution``
    After a non-degeneracy guard (the last-turn convolution carries real
    voltage), the beam-induced gap voltage matches the retuning
    convolution at every station and turn (gate 0.5 %).
``test_delta_omega_rf_error_does_not_grow_per_turn``
    Bounded and non-ramping: the worst-section error stays under the 0.5 %
    gate on every turn, the fitted slope over the post-transient turns
    1..4 stays below 0.05 pp/turn and the last-turn error is no larger
    than turn 0 -- a reverse-stream slip-anchor sign or value error would
    ramp as the accumulated offset slip builds, which the lone-beam and
    zero-offset tests structurally cannot catch.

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
    Fast ramp at four sections: more sections mean more mid-turn grid
    re-seedings per turn, each at its own past-station RF frequency, so a
    mis-composed frame-slip correction has more chances to accumulate.
    Bounded by the same absolute and accumulated-error budgets as the
    two-section accelerating test. This catches a backfill-walk
    defect the whole two-section class misses: dropping the last backfilled
    element leaves every two-section comparison green and fails this one --
    a mutation check made off-line, not a standing guard in the module.
``test_delta_omega_rf_feedback_matches_two_beam_convolution``
    RF-frequency offset at four sections: the demodulation slip anchor is
    accumulated across the stations of a turn, so a non-empty backfill
    interval exercises it differently. Bounded and non-growing.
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
turn, when nothing has been projected yet. Mixing the two -- the former
behaviour -- walked the ring in one beam's direction while applying the other's
energy program. In a single-beam run they always agree, so only a two-beam run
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
to record every call. The two-section tests cover all three two-beam regimes
of this module as subtests (static, accelerating fast ramp,
``delta_omega_rf``), because each moves the reference clock differently; the
beyond-two-sections test adds static runs at 4 and 6 sections. Measured in
the static two-section case: 10 of 12 backfill calls carry a direction
mismatch and none reaches the walk; with the early return removed all 10 do.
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
    reach the walk. This is the configuration the class docstring used to
    call unreachable; it is reached, and it is correct. The assertion fails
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


``test_generator_current_p_controller.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for ``GeneratorCurrentPController``, the proportional law,
driven with plain numbers.

``TestProportionalLaw``
    It is a controller and not a PI (no subclass, no integral attribute);
    the output is exactly ``I_0 + K_p e``; a constant error gives a
    constant output (no integrator); the sample time does not enter; the
    delay counts samples; no state outlives the delay line; and the
    circular buffer matches a deque reference bit for bit, limited and
    unlimited, for delays up to 137.
``TestProportionalClamp``
    The clamp bounds the magnitude and keeps the phase, on scalars and
    arrays; no limit is a no-op.
``TestProportionalConstruction``
    A negative delay raises ``ValueError``; ``n_delay`` is read-only.
``TestProportionalScanHandoff``
    It names ``envelope_p_scan``, not the PI's; its scan state carries no
    integral; an unlimited controller hands the kernel ``inf``; the state
    round-trips losslessly and the buffer is handed out as a copy.


``test_envelope_kernel.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TestEnvelopeKernelBitIdentity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The numba coarse-envelope kernel (``envelope_pi_scan``) must reproduce the
pure-Python coarse recursion bit-for-bit. Each test drives both paths with
identical inputs and asserts exact equality across the regimes the kernel must
cover. The compared snapshot covers the whole coarse state: the two
source-split component grids (``antenna_voltage_gen_coarse_grid`` and
``antenna_voltage_beam_coarse_grid``) alongside the composed demodulation-frame
sum, the generator-current grid and, when a controller is attached, its
integral and delay line.

``test_no_beam_constant_current``
    Backfill-style segment: no beam, no controller.
``test_forward_constant_current``
    Forward segment with beam but a constant generator current.
``test_forward_pi_no_delay``
    Forward segment driving a PI controller with no loop delay.
``test_forward_pi_with_delay``
    PI controller with a two-sample loop delay (the delay line).
``test_forward_pi_saturating``
    PI controller hitting the klystron clamp (the anti-windup path).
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
    Both carried components plus non-unit frame rotations -- the live
    multi-section / RF-offset condition: the generator and beam
    components carry distinct nonzero state and the per-passage
    rotations are away from unity (``exp(-0.37j)`` / ``exp(0.21j)``),
    so the kernel's composition
    ``V_beam + V_gen * generator_frame_rotation`` must reproduce the
    reference multiply bit-for-bit.
``test_split_components_pi_with_frame_rotations``
    The same configuration with an active PI controller: the regulation
    of the kick-frame sum under non-unit rotations is bit-identical.
``test_multi_section_backfill_then_forward``
    A two-segment (backfill + forward) run is bit-identical.
``test_multi_section_carried_state_off_trivial``
    Two segments with off-bias / nonzero carried state, reproducing the
    live multi-section turn >= 1 condition end to end.
``test_multi_section_per_cell_backfill_rotations``
    The ramped multi-section condition: each of the 20 backfill cells
    carries its own generator and kick frame rotation (phases
    ``linspace(0, 0.28, 20)``), the forward span the passage's (``0.3``
    rad), under a PI with a two-sample loop delay. The kernel takes the
    rotations as per-cell arrays and the reference reads them cell by
    cell; the two must agree bit-for-bit. Non-vacuous: the regulated
    backfill generator current differs from a run with the passage's
    rotation on every backfill cell.

``TestUndrivenGeneratorComponentNeedsNoGate``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The source split used to carry a ``_generator_active`` gate: while
nothing could source the generator component -- no controller, zero bias,
no carried generator current and no carried generator-sourced voltage
(which an initial or pre-fill voltage seeds) -- its update, the kernel's
write of its grid and every composition multiply were skipped, so that an
undriven feedback stayed bit-identical to the former single-state
recursion. It was never a physics switch: with nothing driving it the
component is identically zero, and ``0 * rotation`` and ``x + 0`` are
exact in IEEE double. These tests pin that property on both paths and the
gate itself gone. The frame rotation is deliberately away from unity
(``exp(-0.7j)``), which is what the skipped multiply used, so the
equality is not an artefact of a trivial rotation.

``test_the_feedback_has_no_generator_active_gate``
    The attribute is absent, before any tracking, on both paths.
``test_undriven_generator_component_is_exactly_zero``
    Zero drive propagated from a zero seed gives exact zeros -- the
    premise everything else rests on.
``test_undriven_sum_is_exactly_the_beam_component``
    The composed sum equals the beam component bit-for-bit although the
    rotation is not unity, which is the equality the gate used to assign
    by branch. Non-vacuous: the beam component itself is nonzero.
``test_undriven_paths_stay_bit_identical``
    Kernel and reference agree byte-for-byte on the undriven segment,
    which is where the two implementations of the gate could have
    diverged.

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
    produces finite voltage and current. Reaching for PI-only attributes
    on the compiled path used to break every other implementation of the
    interface.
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


``test_station_readout_edge_cases.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three station-readout behaviours that were added or changed without a test
pinning them. Nothing here is about the cavity physics: it is the boundary
between a feedback and the station (or observable) that consumes its
correction.

``TestZeroParentVoltageGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A harmonic driven at ``V = 0`` must not poison the summed gap voltage with
``NaN``. The readout divides the raw correction by the parent station's
voltage.

``test_zero_voltage_gives_a_zero_correction_not_nan``
    With the parent reporting no voltage the correction is finite and
    exactly zero.
``test_non_zero_voltage_still_divides``
    The guard must not disturb the ordinary path: a nonzero voltage still
    gives the plain ``raw / V``, reproducibly and non-vacuously.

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

``InducedVoltageObservationCR.total_voltage`` now *includes* the feedback
correction instead of refusing the configuration, so all three grids it can
meet are pinned.

``test_no_feedback_uses_the_plain_rf_drive``
    Without a feedback the uncorrected gap voltage is recorded.
``test_same_grid_uses_the_feedback_values_directly``
    A shared grid needs no interpolation and emits no warning.
``test_different_grid_interpolates_and_warns_once``
    A differing grid is interpolated onto the wakefield's grid (checked on a
    straight line, so the assertion is about the grid and not about
    interpolation error) and reported exactly once over four turns.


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
    the check is sensitive to loop stability, not vacuous. Replaces
    ``test_perturbed_dipole_grows`` and
    ``test_perturbed_grows_measurably_more_than_nominal``, which asserted that
    the perturbed dipole GROWS; that was retired on 2026-09-02 because the
    perturbed envelope beats with a ~``200``-turn period and net-decays over
    ``400`` turns, so its fitted sign was an artefact of where the horizon
    stopped.


``test_generator_power_conservation.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Energy/power self-consistency of the generator drive and the beam-loading
compensation.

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


Modules and classes not yet described here
------------------------------------------

The inventory above predates these; each line is the module's or class's
own docstring, and the test files are the reference for the details.

``mucol/test_feedforward_table.py`` -- the whole-run feedforward tables
    ``TestFeedforwardTable`` (the table: entries on the cell clock, nothing
    outside them), ``TestDriveFeedforwardInTheKernels`` (the drive-side
    term in both compiled laws), ``TestDriveFeedforwardInTheControllers``
    (the Python twins take the same term), ``TestFeedbackReadsItsTablesOnTheCellClock``
    (the feedback expands the tables; the clock runs across spans),
    ``TestWhatALearnerReadsBack`` (where the grid sits on the clock, and
    the error). 23 tests.
``mucol/test_klystron_pole.py`` -- the klystron pole of both controllers
    ``TestKlystronTimeConstantFromBandwidth``, ``TestTheControllersCarryThePole``
    (off by default), ``TestTheCavitySeesTheKlystronOutput``,
    ``TestThePoleInTheClosedLoop`` (both paths, across spans). 12 tests.
``mucol/test_beam_loading_feedforward.py`` -- the reference-side beam-loading feedforward
    ``TestFeedforwardEntersTheReference`` (the per-cell term is added to the
    setpoint), ``TestFeedforwardMakesTheLoopBlindToTheBeam``. 6 tests.
``test_envelope_inputs_kernel.py`` -- the compiled per-cell frame rotations
    ``TestUnitPhasors``: ``exp(sign * i * phase)``, exactly ``1 + 0j`` at a
    zero phase. 3 tests.
``mucol/test_coarse_grid_coverage.py`` -- every cell of the coarse antenna grids is written on every passage
    ``TestEveryAntennaCellIsWrittenEachPassage``. 2 tests.
``test_station_phase_loop.py`` -- classes beyond ``TestStationPhaseLoop``
    ``TestGainSchedule`` and ``TestScheduledGain`` (gains read off the cell
    clock), ``TestOffsetProgramme`` (a phase programme added to the loop's
    output), ``TestIntegral`` (the integral term). ``TestStationPhaseLoop``
    also pins that a loop never acts at its own measurement's cell and
    that loops sharing a record keep each delay on their own clock.
``test_fine_grid_initialization.py`` -- ``TestFineGridInitialization``
    The fine-grid seed is propagated to the window start (see below).
``mucol/test_pi_feedback_full_tracking.py`` -- classes added after this inventory
    ``TestPhaseLoopMeasuresTheBunchItKicks`` (the bunch cell is the charged
    forward cell; escaped particles do not move the centroid),
    ``TestRfFrequencyOffsetIsFlagged``, and in
    ``TestPhaseStepKeepsTheBeamInducedFieldInPlace`` a ``phi_rf_design``
    step besides the ``phi_rf_loop`` one.

Further classes inside described modules -- ``TestDirectionalAntiWindup``,
``TestPerSegmentCoarseStep``, ``TestClockedPhaseStepInsideTheWindowKeepsTheFieldInPlace``,
``TestReadoutPhaseReference``, ``TestGridIsConcatenatedOncePerGeneration``,
``TestFeedbackHistogramsItsOwnProfile``, most of
``test_generator_current_p_controller.py`` and the reflected-power tests of
``test_generator_current_pi_feedback.py`` -- are documented only in their
docstrings.

Shared feedback-machinery tests
-------------------------------

``test_fine_grid_initialization.py`` checks the physical timestamps of the
coarse-to-fine handoff against analytic decay, detuning, constant drive and
a generator pulse entirely before the profile. It also checks the
zero-exponent limit, actuator limiting and frame rotation, one-time cavity
scaling, overlapping empty windows, localized charge's half-bin self-kick,
that the coarse voltages of the span being resolved never enter the fine
solve, and that the carried seed is composed in the forward passage's
generator frame -- the one factor no other test in the tree keeps
alongside a non-zero seed. The integration case exercises the handoff after
``circuit_track`` has computed the coarse response. Both fine solver orders
are exercised.

Two time origins are in play, and the module pins them apart. The seed is
the *carried* state, timestamped at the centre that would precede the
forward span -- one coarse step ahead of its first centre, which is what
lets the first cell carry its own charge -- so free evolution is referenced
there. The generator drive keeps the first centre as its origin, because
the command held over the step into that cell is the carried one. A single
fixture constant, ``seed_time``, states the first of the two; a test that
starts to fail by exactly one coarse step of decay is reporting a change of
seeding, not a numerical tolerance.

The modules below live one directory *above* the accelerator packages::

    tests/unittests/physics/feedbacks/

They carry no accelerator in their name, but they unit-test exactly the
production modules this page is about -- ``cavity_feedback.py``,
``rf_center_grid.py`` and ``rf_center_segment.py`` under
``blond/physics/feedbacks/``. The mucol package holds the physics and
integration half of that feature; these hold the unit half, and several
invariants the mucol suites lean on (the ">= 2 centres per segment" rule,
the per-segment residual, the coarse-cell step sizing) are pinned *only*
here. Documenting them on this page, rather than only pointing at them, is
the honest split: a reader chasing a mucol failure needs both halves.

Two things differ from the mucol package: there is no ``conftest.py`` at
this level, so these tests are **not** marked ``backend_mutation`` (the ones
that need a specific backend set it themselves), and they use ordinary
absolute imports instead of the package-relative ``stubs`` / ``support``
helpers.


``test_cavity_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

What is left of the original cavity-feedback test module after the grid
builder and the segment value class moved out (to ``test_rf_center_grid.py``
and ``test_rf_center_segment.py``): the multi-harmonic-station support,
the coarse-cell step sizing and two attribute contracts (documented under
`Mixin host contract`_ and `Attribute visibility contracts`_). The
diagnostic-switch tests documented next moved on 2026-09-11, with the
switches, to ``tests/unittests/testing/test_cavity_feedback.py``. The
full-tracking tests use a tiny ring (harmonic 5, circumference 5 m, one
station plus one ``DriftSimple``) at 63 GeV/c.
``TestIQCavityFeedbackObservationClass`` is an empty placeholder and
collects nothing.

``TestProductionFeedbackHasNoDiagnosticSwitches``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

(``tests/unittests/testing/test_cavity_feedback.py``, like the three classes
after it.) The switches ``debug``, ``validate_grid_each_turn`` and
``grid_only_no_correction`` are consumed only by tests, so since 2026-09-11
they live on the test variant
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

Only ``grid_only_no_correction`` switches the physics off. The three
switches were once a single ``debug`` flag that did all three things, so
asking for diagnostics silently turned the feedback off.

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
``test_delta_phi_rf_is_zero_before_any_slip``
    The parent's kick clock is ``None`` before the first passage, so the
    accessor must report "no accumulated slip", not crash.
``test_delta_phi_rf_indexes_the_per_harmonic_array``
    Once the parent carries a slip array, slot 1 is returned.

``TestDegenerateMultiHarmonicMatchesSingleHarmonic``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The physics anchor of the multi-harmonic support. A two-harmonic station whose
second harmonic has zero voltage *is* a single-harmonic station, so a feedback
regulating slot 0 must reproduce the equivalent ``SingleHarmonicRFStation``
run. Both three-turn runs are built once in ``setup_class`` and compared at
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
empty, so every former ``cavity_feedback_list[0]`` hardcode in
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
    turn boundary -- and tracking still completes for the next cell.
``test_coincident_centers_warn_and_duplicate_previous``
    A duplicated ``rf_centers`` value carries zero elapsed time, so the
    correct voltage there is exactly the previous cell's. The cell is
    **duplicated** -- it is no longer left at the zeros prefill, which would
    restart the envelope from ``V = 0`` -- so the following cell advances
    from the carried voltage; pinned against ``_advance_coarse_voltage`` and
    against the pure drive term the old propagate-from-zero behaviour gave.
``test_coincident_last_cell_does_not_poison_the_next_turn``
    ``reset_arrays`` carries the last coarse cell into the next turn, so a
    coincident *last* cell must hold the real voltage and current, not the
    prefill, or the whole next turn starts from a dead cavity.
``test_backfill_cells_hold_the_last_commanded_current``
    ``reset_arrays(n_backfill_cells=...)`` seeds the backfill cells with the
    **last commanded** generator current, not the feedforward bias: the
    interval they replay has already elapsed, and the klystron ran through it
    at whatever the controller last issued. Every tracked configuration runs
    a matched bias at ``delta_omega = 0``, where held and bias coincide --
    which is why nothing caught this -- so the fixture deliberately makes
    them differ, and the cells past the backfill must still be the bias.
``test_without_backfill_cells_the_grid_is_all_bias``
    The default (no backfill segments this turn) leaves the whole grid on the
    bias, keeping a constant-current run without a controller bit-identical
    to the pre-hold behaviour.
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


``test_rf_center_grid.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Coarse-grid (``rf_centers``) construction for the timing class, moved here
alongside the ``RFCenterGridMixin`` extraction. By collected count this is
the largest module of the whole feedback tree (195 tests), 184 of them
parametrisations of the geometry sweeps in the first class -- re-derive the
total whenever tests are added.

``test_rf_center_grid_mixin_self_is_typed_as_timing_class`` (module level)
    Every function in ``RFCenterGridMixin.__dict__`` must annotate ``self``
    as ``"IQCavityFeedbackCoarseGrid"``, so the mixin keeps exposing its
    concrete host type.

``TestIQCavityFeedbackCoarseGrid``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Grid geometry, end to end through a real ``Simulation``. Twelve methods
expand to 184 collected tests through two shared sweeps:
``test_data_discontinuity`` (phase shift x ``delta_omega_factor`` in ``{0,
+0.13, -0.13}`` x six ``(n_rf_periods_per_coarse_grid, Q_L)`` settings,
covering integer ``n`` of 1/2/3 and the sub-stepping cases 0.25/0.4/0.6), and a
section-count sweep. The ``Q_L`` values date from the retired forward-Euler
step-size check (per-step decay ``n * pi / Q_L`` below 1) and are kept
unchanged: the exact coarse propagator has no such limit, and neither the grid
geometry nor the matched fixed point depends on ``Q_L``. The coarse-grid
*geometry* stays on the design RF clock under an RF-frequency offset -- the
offset enters only as explicit carrier/kick-clock phases -- so the distance
checks compare against the design period regardless of ``delta_omega_factor``.

``test_fractional_n_below_one_is_supported_without_warning``
    ``n`` in ``(0, 1)`` is the deliberate sub-stepping mode, so construction
    must not emit the ``coupling between loops`` warning.
``test_non_integer_n_above_one_still_warns``
    A non-integer number of *whole* RF periods (``n = 1.5``) de-aligns the
    coarse grid from the RF buckets and must still warn.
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
    generator-sourced component must hold ``V_ss`` exactly (phase
    included) under acceleration, while the composed demodulation-frame
    sum holds the same magnitude but, under the sweep's RF-frequency
    offsets, appears rotated by minus the accumulated kick-clock slip
    (the physical walk-off of a design-locked drive) -- so only its
    ``abs`` is asserted invariant.
``test_for_discontinuity_distances_single_section_acceleration``
    The discontinuity sweep again on an accelerating cycle, where the coarse
    step itself changes turn over turn.
``test_fine_sectioning_below_two_coarse_cells_raises``
    A walked interval shorter than two coarse cells must surface the
    ">= 2 centres" ``ValueError`` from segment construction rather than
    silently build a degenerate grid (a single-centre forward segment used to
    disarm the counter-rotating coincidence guard). Ten sections at harmonic
    20 give two RF periods per section, so the turn-0 backfill before station
    0 spans one coarse centre; the message must name both remedies,
    ``reduce n_rf_periods_per_coarse_grid`` and ``fewer/longer sections``.
``test_get_slice_of_elements_this_section_cnst_cycle_fwrd``
    Multi-section static cycle, forward stream (1/4/20 sections): each
    feedback resolves the correct slice of ring elements for its own section.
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
    callers) carry no segment list and must keep reproducing the historical
    live-scalar value bit-for-bit.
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
two per-segment quantities the walks read out of it. ``rf_centers`` are
segment-**local** times, which is what makes all of this delicate.

``TestRFCenterSegment``
~~~~~~~~~~~~~~~~~~~~~~~

Field guards and derived arrays. The flat ``rf_centers`` /
``rf_centers_lengths`` are now *derived* from the segment list, so length
consistency holds by construction and only needs a focused check here (it used
to be reconstructed inside the timing-class integration tests).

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
    An empty segment used to carry the previous segment's residual through
    without adding its own duration to the bridging coarse step; it is now
    unconstructible. The message names the offending duration (``1e-06``) and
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
    used to give a tolerance of ``-2.3 t_rf``, so ``abs(arrival difference) <
    0.5 * width`` could never fire and the guard was silently disarmed. It
    now raises (``at least two``).
``test_forward_cell_width_is_forward_segment_spacing``
    With the invariant holding, the tolerance is strictly positive and equals
    the forward segment's own cell spacing -- even when that differs from the
    backfill segment's.

``TestAccumulatedPhaseField``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_accumulated_phase_defaults_to_zero``
    A hand-built ``RFCenterSegment`` need not state ``accumulated_phase``;
    it defaults to ``0.0``.
``test_rejects_non_finite_accumulated_phase``
    ``nan`` and ``+-inf`` are rejected at construction.

``TestAccumulatedPhases``
~~~~~~~~~~~~~~~~~~~~~~~~~

``accumulated_phases`` computes the phase each backfill segment record
stores: the carried phase plus the running sum of
``(omega_carrier - omega_k) T_k``, where ``omega_carrier`` is the
forward-segment frequency of this station's previous passage -- the carrier
the envelope carried across the interval was demodulated against.

``test_each_segment_stores_its_running_phase``
    Every entry equals the carried phase plus the prefix sum of the
    increments up to that segment.
``test_last_segment_is_the_passage_total_bit_for_bit``
    The last entry, which the forward segment inherits and the passage uses,
    equals ``carried + float(np.sum(increments))`` exactly -- the expression
    of the former running total -- and the increment is non-zero.
``test_phase_refers_to_the_previous_carrier``
    The contract of the reference fix: the increment differs by more than
    10 % from the former expression, which referred to this passage's
    carrier with the opposite sign. The two agree exactly for a linear
    frequency programme, which is what hid the defect, so the fixture puts
    curvature between them.
``test_without_a_carrier_every_segment_keeps_the_carried_phase``
    With no carrier (a first passage, a single-station ring) every entry is
    the carried phase, exactly ``+0.0`` for a zero carry.
``test_no_backfill_segments_give_no_phases``
    An empty backfill yields an empty result.

``TestAccumulatedPhasesAtCenters``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``accumulated_phases_at_centers`` computes the phase at every backfill
centre, from which the per-cell frame rotations of the backfill span are
built: a centre at segment-local time ``c`` of segment ``k`` gets
``phi_start,k + (omega_carrier - omega_k) c``, with ``phi_start,0`` the
carried phase and ``phi_start,k`` the stored phase of segment ``k - 1``.
The fixture's segments store the phases ``accumulated_phases`` gives.

``test_one_phase_per_centre_in_grid_order``
    One entry per backfill centre.
``test_first_segment_starts_from_the_carried_phase``
    The first segment's centres get the carried phase plus its rate times
    their local times, exactly.
``test_later_segments_start_from_the_stored_phase_before_them``
    Every later segment starts from the ``accumulated_phase`` of the
    segment before it, exactly.
``test_phase_is_the_running_phase_of_the_elapsed_time``
    Implementation-independent reference: integrating the frequency
    difference over the absolute time since the start of the span gives
    the same phases to ``1e-12`` rad, and they move by more than 1 rad
    across the span.
``test_a_segment_ends_on_its_stored_phase``
    Carrying a segment's last centre over its ``residual`` lands on the
    phase the segment stores (to ``1e-12`` rad) -- for the last segment,
    the phase the forward segment inherits.
``test_without_a_carrier_every_centre_keeps_the_carried_phase``
    With no carrier every centre is the carried phase, exactly ``+0.0``
    for a zero carry.
``test_an_unaccelerated_passage_accumulates_exactly_zero``
    Every segment at the carrier frequency: every centre is exactly
    ``+0.0``.
``test_no_segments_give_no_phases``
    No backfill segments yield an empty result.

``TestSegmentsCarryTheAccumulatedPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The grid sets each segment's accumulated phase, carries it across
passages and reads the backfill-centre phases off the segment records.

``test_a_new_feedback_carries_no_forward_segment``
    Before the first passage there is nothing to continue from.
``test_closing_a_passage_carries_its_forward_segment``
    ``_close_previous_turn_grid`` keeps the forward segment the passage ended
    on before clearing the grid.
``test_backfill_phases_refer_to_the_carried_forward_segment``
    ``_backfill_accumulated_phases`` continues from the carried segment's
    ``accumulated_phase`` against its ``omega``.
``test_single_station_ring_accumulates_nothing``
    On a single-station ring the phase stays exactly ``+0.0``, which keeps
    single-section runs bit-identical.
``test_first_passage_accumulates_nothing``
    Without a carried segment every backfill segment stores ``0.0``.
``test_forward_segment_inherits_the_last_backfill_phase``, ``test_forward_segment_without_backfill_keeps_the_carried_phase``, ``test_forward_segment_of_a_first_passage_is_zero``
    The forward segment adds no increment of its own: it takes the last
    backfill segment's phase, the carried phase without backfill, and
    ``0.0`` on a first passage.
``test_backfill_centre_phases_continue_the_carried_forward_segment``
    ``_backfill_center_phases`` equals ``accumulated_phases_at_centers``
    over the backfill segments (``_segments[:-1]``), continued from the
    carried segment's ``accumulated_phase`` against its ``omega``.
``test_single_station_ring_centre_phases_are_zero``
    On a single-station ring every backfill centre is exactly ``+0.0``.
``test_first_passage_centre_phases_are_zero``
    Without a carried segment every backfill centre is ``0.0``.
``test_a_grid_without_backfill_has_no_centre_phases``
    A grid holding only a forward segment yields no centre phases.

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
instead of executed. The class inherits ``unittest.TestCase`` and uses its
assertions throughout. Its five registration-phase tests, which drove the
feedback's former running total directly, were replaced on 2026-09-11 by
``TestAccumulatedPhases`` and ``TestSegmentsCarryTheAccumulatedPhase``, when
the phase moved onto the segment records.

``test_replay_walks_backfill_segments_only``
    ``_replay_backfill_span`` makes exactly one no-beam pass per backfill
    segment, at that segment's own ``omega`` and over exactly its own
    centres; the forward segment is left to the real forward pass. Pinned as
    an exact list of ``(omega, start, end, no_beam)`` tuples.
``test_replay_is_a_no_op_without_backfill_centers``
    The gate: a passage that generated no backfill centre must not walk
    anything (a stale frequency list used to re-run the whole grid).


``test_station_phase_loop.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unit tests for the station knob ``phi_rf_loop`` and the per-station
``StationPhaseLoop`` element (``blond.physics.feedbacks.station_phase_loop``),
on a stub beam and a station whose ``omega_rf_design`` is set by hand; the
tracked behaviour is in ``test_pi_feedback_full_tracking.py`` above.

``TestPhiRfLoopEntersTheStationPhase``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``test_default_is_zero_and_bit_neutral``
    A fresh station has ``phi_rf_loop == 0.0`` and ``phi_rf`` equals the
    design phase to the bit.
``test_offset_adds_to_the_actual_phase``
    Writing the offset moves ``phi_rf`` by exactly that amount.

``TestStationPhaseLoop``
~~~~~~~~~~~~~~~~~~~~~~~~

The loop's own arithmetic, without a feedback: passages are recorded
through ``measure`` and the output sampled through ``offsets_for_n_coarse_cells``
at a controller update interval of four cells.

``test_attaches_to_its_feedback_once``
    Construction sets the station's ``phase_loop``; a second loop on the
    same station raises ``ValueError``.
``test_negative_latency_is_refused``
    ``n_delay < 0`` raises ``ValueError``.
``test_measure_records_the_passage``
    Time, cell, wrapped error and the applied offset land in the record.
``test_error_is_wrapped_into_the_principal_range``
    A centroid a full RF period plus 0.1 rad from the reference is a
    0.1 rad error.
``test_output_steps_on_samples_and_holds_between``
    Over cells 0-11 the output changes on cells 0, 4 and 8 only, to
    ``-gain`` times the newest measurement at least ``n_delay`` samples
    old, and the carried value holds until the first sample.
``test_latency_counts_controller_samples``
    Two samples of latency are eight cells: a measurement qualifies from
    the sample eight cells after it, whichever bunch left it.
``test_zero_latency_acts_from_the_next_sample``
    ``n_delay = 0`` acts on the first sample after the passage.
``test_any_bunch_is_a_passage``
    The record is the station's: a second passage supersedes the first
    at the next sample.
``test_record_arrays_are_time_ordered``
    ``as_arrays`` sorts by time also when appended out of order, and
    ``newest_at_or_before`` finds the newest old-enough cell.

``test_beam_feedback.py``
^^^^^^^^^^^^^^^^^^^^^^^^^

Two guards on the shared ``BeamFeedbackBase``. Both answer the same question
-- "does this RF station carry a cavity feedback?" -- and neither may answer
it with the main-harmonic-only accessor ``get_main_harmonic_cavity_feedback``:
a cavity feedback may be attached to a **non-main** harmonic of a
``MultiHarmonicRFStation``, in which case the main-harmonic slot is ``None``
while a feedback is regulating. The module was previously a stub. A minimal
concrete subclass supplies the two abstract per-turn hooks as no-ops and the
guards are called directly, so nothing is tracked.

``TestCavitySumPhaseGuard``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``cavity_sum_phase`` must not skip its own ``NotImplementedError``. Coupling
the phase loop to the cavity feedback is a deliberate non-goal -- the two must
not couple at all -- so the raise is the permanent contract whenever a station
carries any cavity feedback, not a stub awaiting an implementation. The message
is pinned on every raise but the later-station scan case: it must still name
both APIs involved (``I_BEAM_COARSE``, ``antenna_voltage_coarse_grid``) and
carry the ``open design task`` phrasing, which predates that ruling.

``test_raises_for_feedback_on_a_non_main_harmonic``
    The silent skip that motivated the guard: with the feedback on slot 1 the
    main-harmonic accessor returns ``None`` and the phase loop used to run as
    if no cavity feedback existed at all.
``test_raises_for_feedback_on_the_main_harmonic``
    Slot 0 raises as well.
``test_raises_for_feedback_on_a_single_harmonic_station``
    So does a ``SingleHarmonicRFStation`` carrying a feedback.
``test_raises_when_only_a_later_station_carries_a_feedback``
    The scan must not stop at the first feedback-free station.
``test_silent_without_any_cavity_feedback``
    Anti-regression, as subtests over a multi-harmonic and a single-harmonic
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
    The regression: the second station's feedback sits on a *non-main*
    harmonic, which the main-harmonic-only accessor reported as "no
    feedback".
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
    annotates its ``self`` as ``IQCavityFeedbackCoarseGrid``. Parametrised
    over both mixins, so neither can drift from the other -- which is exactly
    what had happened: the grid mixin carried the annotation and the
    regulation mixin did not.
``test_host_is_not_imported_at_runtime``
    The annotation stays type-checking-only. The host inherits from these
    mixins, so a runtime import of it would be a cycle; the test asserts the
    module exposes no such name at runtime.


Neighbouring modules in the same directory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These sit beside the four module sections above but test different code, so
they are named here rather than documented:

``test_base.py``
    ``TestLocalFeedbackBase`` and ``TestGlobalFeedbackBase`` -- parent-station
    conformance and the cavity list of ``blond.physics.feedbacks.base``.
``test_helpers.py``
    ``TestLowPass``, ``TestIQ`` and ``TestACSSparseModel`` -- the LHC-side
    first-order solver and I/Q helpers. The module it was named after,
    ``blond.physics.feedbacks.helpers``, no longer exists: its re-export
    shims were dissolved, so these tests now import ``low_pass_filter``
    from ``blond.physics.feedbacks.beam_current``,
    ``cavity_response_sparse_matrix`` from
    ``blond.physics.feedbacks.cavity_solvers`` and the I/Q conversions from
    ``blond.physics.feedbacks.iq``. (The mucol suite's own
    ``test_helpers.py`` under ``accelerators/mucol/`` is a different module.)
``test_cavity_feedback_requires.py``
    One module-level test,
    ``test_timing_on_run_simulation_carries_own_requires``: the timing class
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
**raises** ``ValueError`` with a one-``hist_step`` tolerance. It replaced two
separate guards that used to disagree by one bin. The mucol-side consumer --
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
    first-to-last-centre distance the deleted module-level guard used.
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
    Beyond the one-bin slack the guard still fires.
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
in hand. It previously lived in ``rf_beam_current``, which gave the feedback
path the check and left every other consumer of a profile without it.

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
    window and the same charge is summed twice into the induced voltage.
    Nothing detected this before (the only clock check was ``delta_t > 0``).
    It raises rather than warns: the false-positive sweep over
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
    Pins the threshold against the one-bin ambiguity the unified guard
    removed: with the window defined as the outer-edge span, a ``delta_t``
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
    A float ``2.0`` used to reach the list assignment and die there with
    ``list indices must be integers or slices, not float``; it is coerced
    to the plain ``int`` slot 2.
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
    Duck-typed feedbacks that never declare a harmonic keep working exactly
    as before -- and do not have one grafted on.
``test_matching_feedback_harmonic_index_attaches``
    A matching pair attaches (and stays matched).
``test_list_path_sets_feedback_harmonic_index_from_position``
    The whole-list form of ``attach_cavity_feedback`` sets indexes too: a
    feedback declaring slot 2 placed at list position 1 is overwritten to
    slot 1.
``test_list_path_accepts_matching_feedback_harmonic_index``
    The matching whole-list form attaches.


Attribute visibility contracts
------------------------------

An audit of every attribute of the feedback classes (171 attributes, ten
modules) found six whose declared visibility no longer matched their real
consumers -- the three coarse-grid accessors, the reverse walk index, the
recorder width and the solver circumference -- plus
``GeneratorCurrentPIController.n_delay``, demoted the same way in the mucol
controller suite and outside the audit's count. The moves are pinned so they
cannot silently regress, and one deletion is pinned beside them.

``TestCoarseGridAccessorsAreStatedPublic``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) The
    coarse grid was read across a class boundary through private names:
    ``IQCavityFeedbackObservation`` computed the forward offset from the
    feedback's ``_rf_centers`` and ``_rf_centers_lengths``. That made them
    public API in everything but name, so the class now exposes read-only
    ``rf_centers``, ``rf_centers_lengths`` and ``forward_offset``
    properties. The storage stays private and unrenamed deliberately: the
    flat arrays are derived from ``_segments`` (the grid's source of
    truth), so a writable accessor could desync them. The tests pin that
    each property returns the stored value, that ``forward_offset`` equals
    the expression it replaced, and that all three reject assignment.
``TestForwardWalkReverseIndexIsPrivate``
    (``tests/unittests/physics/feedbacks/test_rf_center_grid.py``)
    ``reference_index_until_tracked_reverse`` was a missed underscore --
    its sibling ``_reference_index_until_tracked`` is assigned two lines
    earlier and was already private, and the only reader is the backfill
    walk's own start-index selection. Writing it between the forward
    projection and the backfill would start the counter-rotating walk at
    the wrong element. The test pins the private name and that the old
    public one is gone.
``test_len_coarse_max_is_readable_but_not_assignable``
    (``tests/unittests/handle_results/test_observables.py``) The recorder
    width is derived once in ``on_run_simulation`` and the buffers are
    allocated from it, so a later write would disagree with the arrays
    already in memory. It is now private storage behind a read-only
    property.
``test_on_wakefield_init_stores_circumference_privately``
    (``tests/unittests/physics/impedances/test_solvers.py``)
    ``MultiPassResonatorSolver.circumference`` is derived late-init state
    with a single in-class reader, now ``_circumference``. It has no
    ``__init__`` default on purpose: the attribute exists only once the
    wakefield-init hook has run, so a hand-wired solver that never got
    that hook fails loudly instead of retuning against a silent ``None``.
``TestLoopDelayIsFixedAtConstruction``
    (``tests/.../mucol/test_generator_current_controller.py``, documented
    with its module above) ``GeneratorCurrentPIController.n_delay`` is read
    exactly once, inside ``__init__``, to size the delay-line buffer, so a
    post-construction write was silently ignored. The read-only property
    makes that mistake raise.
``TestVestigialPhaseOffsetsStayDeleted``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) The
    deletion contract rather than a visibility move:
    ``_phase_offset_frwrd`` and ``_phase_offset_frwrd_next`` were
    write-only vestige -- every statement that ever mentioned them stored
    exactly ``0`` and nothing read them back. They were deleted once
    before and a later branch merge silently resurrected both writes, so
    absence is now pinned twice: as an absent *instance attribute* (which
    catches a restored constructor declaration) and as an absent *name in
    the module source* (which catches a write reintroduced anywhere else,
    ``on_run_simulation`` being where the merge put the second one).
``TestRegistrationPhaseRunningTotalStaysDeleted``
    (``tests/unittests/physics/feedbacks/test_cavity_feedback.py``) The
    feedback keeps no registration-phase bookkeeping of its own since the
    accumulated phase moved onto the segment records
    (``RFCenterSegment.accumulated_phase``). The former running total, the
    method that advanced it and the held copy of the previous passage's
    carrier are pinned absent, as instance attributes and as names in the
    module source, so the phase cannot again be tracked in two places.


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
``mucol_cav_fdbk.py``
    Not a ``pytest`` module: a standalone driver for the full muon-collider
    RCS cavity-feedback simulation. ``setup_and_run`` builds an RCS
    (``RCS1``/``RCS2``/``RCS4``) ring with per-station profiles and either the
    convolution wake (``MTW=True``) or the I/Q feedback, derives the cavity
    parameters (``Q_L``, generator current ``I_g``, detuning ``delta_omega``)
    from the working point, optionally matches the beam with the
    ``SemiEmpiricMatcher`` (``match_beam``) and runs the cycle. Run directly,
    it compares the wake and feedback runs interactively (plots from
    ``plotting.py``). The single-turn fine-grid versus resonator benchmark it
    used to carry is covered, with assertions, by
    ``TestFineGridResonatorBenchmark``.
``plotting.py``
    Interactive/diagnostic plotting helpers for the driver's observations:
    ``plot_results`` (bunch statistics of the MTW vs feedback runs),
    ``plot_ind_volt_cav_fdbk_voltage`` (induced voltage against the
    cavity-feedback voltage per station) and
    ``plot_generator_power_and_voltage`` (klystron power and antenna-voltage
    swing of a PI-feedback run) and ``plot_antenna_voltage`` (coarse-grid
    antenna-voltage evolution of a feedback instance; moved here from the
    timing class, where it was an unused debug method). Not a test module.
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

``fdbk_testing/init_distr_convol_RCS1_n_stations_1.npz``
    Cached matched initial beam distribution (``dt``/``dE`` arrays) for the
    single-station RCS1 setup, loaded by ``mucol_cav_fdbk.setup_and_run`` (via
    ``load_beam_coordinates_from_file``) to skip the expensive beam matching.
    The ``fdbk_testing/`` directory is not tracked by git; on a fresh checkout
    run ``setup_and_run(..., MTW=True, force_rematch=True)`` once to (re)create
    the cache before using the default ``force_rematch=False``.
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
