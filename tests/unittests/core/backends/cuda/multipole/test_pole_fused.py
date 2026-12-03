"""The fused far field (prototype) against `wake_from_pole_residue`.

`wake_from_pole_residue_fused` must reproduce the kernel, voltage and
hand-over state, call after call, on the grids of the GEMM path's tests,
with any pole count (also below and across the groups of 32 poles) and
with many chunks (the stitch between blocks).
"""

from unittest import mock

import numpy as np
import pytest

from blond.testing.backend_testing import (
    BLonDTestCase,
    skip_if_cuda_unusable,
)

from .test_pole_gemm import BIN_DT, _grid, _poles


@pytest.mark.cupy
class TestPoleFused(BLonDTestCase):
    """The fused far field equals `CudaSpecials.wake_from_pole_residue`."""

    def setUp(self) -> None:
        skip_if_cuda_unusable(self)
        import cupy as cp

        from blond.core.backends.cuda.callables import CudaSpecials
        from blond.core.backends.cuda.multipole import pole_fused

        self.cp = cp
        self.specials = CudaSpecials
        self.pole_fused = pole_fused

    def _check(self, offsets, n_poles, seed, use_graph=True):
        cp = self.cp
        rng = np.random.default_rng(seed)
        poles, residues, signs = _poles(rng, n_poles)
        plan = self.pole_fused.pole_fused_plan(
            bin_offsets=offsets,
            poles=cp.asarray(poles, dtype=np.complex128),
            residues=cp.asarray(residues, dtype=np.complex128),
            counterrotating_pole_signs=cp.asarray(signs),
            bin_dt=BIN_DT,
            use_graph=use_graph,
        )
        self.assertIsNotNone(plan)
        states_in = rng.normal(size=n_poles) + 1j * rng.normal(size=n_poles)
        kernel_states = cp.asarray(states_in)
        fused_states = cp.asarray(states_in)
        for call_i in range(3):
            carried_lag = float(rng.choice([1.0, 1.4, 2.0, 7.3, 300.0, 4e6]))
            call = {
                "carried_charge": cp.asarray([rng.normal()]),
                "carried_is_counterrotating": bool(rng.random() < 0.5),
                "state_lag_dt": (carried_lag - 1.0) * BIN_DT,
                "carried_lag_dt": carried_lag * BIN_DT,
                "is_counterrotating_beam": bool(rng.random() < 0.5),
                "factor": float(rng.uniform(0.5, 2.0)),
            }
            profile = cp.asarray(rng.random(len(offsets)) * 1e3)
            expected = cp.zeros(len(offsets))
            self.specials.wake_from_pole_residue(
                profile_time=cp.asarray(3e-6 + offsets * BIN_DT),
                profile=profile,
                poles=cp.asarray(poles, dtype=np.complex128),
                residues=cp.asarray(residues, dtype=np.complex128),
                counterrotating_pole_signs=cp.asarray(signs),
                bin_dt=BIN_DT,
                states=kernel_states,
                voltage=expected,
                voltage_threaded=cp.zeros((1, len(offsets))),
                **call,
            )
            voltage = cp.full(len(offsets), np.nan)
            self.pole_fused.wake_from_pole_residue_fused(
                plan=plan,
                profile=profile,
                states=fused_states,
                voltage=voltage,
                **call,
            )
            expected = cp.asnumpy(expected)
            scale = float(np.max(np.abs(expected)))
            np.testing.assert_allclose(
                cp.asnumpy(voltage),
                expected,
                rtol=1e-9,
                atol=1e-9 * scale,
                err_msg=f"{call_i=}",
            )
            reference_states = cp.asnumpy(kernel_states)
            np.testing.assert_allclose(
                cp.asnumpy(fused_states),
                reference_states,
                rtol=1e-9,
                atol=1e-9 * float(np.max(np.abs(reference_states))),
                err_msg=f"states {call_i=}",
            )

    def test_bunches_with_gaps(self) -> None:
        rng = np.random.default_rng(1)
        self._check(_grid(rng, 20, 128, 128), n_poles=37, seed=2)

    def test_partial_last_run(self) -> None:
        rng = np.random.default_rng(3)
        self._check(_grid(rng, 9, 64, 23), n_poles=21, seed=4)

    def test_single_run(self) -> None:
        self._check(np.arange(700), n_poles=24, seed=5)

    def test_single_bin(self) -> None:
        self._check(np.arange(1), n_poles=20, seed=6)

    def test_one_pole(self) -> None:
        rng = np.random.default_rng(14)
        self._check(_grid(rng, 50, 32, 32), n_poles=1, seed=15)

    def test_many_chunks_lhc_like(self) -> None:
        """32-bin bunches, many chunks of the stitch, poles over groups."""
        rng = np.random.default_rng(16)
        for n_poles in (32, 33, 100):
            with self.subTest(n_poles=n_poles):
                self._check(_grid(rng, 300, 32, 32), n_poles=n_poles, seed=17)

    def test_short_tiles(self) -> None:
        rng = np.random.default_rng(18)
        self._check(_grid(rng, 300, 16, 9), n_poles=22, seed=19)

    def test_plain_launches(self) -> None:
        rng = np.random.default_rng(20)
        self._check(
            _grid(rng, 40, 64, 40), n_poles=29, seed=21, use_graph=False
        )

    def test_small_chunks(self) -> None:
        """The 1024-bin chunks of GPUs with less shared memory."""
        with mock.patch.object(self.pole_fused, "_FUSED_CHUNK_BINS", (1024,)):
            rng = np.random.default_rng(22)
            self._check(_grid(rng, 200, 32, 32), n_poles=45, seed=23)
