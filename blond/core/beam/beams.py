# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Beam definitions based on `BeamBaseClass`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from blond.core.backends.backend import INDEX_DTYPE, backend
from blond.core.backends.flags import BeamFlags
from blond.core.backends.mpi_distributed.callables import rms_emittance
from blond.core.backends.mpi_distributed.distributed_array import (
    DistributedArray,
    local_sizes_match,
    scatter_from_root,
)
from blond.core.backends.mpi_distributed.helpers import (
    distributed_arange,
    mpi_aware_random_generator,
    mpi_is_distributed,
    mpi_local_size,
)
from blond.core.beam.base import BeamBaseClass
from blond.core.helpers import int_from_float_with_warning
from blond.generals.cupy_.no_cupy_import import AllowPlotting
from blond.generals.plotting_ import DEFAULT_CMAP

if TYPE_CHECKING:  # pragma: no cover
    from typing import Literal

    from cupy.typing import NDArray as CupyArray  # type: ignore
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection, QuadMesh
    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.particle_types import ParticleType


class Beam(BeamBaseClass):
    """
    Initialize a beam of particles for simulation.

    The Beam class represents a collection of macro-particles that model
    the behavior of a real particle beam in an accelerator. Each macro-particle
    represents many real particles and has relative coordinates in time `dt` and
    energy `dE` space.

    Parameters
    ----------
    intensity
       The total number of real particles in the beam (beam intensity).
       This is distinct from the number of macro-particles used in the
       simulation, which is typically much smaller.
    particle_type
       The type of particle in the beam (e.g., protons, electrons).
       This determines properties like mass and charge.
    is_counter_rotating
       Whether this beam rotates in the opposite direction to the main beam.
       Default is False (co-rotating beam).
    decay_active
       Whether the intensity decays with the decay rate of
       `particle_type` during tracking. Default is False.
       Requires a particle type with a decay rate, e.g. `mu_plus`.
    """

    # Not read by the object walk: `ratio` is deprecated (it would warn) and
    # the reductions are a pass over all particles, `rms_emittance` with
    # three temporaries as long as the beam (half of a run's peak memory).
    skip_find_instances_attributes = [
        "ratio",
        "dt_min",
        "dt_max",
        "dE_min",
        "dE_max",
        "rms_emittance",
    ]

    def __init__(
        self,
        intensity: int | float,
        particle_type: ParticleType,
        is_counter_rotating: bool = False,
        decay_active: bool = False,
    ) -> None:
        super().__init__(
            intensity=intensity,
            particle_type=particle_type,
            is_counter_rotating=is_counter_rotating,
            is_distributed=mpi_is_distributed(),
            decay_active=decay_active,
        )

    def is_set_up(self) -> bool:
        """
        ``True`` of all required arrays are initialized.

        Returns
        -------
        is_set_up
            ``True`` of all required arrays are initialized.
        """
        return all(
            (
                self._dE is not None,
                self._dt is not None,
                self._flags is not None,
                self._ids is not None,
            )
        )

    def setup_beam(
        self,
        dt: NumpyArray | CupyArray,
        dE: NumpyArray | CupyArray,
        flags: NumpyArray | CupyArray | None = None,
        reference_time: float | None = None,
        reference_total_energy: float | None = None,
        mpi_mode: Literal["root-distributes", "all-ranks"] = "all-ranks",
        copy: bool = True,
    ) -> None:
        """
        Configure the beam with an initial particle distributions.

        This method sets the time (`dt`) and energy (`dE`) offsets for each macro-particle
        relative to reference values, and it also assigns status flags (`flags`) for each
        particle. It must be called before starting the simulation in order to initialize
        the particle distribution.

        The distribution of data across multiple processing units (ranks) is determined
        by the `mpi_mode` parameter. This ensures that the beam setup is appropriately
        handled for both parallel and non-parallel execution.

        Parameters
        ----------
        dt
            Time coordinates of each macro-particle relative to the reference
            time, in [s].
        dE
            Energy coordinates of each macro-particle relative to the reference
            energy, in [eV]. Must have the same length as `dt`.
        flags
            Status flags for each macro-particle (e.g., active, lost).
            If not provided, all particles are set to `ACTIVE` by default.
        reference_time
            The absolute reference time for the coordinate system,
            in [s]. Particle times `dt` are relative to
            this reference.
        reference_total_energy
            The reference total energy for the coordinate system, in [eV].
            Particle energies `dE` are relative to this reference.
        mpi_mode
            Specifies how the particle data is distributed across multiple ranks (processing
            units) in a parallel environment:

            - "root-distributes": The root node (rank 0) holds the full array and splits it
              into smaller chunks, which are then distributed to all ranks, including rank 0.
              Each rank stores its own chunk of the data. This mode is useful when loading
              large datasets (e.g., with `np.loadtxt(...)`) and distributing parts of the data
              across ranks.

            - "all-ranks": Each rank passes only its own macro-particles, its chunk
              of the beam; the beam is the union of all chunks. Use this when each rank
              can generate its share independently (e.g., random distributions drawn
              with a different random stream on each rank).
        copy
            If True (default), the beam stores copies of `dt`, `dE` and
            `flags`, so changing the passed arrays later does not move the
            particles. If False, the beam takes over arrays that already
            have the right dtype and backend, which saves memory for large
            beams. Pass False only for arrays nothing else uses afterwards,
            and never the same array for two beams.
        """
        if mpi_mode not in ("root-distributes", "all-ranks"):
            raise NameError(f"Unknown {mpi_mode=}")
        if mpi_mode == "root-distributes":
            # before moving to the backend, so no GPU holds the whole beam
            dE = scatter_from_root(dE)
            dt = scatter_from_root(dt)
            flags = scatter_from_root(flags)

        # `asarray` converts only when the dtype or backend differs
        to_backend = backend.array if copy else backend.asarray
        self._dE = DistributedArray(to_backend(dE, dtype=backend.float))
        self._dt = DistributedArray(to_backend(dt, dtype=backend.float))
        # intentionally 32 bit, this should be enough for all thinkable flags
        if flags is None:
            flags = backend.full(
                self._dt.local_size, BeamFlags.ACTIVE.value, dtype=np.int32
            )
        else:
            flags = to_backend(flags, dtype=np.int32)
        self._flags = DistributedArray(flags)
        # global checks, so that a bad input fails on all ranks together
        assert local_sizes_match(self._dt, self._dE, self._flags), (
            "dt, dE and flags differ in length on at least one rank"
        )
        if self._flags.global_size:
            flags_max = self._flags.max()
            assert flags_max <= BeamFlags.ACTIVE.value, f"{flags_max=}"

        if reference_time is not None:
            self.reference.time = reference_time
        if reference_total_energy is not None:
            self.reference.total_energy = reference_total_energy

        # chunks are in rank order, so the ids are 0, 1, ... in both modes
        self._ids: DistributedArray = distributed_arange(
            self._dt.local_size, dtype=INDEX_DTYPE
        )

    @property
    def ratio(self) -> float:
        """
        Number of real particles represented by each macro-particle.

        This is the ratio of the total beam intensity (real particles) to the
        number of macro-particles in the simulation. For example, if the beam
        has 1e11 real particles and 1e6 macro-particles, each macro-particle
        represents 1e5 real particles.

        Returns
        -------
        ratio
            The number of real particles per macro-particle.
        """
        warnings.warn(
            "`ratio` might be removed in future.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._ratio

    @property
    def dt_min(self) -> float:
        """
        Minimum time coordinate among all macro-particles in the beam in [s].

        Returns
        -------
        dt_min
            Earliest time position in [s], relative to the reference time.
        """
        return self._dt.min()

    @property
    def dt_max(self) -> float:
        """
        Maximum time coordinate among all macro-particles in the beam in [s].

        Returns
        -------
        dt_max
            Latest time position in [s], relative to the reference time.
        """
        return self._dt.max()

    @property
    def dE_min(self) -> float:
        """
        Minimum energy coordinate among all macro-particles in the beam in [eV].

        Returns
        -------
        dE_min
            Lowest energy in [eV], relative to the reference energy.
        """
        return self._dE.min()

    @property
    def dE_max(self) -> float:
        """
        Maximum energy coordinate among all macro-particles in the beam in [eV].

        Returns
        -------
        dE_max
            Highest energy in [eV], relative to the reference energy.
        """
        return self._dE.max()

    @property
    def rms_emittance(self):
        """
        Calculate the Root-Mean-Square emittance of the beam.

        Returns
        -------
        rms_emittance
            The Root-Mean-Square emittance in [s eV] of the beam.
        """
        return rms_emittance(dt=self._dt, dE=self._dE)

    @property
    def common_array_size(self) -> int:
        """
        Total number of macro-particles in the beam regardless of `flags` state.

        This property returns the size of the particle arrays (`dt`, `dE`, `flags`).
        For distributed beams, this accounts for particles across all processes.

        Returns
        -------
        common_array_size
            The number of macro-particles being tracked in the simulation.

        Notes
        -----
        Particles that are labeled LOST will be nevertheless counted,
        as they still exist in the array.
        """
        return self._dt.global_size

    def plot_hist2d(self, **kwargs) -> QuadMesh:
        """
        Plot a 2D histogram of the beam distribution.

        Creates a visualization showing the distribution of macro-particles in
        the time-energy distribution (`dt` vs `dE`). This is useful for visualizing
        the beam shape, density, and any structures in the distribution.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments passed to ``matplotlib.pyplot.hist2d``.
            Common options include:
            - bins: number of bins (default: 256)
            - cmap: colormap (default: ``DEFAULT_CMAP``, i.e. 'turbo')
            - range: data range [[xmin, xmax], [ymin, ymax]]

        Returns
        -------
        image
            `matplotlib.collections.QuadMesh` object.

        Notes
        -----
        The x-axis represents time `dt` and the y-axis represents energy `dE`.
        """
        if self._dt is None or self._dE is None:
            raise ValueError(
                "Beam `dt` and `dE` coordinates are not initialized!"
            )
        if "cmap" not in kwargs:
            kwargs["cmap"] = DEFAULT_CMAP
        if "bins" not in kwargs:
            kwargs["bins"] = 256
        if mpi_is_distributed():
            warnings.warn(
                "Plotting MPI single node distribution only.",
                UserWarning,
                stacklevel=2,
            )
        with AllowPlotting():  # handles Cupy arrays gracefully
            counts, xedges, yedges, image = plt.hist2d(
                self._dt.array_local, self._dE.array_local, **kwargs
            )
        return image

    def plot_scatter(self, ax: Axes | None = None, **kwargs) -> PathCollection:
        """
        Scatter-plot of beam coordinates.

        Parameters
        ----------
        ax
            Pyplot axis object, for example ``ax = plt.gca()``.
        **kwargs
            Keyword arguments for ``matplotlib.pyplot.scatter``.

        Returns
        -------
        scatter_path_collection
            The `PathCollection` of the scatter plot.
        """
        if ax is None:
            ax = plt.gca()
        if self._dt is None or self._dE is None:
            raise ValueError(
                "Beam `dt` and `dE` coordinates are not initialized!"
            )
        if mpi_is_distributed():
            warnings.warn(
                "Plotting MPI single node distribution only.",
                UserWarning,
                stacklevel=2,
            )
        with AllowPlotting():  # handles Cupy arrays gracefully
            scat = ax.scatter(
                self._dt.array_local, self._dE.array_local, **kwargs
            )

        return scat

    def plot_hist(self, axis=0, **kwargs) -> None:
        """
        Plot a 1D histogram of beam coordinates along a single axis.

        Creates a histogram showing the distribution of macro-particles projected
        onto either the time axis or the energy axis.

        Parameters
        ----------
        axis
            Which coordinate to plot:
            - 0: Plot time coordinate `dt` distribution
            - 1: Plot energy coordinate `dE` distribution
            Default is 0 (time).
        **kwargs
            Additional keyword arguments passed to ``matplotlib.pyplot.hist``.
            Common options include:
            - bins: number of bins (default: 256)
            - range: data range (min, max)
            - density: if True, normalize to form a probability density
        """
        if self._dt is None or self._dE is None:
            raise ValueError(
                "Beam `dt` and `dE` coordinates are not initialized!"
            )
        if "bins" not in kwargs:
            kwargs["bins"] = 256
        if mpi_is_distributed():
            warnings.warn(
                "Plotting MPI single node distribution only.",
                UserWarning,
                stacklevel=2,
            )
        if axis == 0:
            xs = self._dt.array_local
        elif axis == 1:
            xs = self._dE.array_local
        else:
            raise ValueError(f"{axis=}")

        with AllowPlotting():  # handles Cupy arrays gracefully
            plt.hist(xs, **kwargs)

    @staticmethod
    def simple_gaussian(
        n_macroparticles: int,
        intensity: int | float,
        particle_type: ParticleType,
        dt_scale: float,
        dE_scale: float,
        dE_offset: float = 0.0,
        dt_offset: float = 0.0,
        seed: int | None = None,
        reference_time: float | None = None,
        reference_total_energy: float | None = None,
        is_counter_rotating: bool = False,
        backend_dependent_random_numbers: bool = False,
        decay_active: bool = False,
    ) -> Beam:
        """
        Generate a beam with gaussian macro-particle positions.

        Parameters
        ----------
        n_macroparticles
            Number of macroparticles that will be generated by the random
            generator.
        intensity
           The total number of real particles in the beam (beam intensity).
           This is distinct from the number of macro-particles used in the
           simulation, which is typically much smaller.
        particle_type
           The type of particle in the beam (e.g., protons, electrons).
           This determines properties like mass and charge.
        dt_scale
            Scale of the beam in time direction,
            see `numpy.random.standard_normal`.
        dE_scale
            Scale of the beam in energy direction,
            see `numpy.random.standard_normal`.
        dE_offset
            Offset of the particle distribution, in [s].
        dt_offset
            Offset of the particle distributiion, in [eV].
        seed
            Random seed.
            ``None`` will generete a different beam distribution on each run.
            An integer, e.g. ``1``, will always yield the same random
            coordinates.
        reference_time
            The absolute reference time for the coordinate system,
            in [s]. Particle times `dt` are relative to
            this reference.
        reference_total_energy
            The reference total energy for the coordinate system, in [eV].
            Particle energies `dE` are relative to this reference.
        is_counter_rotating
           Whether this beam rotates in the opposite direction to the main beam.
           Default is False (co-rotating beam).
        backend_dependent_random_numbers
            If False (default), the same seed gives the same beam on every
            backend, as the random numbers are drawn on the CPU. If True, a
            GPU backend draws them directly on the GPU, which is faster and
            needs no host memory for the beam, but the same seed then gives a
            different beam than on the CPU.
        decay_active
            Whether the intensity decays with the decay rate of
            `particle_type` during tracking. Default is False.

        Returns
        -------
        beam
            A beam that is ready to be used in a simulation.

        Examples
        --------
        >>> from blond import Beam, proton
        >>> beam = Beam.simple_gaussian(
        ...     n_macroparticles=10_000,
        ...     intensity=1e10,
        ...     particle_type=proton,
        ...     dt_scale=1e-9,
        ...     dE_scale=1e9,
        ...     dE_offset=0.5e9,
        ...     dt_offset=0.5e-9,
        ... )
        """
        local_size = mpi_local_size(
            int_from_float_with_warning(
                n_macroparticles, warning_stacklevel=2
            ),
            warning_hint="n_macroparticles",
        )
        dts = (
            mpi_aware_random_generator(
                seed=seed,
                backend_dependent_random_numbers=(
                    backend_dependent_random_numbers
                ),
            ).standard_normal(size=local_size)
            * dt_scale
            + dt_offset
        )
        dEs = (
            mpi_aware_random_generator(
                seed=None if seed is None else seed + 1,
                backend_dependent_random_numbers=(
                    backend_dependent_random_numbers
                ),
            ).standard_normal(size=local_size)
            * dE_scale
            + dE_offset
        )
        beam = Beam(
            intensity=intensity,
            particle_type=particle_type,
            is_counter_rotating=is_counter_rotating,
            decay_active=decay_active,
        )
        beam.setup_beam(
            dt=dts,
            dE=dEs,
            mpi_mode="all-ranks",
            reference_time=reference_time,
            reference_total_energy=reference_total_energy,
            copy=False,  # fresh arrays, a copy would double the memory
        )
        return beam


class ProbeBeam(Beam):
    """
    Create a test beam for probing simulation dynamics.

    A ProbeBeam is a special beam type, designed for testing and
    analysis purposes.

    At least one of `dt` or `dE` must be provided. If only one is given,
    the other coordinate is automatically set to zero for all particles.

    Parameters
    ----------
    particle_type
        The type of particle in the beam (e.g., protons, electrons).
        This determines properties like mass and charge.
    dt
        Time coordinates for the macro-particles, in [s].
        If only `dt` is provided, `dE` will be set to zeros.
        If neither `dt` nor `dE` is provided, an error is raised.
    dE
        Energy coordinates for the macro-particles, in [eV].
        If only `dE` is provided, dt will be set to zeros.
        If neither `dt` nor `dE` is provided, an error is raised.
    reference_time
        The reference time for the coordinate system, in [s].
    reference_total_energy
        The reference total energy for the coordinate system, in [eV].
    intensity
        The beam intensity (number of real particles). Default is 0,
        meaning no collective effects.

    Raises
    ------
    ValueError
        If neither `dt` nor `dE` is provided.
    """

    def __init__(
        self,
        particle_type: ParticleType,
        dt: NumpyArray | None = None,
        dE: NumpyArray | None = None,
        reference_time: float | None = None,
        reference_total_energy: float | None = None,
        intensity: float = 0,
    ) -> None:
        super().__init__(
            intensity=intensity,
            particle_type=particle_type,
        )
        if dt is not None and dE is not None:
            pass
        elif (dE is None) and (dt is None):
            raise ValueError("dE or dt must be given!")
        elif dt is not None:
            dE = backend.zeros_like(dt)
        elif dE is not None:
            dt = backend.zeros_like(dE)
        else:
            raise RuntimeError(
                f"{dE=} {dt=}"
            )  # pragma: no cover Not Reachable

        self.setup_beam(
            dt=dt,
            dE=dE,
            reference_time=reference_time,
            reference_total_energy=reference_total_energy,
        )


class EmptyBeam(Beam):
    """
    Create a beam without `dt`, `dE` coordinates for probing simulation dynamics.

    A EmptyBeam is a special beam type, designed for testing and
    analysis purposes.

    Parameters
    ----------
    particle_type
        The type of particle in the beam (e.g., protons, electrons).
        This determines properties like mass and charge.
    reference_time
        The reference time for the coordinate system, in [s].
    reference_total_energy
        The reference total energy for the coordinate system, in [eV].
    intensity
        The beam intensity (number of real particles). Default is 0,
        meaning no collective effects.
    """

    def __init__(
        self,
        particle_type: ParticleType,
        reference_time: float | None = None,
        reference_total_energy: float | None = None,
        intensity: float = 0,
    ) -> None:
        super().__init__(
            intensity=intensity,
            particle_type=particle_type,
        )
        self.setup_beam(
            dt=backend.zeros(0),
            dE=backend.zeros(0),
            reference_time=reference_time,
            reference_total_energy=reference_total_energy,
        )
