#!/usr/bin/env python3
# Based on LALSimulation IMRPhenomTPHM: Copyright (C) 2020 Hector Estelles.
# LAL-free Python port and changes: Copyright (C) 2026 Neil Cornish.
# SPDX-License-Identifier: GPL-2.0-or-later
# Distributed without warranty; see the GNU GPL for details.
"""Numerical-precession driver for the LAL-free IMRPhenomTPHM port.

The implementation follows ``IMRPhenomTPHM_Precession.c``.  The ten evolved
variables are ``(Lhat, S1, S2, gamma)`` in total-mass units.  The aligned-spin
IMRPhenomT 2,2 frequency supplies the orbital velocity. The Python path uses
DOP853 with SciPy's tableau and error controller, compiled when Numba is
available. SciPy's integrator is retained as a fallback and reference.

Only the physically consistent branch is implemented here.  The deliberately
cadence-dependent conventions retained by the C code's LAL-compatibility mode
remain a validation feature of the C implementation, not the Python default.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.integrate import DOP853, solve_ivp

from phenomt22 import _omega22_jit, final_spin_2017, qnm_fring22
import phenomthm_fits as fits

try:
    from numba import config as _numba_config, njit
    _COMPILED_SOLVE = not _numba_config.DISABLE_JIT
except ImportError:  # pragma: no cover - NumPy fallback is still supported.
    _COMPILED_SOLVE = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


_DEFAULT_ATOL = 1.0e-11
_DEFAULT_RTOL = 1.0e-11
_DEFAULT_INITIAL_STEP = 1.0


def _spin_tuple(spin: Sequence[float], name: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in spin)
    if len(values) != 3:
        raise ValueError(f"{name} must contain three components")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    if np.linalg.norm(values) > 1.0 + 1.0e-12:
        raise ValueError(f"{name} must have magnitude no greater than one")
    return values


@dataclass(frozen=True)
class PrecessionConfig:
    """Spin vectors and numerical controls at the reference source time.

    ``tau_ref`` is measured in total-mass units relative to the 2,2 amplitude
    peak.  The spin vectors are dimensionless and are specified in the L0
    frame, where ``Lhat=(0,0,1)`` at ``tau_ref``.
    """

    chi1: tuple[float, float, float]
    chi2: tuple[float, float, float]
    tau_ref: float
    absolute_tolerance: float = _DEFAULT_ATOL
    relative_tolerance: float = _DEFAULT_RTOL
    initial_step: float = _DEFAULT_INITIAL_STEP

    @classmethod
    def from_spins(
        cls,
        chi1: Sequence[float],
        chi2: Sequence[float],
        tau_ref: float,
        *,
        absolute_tolerance: float = _DEFAULT_ATOL,
        relative_tolerance: float = _DEFAULT_RTOL,
        initial_step: float = _DEFAULT_INITIAL_STEP,
    ) -> "PrecessionConfig":
        return cls(
            _spin_tuple(chi1, "chi1"),
            _spin_tuple(chi2, "chi2"),
            float(tau_ref),
            float(absolute_tolerance),
            float(relative_tolerance),
            float(initial_step),
        )

    def validate(self) -> None:
        _spin_tuple(self.chi1, "chi1")
        _spin_tuple(self.chi2, "chi2")
        if not math.isfinite(self.tau_ref) or self.tau_ref > 0.0:
            raise ValueError("tau_ref must be finite and no later than the 2,2 peak")
        if self.absolute_tolerance <= 0.0 or self.relative_tolerance <= 0.0:
            raise ValueError("ODE tolerances must be positive")
        if self.initial_step <= 0.0:
            raise ValueError("initial_step must be positive")


@dataclass(frozen=True)
class PrecessionSummary:
    final_spin: float
    aligned_final_spin_at_peak: float
    ringdown_alpha_slope: float
    alpha_reference: float
    gamma_reference: float
    j_frame_x: np.ndarray
    j_frame_y: np.ndarray
    j_frame_z: np.ndarray


@dataclass(frozen=True)
class PrecessionRotation:
    """Rotation factors with no sampled Euler alpha or beta angles."""

    alpha_factor: np.ndarray
    cos_half_beta: np.ndarray
    sin_half_beta: np.ndarray
    gamma_factor: np.ndarray


@dataclass(frozen=True)
class PrecessionTrajectory:
    tau: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    summary: PrecessionSummary
    rotation: PrecessionRotation | None = None


@dataclass(frozen=True)
class _PrecessionSamples:
    tau: np.ndarray
    lhat: np.ndarray
    gamma: np.ndarray
    peak_lhat: np.ndarray
    peak_gamma: float
    summary: PrecessionSummary


def _spin_dot_3pn(x: float) -> float:
    return 1.5 - x - 0.5 * x * x


def _spin_dot_5pn(x: float) -> float:
    x2 = x * x
    return 9.0 / 8.0 - x / 2.0 + 7.0 * x2 / 12.0 - 7.0 * x2 * x / 6.0 - x2 * x2 / 24.0


def _spin_dot_7pn(x: float) -> float:
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    x5 = x4 * x
    x6 = x3 * x3
    return x6 / 48.0 - 3.0 * x5 / 8.0 - 39.0 * x4 / 16.0 - 23.0 * x3 / 6.0 + 181.0 * x2 / 16.0 - 51.0 * x / 8.0 + 27.0 / 16.0


def _orbital_l_magnitude(eta: float, velocity: float) -> float:
    v2 = velocity * velocity
    l1 = 1.5 + eta / 6.0
    l2 = 27.0 / 8.0 - 19.0 * eta / 8.0 + eta * eta / 24.0
    return eta / velocity * (1.0 + l1 * v2 + l2 * v2 * v2)


@njit(cache=True)
def _precession_rhs_into(
    tau: float,
    state: np.ndarray,
    eta: float,
    carrier_coeffs: np.ndarray,
    spin_coefficients: np.ndarray,
    frame_x: np.ndarray,
    frame_y: np.ndarray,
    frame_z: np.ndarray,
    derivative: np.ndarray,
) -> None:
    omega22 = _omega22_jit(tau, eta, carrier_coeffs)
    if not math.isfinite(omega22) or omega22 <= 0.0:
        raise FloatingPointError("non-positive carrier frequency in precession ODE")
    velocity = (0.5 * omega22) ** (1.0 / 3.0)
    v2 = velocity * velocity
    v3 = v2 * velocity
    v5 = v3 * v2
    v6 = v3 * v3
    v7 = v5 * v2
    v9 = v6 * v3
    s13, s15, s17, s23, s25, s27 = spin_coefficients
    factor1 = s13 * v5 + s15 * v7 + s17 * v9
    factor2 = s23 * v5 + s25 * v7 + s27 * v9
    dot1 = state[0] * state[3] + state[1] * state[4] + state[2] * state[5]
    dot2 = state[0] * state[6] + state[1] * state[7] + state[2] * state[8]
    orbital_l = eta / velocity * (
        1.0 + (1.5 + eta / 6.0) * v2
        + (27.0 / 8.0 - 19.0 * eta / 8.0 + eta * eta / 24.0) * v2 * v2
    )
    for axis in range(3):
        following = (axis + 1) % 3
        preceding = (axis + 2) % 3
        lx_s1 = state[following] * state[preceding + 3] - state[preceding] * state[following + 3]
        lx_s2 = state[following] * state[preceding + 6] - state[preceding] * state[following + 6]
        s1_x_s2 = state[following + 3] * state[preceding + 6] - state[preceding + 3] * state[following + 6]
        derivative[axis + 3] = factor1 * lx_s1 + v6 * (-0.5 * s1_x_s2 - 1.5 * dot2 * lx_s1)
        derivative[axis + 6] = factor2 * lx_s2 + v6 * (0.5 * s1_x_s2 - 1.5 * dot1 * lx_s2)
    projection = 0.0
    for axis in range(3):
        derivative[axis] = -(derivative[axis + 3] + derivative[axis + 6]) / orbital_l
        projection += state[axis] * derivative[axis]
    for axis in range(3):
        derivative[axis] -= projection * state[axis]
    lx = ly = lz = dlx = dly = 0.0
    for axis in range(3):
        lx += state[axis] * frame_x[axis]
        ly += state[axis] * frame_y[axis]
        lz += state[axis] * frame_z[axis]
        dlx += derivative[axis] * frame_x[axis]
        dly += derivative[axis] * frame_y[axis]
    transverse2 = lx * lx + ly * ly
    derivative[9] = -lz * (lx * dly - ly * dlx) / transverse2 if transverse2 > 1.0e-24 else 0.0


@njit(cache=True)
def _precession_rhs(tau, state, eta, carrier_coeffs, spin_coefficients, frame_x, frame_y, frame_z):
    derivative = np.empty(10, dtype=np.float64)
    _precession_rhs_into(tau, state, eta, carrier_coeffs, spin_coefficients,
                         frame_x, frame_y, frame_z, derivative)
    return derivative


def _dop853_tableau():
    names = ("A", "B", "C", "E3", "E5", "A_EXTRA", "C_EXTRA", "D")
    shapes = ((12, 12), (12,), (12,), (13,), (13,), (3, 16), (3,), (4, 16))
    arrays = tuple(getattr(DOP853, name, None) for name in names)
    if any(np.shape(arr) != shape for arr, shape in zip(arrays, shapes)):
        return None
    return tuple(np.ascontiguousarray(arr, dtype=np.float64) for arr in arrays)


_DOP853_TABLEAU = _dop853_tableau()


@njit(cache=True, inline="always")
def _rk_stage_state(y, h, k, weights, count, output):
    for j in range(y.size):
        increment = 0.0
        for i in range(count):
            increment += weights[i] * k[i, j]
        output[j] = y[j] + h * increment


@njit(cache=True)
def _dop853_precession_segment(start, stop, initial, first_step, rtol, atol,
                               eta, carrier_coeffs, spin_coefficients, frame, tableau):
    """Run the DOP853 stages, controller, and dense extension without Python callbacks."""

    a, b, c, e3, e5, extra_a, extra_c, d = tableau
    frame_x, frame_y, frame_z = frame
    t = start
    y = initial.copy()
    trial = np.empty_like(y)
    extension = np.empty_like(y)
    k = np.empty((16, y.size))
    direction = 1.0 if stop > start else -1.0
    step = first_step
    accepted = 0
    times = np.empty(257)
    dense = np.empty((256, 8, y.size))
    times[0] = start
    _precession_rhs_into(t, y, eta, carrier_coeffs, spin_coefficients, frame_x, frame_y, frame_z, k[0])
    nfev = 1
    while t != stop:
        min_step = 10.0 * abs(np.nextafter(t, direction * np.inf) - t)
        step = max(step, min_step)
        retried = False
        while step >= min_step:
            target = t + direction * step
            if direction * (target - stop) > 0.0:
                target = stop
            h = target - t
            for i in range(1, 12):
                _rk_stage_state(y, h, k, a[i], i, trial)
                _precession_rhs_into(t + c[i] * h, trial, eta, carrier_coeffs,
                                     spin_coefficients, frame_x, frame_y, frame_z, k[i])
            _rk_stage_state(y, h, k, b, 12, trial)
            _precession_rhs_into(target, trial, eta, carrier_coeffs, spin_coefficients,
                                 frame_x, frame_y, frame_z, k[12])
            nfev += 12

            # DOP853's blended fifth-/third-order local error norm.
            sq5 = sq3 = 0.0
            for j in range(y.size):
                err5 = err3 = 0.0
                for i in range(13):
                    err5 += e5[i] * k[i, j]
                    err3 += e3[i] * k[i, j]
                scale = atol + rtol * max(abs(y[j]), abs(trial[j]))
                sq5 += (err5 / scale)**2
                sq3 += (err3 / scale)**2
            denom = sq5 + 0.01 * sq3
            error = abs(h) * sq5 / math.sqrt(denom * y.size) if denom > 0.0 else denom
            if not math.isfinite(error):
                return times[:accepted + 1], dense[:accepted], nfev, False
            if error < 1.0:
                growth = min(10.0, 0.9 * error**(-1.0 / 8.0)) if error > 0.0 else 10.0
                step = abs(h) * (min(1.0, growth) if retried else growth)
                break
            step = abs(h) * max(0.2, 0.9 * error**(-1.0 / 8.0))
            retried = True
        else:
            return times[:accepted + 1], dense[:accepted], nfev, False

        if accepted == dense.shape[0]:
            bigger_dense = np.empty((2 * accepted, 8, y.size))
            bigger_times = np.empty(2 * accepted + 1)
            bigger_dense[:accepted] = dense
            bigger_times[:accepted + 1] = times
            dense, times = bigger_dense, bigger_times
        # Form the continuous extension while the accepted stages are in k.
        dense[accepted, 0] = y
        for i in range(13, 16):
            _rk_stage_state(y, h, k, extra_a[i - 13], i, extension)
            _precession_rhs_into(t + extra_c[i - 13] * h, extension, eta, carrier_coeffs,
                                 spin_coefficients, frame_x, frame_y, frame_z, k[i])
        nfev += 3
        for j in range(y.size):
            delta = trial[j] - y[j]
            dense[accepted, 1, j] = delta
            dense[accepted, 2, j] = h * k[0, j] - delta
            dense[accepted, 3, j] = 2.0 * delta - h * (k[12, j] + k[0, j])
            for i in range(4):
                coefficient = 0.0
                for s in range(16):
                    coefficient += d[i, s] * k[s, j]
                dense[accepted, i + 4, j] = h * coefficient
        k[0] = k[12]
        y[:] = trial
        t = target
        accepted += 1
        times[accepted] = t
    return times[:accepted + 1], dense[:accepted], nfev, True


@njit(cache=True)
def _sample_dop853_dense(times, dense, indices, queries):
    out = np.empty((dense.shape[2], queries.size))
    for i, index in enumerate(indices):
        x = (queries[i] - times[index]) / (times[index + 1] - times[index])
        for j in range(out.shape[0]):
            value = 0.0
            for k in range(7, 0, -1):
                value = (value + dense[index, k, j]) * (x if k % 2 else 1.0 - x)
            out[j, i] = dense[index, 0, j] + value
    return out


@dataclass(frozen=True)
class _DOP853Segment:
    t: np.ndarray
    dense: np.ndarray
    nfev: int

    def sol(self, tau):
        q = np.asarray(tau, dtype=np.float64)
        queries = np.atleast_1d(q)
        sign = 1.0 if self.t[-1] > self.t[0] else -1.0
        indices = np.searchsorted(sign * self.t, sign * queries) - 1
        out = _sample_dop853_dense(self.t, self.dense, np.clip(indices, 0, self.t.size - 2), queries)
        return out[:, 0] if q.ndim == 0 else out


def _solve_precession_segment_scipy(config, stop, initial, eta, carrier_coeffs, spin_coefficients, frame):
    def rhs(time, state):
        return _precession_rhs(time, state, eta, carrier_coeffs, spin_coefficients, *frame)

    result = solve_ivp(
        rhs, (config.tau_ref, stop), initial, method="DOP853", dense_output=True,
        rtol=config.relative_tolerance, atol=config.absolute_tolerance,
        first_step=min(config.initial_step, abs(stop - config.tau_ref)),
    )
    if not result.success or result.sol is None:
        raise RuntimeError(f"precession integration failed: {result.message}")
    return result


def _solve_precession_segment(config, stop, initial, eta, carrier_coeffs, spin_coefficients, frame):
    rtol, atol = config.relative_tolerance, config.absolute_tolerance
    # SciPy adjusts rtol below this floor. Leave that case to its validator.
    if (
        _COMPILED_SOLVE and _DOP853_TABLEAU is not None
        and 100 * np.finfo(float).eps <= rtol < np.inf
        and math.isfinite(atol) and math.isfinite(config.initial_step)
    ):
        t, dense, nfev, ok = _dop853_precession_segment(
            config.tau_ref, stop, initial, min(config.initial_step, abs(stop - config.tau_ref)),
            rtol, atol, eta, carrier_coeffs, spin_coefficients, frame, _DOP853_TABLEAU,
        )
        if ok:
            return _DOP853Segment(t, dense, nfev)
    return _solve_precession_segment_scipy(config, stop, initial, eta, carrier_coeffs, spin_coefficients, frame)


def _initial_state(carrier, config: PrecessionConfig) -> np.ndarray:
    m1m = carrier.m1 / carrier.total_mass
    m2m = carrier.m2 / carrier.total_mass
    state = np.empty(10, dtype=np.float64)
    state[:3] = (0.0, 0.0, 1.0)
    state[3:6] = m1m * m1m * np.asarray(config.chi1)
    state[6:9] = m2m * m2m * np.asarray(config.chi2)
    state[9] = 0.0
    return state


def _build_j_frame(carrier, config: PrecessionConfig, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    velocity = math.cbrt(0.5 * carrier.mode22.omega22(config.tau_ref))
    lmag = _orbital_l_magnitude(carrier.eta, velocity)
    jz = state[3:6] + state[6:9]
    jz = jz.copy()
    jz[2] += lmag
    jz /= np.linalg.norm(jz)

    projection = jz[2]
    jx = np.array(
        (-projection * jz[0], -projection * jz[1], 1.0 - projection * jz[2]),
        dtype=np.float64,
    )
    norm = np.linalg.norm(jx)
    if not math.isfinite(norm) or norm <= np.finfo(np.float64).tiny:
        jx[:] = (1.0, 0.0, 0.0)
    else:
        jx /= norm
    jy = np.cross(jz, jx)
    jy /= np.linalg.norm(jy)
    return jx, jy, jz


def _unwrap_near(angle: float, reference: float) -> float:
    return reference + math.remainder(angle - reference, 2.0 * math.pi)


def _ringdown_alpha_slope(final_spin: float, final_mass: float) -> float:
    slope = 2.0 * math.pi * (
        qnm_fring22(final_spin) - fits.evaluate_QNMfit_fring21(final_spin)
    ) / final_mass
    return -slope if final_spin < 0.0 else slope


def _final_spin(carrier, peak_state: np.ndarray) -> tuple[float, float]:
    lhat = peak_state[:3] / np.linalg.norm(peak_state[:3])
    spin1 = peak_state[3:6]
    spin2 = peak_state[6:9]
    m1m = carrier.m1 / carrier.total_mass
    m2m = carrier.m2 / carrier.total_mass
    norm1 = m1m * m1m
    norm2 = m2m * m2m
    s1_l = float(np.dot(spin1, lhat))
    s2_l = float(np.dot(spin2, lhat))
    spin_perp = spin1 - s1_l * lhat + spin2 - s2_l * lhat
    aligned = final_spin_2017(carrier.eta, s1_l / norm1, s2_l / norm2)
    final = math.copysign(math.hypot(float(np.linalg.norm(spin_perp)), aligned), aligned)
    return float(np.clip(final, -1.0 + 1.0e-12, 1.0 - 1.0e-12)), aligned


class PrecessionEvolution:
    """Retain the DOP853 continuous solution and accepted integration mesh.

    A backward solve is added/extended only when needed. No spline is fitted
    to accepted endpoints; an instance belongs to one fixed source model.
    """

    def __init__(self, carrier, config: PrecessionConfig):
        self.carrier, self.config = carrier, config
        self.forward = self.backward = None

    def _integrate(self, stop, solve):
        config = self.config
        if stop == config.tau_ref:
            return None
        cached = self.backward if stop < config.tau_ref else self.forward
        if cached is not None and min(cached.t[0], cached.t[-1]) <= stop <= max(cached.t[0], cached.t[-1]):
            return cached
        solution = solve()
        if stop < config.tau_ref:
            self.backward = solution
        else:
            self.forward = solution
        return solution

    def evaluate(
        self, tau: Sequence[float] | np.ndarray, *, include_rotation: bool = False,
    ) -> PrecessionTrajectory:
        return evolve_euler_angles(
            self.carrier, self.config, tau, _evolution=self, include_rotation=include_rotation,
        )

    def evaluate_rotation(self, tau: Sequence[float] | np.ndarray) -> PrecessionRotation:
        """Return the twist-up factors without constructing Euler histories."""

        return _rotation_from_samples(_sample_precession(self.carrier, self.config, tau, _evolution=self))

    def integration_nodes(self, start: float, stop: float = 0.0) -> np.ndarray:
        """Accepted spin nodes plus bounds in [start, stop], in mass units.

        Spin integration ends at zero; post-peak continuation is analytic.
        """
        if not math.isfinite(start) or not math.isfinite(stop) or not start <= stop <= 0:
            raise ValueError("spin mesh requires finite start <= stop <= 0")
        self.evaluate(np.unique(np.asarray([start, stop])))
        nodes = [np.asarray([start, stop, self.config.tau_ref])]
        for solution in (self.backward, self.forward):
            if solution is not None:
                nodes.append(solution.t)
        nodes = np.unique(np.concatenate(nodes))
        return nodes[(nodes >= start) & (nodes <= stop)]


def _sample_precession(carrier, config: PrecessionConfig, tau: Sequence[float] | np.ndarray,
                       *, _evolution: PrecessionEvolution | None = None) -> _PrecessionSamples:
    config.validate()
    tau_array = np.ascontiguousarray(np.asarray(tau, dtype=np.float64))
    if tau_array.ndim != 1 or tau_array.size == 0:
        raise ValueError("tau must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(tau_array)) or np.any(np.diff(tau_array) <= 0.0):
        raise ValueError("tau must be finite and strictly increasing")
    if abs(config.chi1[2] - carrier.chi1) > 1.0e-12 or abs(config.chi2[2] - carrier.chi2) > 1.0e-12:
        raise ValueError("spin z components must match the aligned carrier spins")

    reference_state = _initial_state(carrier, config)
    frame = _build_j_frame(carrier, config, reference_state)
    m1m = carrier.m1 / carrier.total_mass
    m2m = carrier.m2 / carrier.total_mass
    spin_coefficients = np.asarray((
        _spin_dot_3pn(m1m), _spin_dot_5pn(m1m), _spin_dot_7pn(m1m),
        _spin_dot_3pn(m2m), _spin_dot_5pn(m2m), _spin_dot_7pn(m2m),
    ), dtype=np.float64)
    carrier_coeffs = np.ascontiguousarray(carrier.mode22.coeffs, dtype=np.float64)
    sx = m1m * m1m * config.chi1[0] + m2m * m2m * config.chi2[0]
    sy = m1m * m1m * config.chi1[1] + m2m * m2m * config.chi2[1]
    alpha_ref = math.atan2(sy, sx) - math.pi
    gamma_ref = -alpha_ref
    reference_state[9] = gamma_ref

    def integrate(stop: float):
        if stop == config.tau_ref:
            return None

        def solve():
            return _solve_precession_segment(
                config, stop, reference_state, carrier.eta, carrier_coeffs, spin_coefficients, frame,
            )

        return _evolution._integrate(stop, solve) if _evolution is not None else solve()

    earliest = min(float(tau_array[0]), config.tau_ref)
    backward = integrate(earliest)
    forward = integrate(0.0)

    def state_at(time: float) -> np.ndarray:
        if time == config.tau_ref:
            return reference_state.copy()
        solution = backward if time < config.tau_ref else forward
        if solution is None:
            return reference_state.copy()
        return np.asarray(solution.sol(time), dtype=np.float64)

    peak_state = state_at(0.0)
    final_spin, aligned_final_spin = _final_spin(carrier, peak_state)
    alpha_slope = _ringdown_alpha_slope(final_spin, carrier.final_mass)

    first_after_peak = int(np.searchsorted(tau_array, 0.0, side="right"))
    pre_peak = tau_array[:first_after_peak]
    left = int(np.searchsorted(pre_peak, config.tau_ref, side="left"))
    right = int(np.searchsorted(pre_peak, config.tau_ref, side="right"))
    # Evaluate each dense ODE solution once for all requested knots on its side.
    states = np.empty((10, first_after_peak), dtype=np.float64)
    if left:
        states[:, :left] = backward.sol(pre_peak[:left])
    states[:, left:right] = reference_state[:, None]
    if right < first_after_peak:
        states[:, right:] = forward.sol(pre_peak[right:])
    frame_matrix = np.asarray(frame)
    lhat = states[:3] / np.linalg.norm(states[:3], axis=0)
    lhat = frame_matrix @ lhat
    lhat[2] = np.clip(lhat[2], -1.0, 1.0)
    peak_lhat = frame_matrix @ (peak_state[:3] / np.linalg.norm(peak_state[:3]))
    peak_lhat[2] = np.clip(peak_lhat[2], -1.0, 1.0)

    summary = PrecessionSummary(
        final_spin=final_spin,
        aligned_final_spin_at_peak=aligned_final_spin,
        ringdown_alpha_slope=alpha_slope,
        alpha_reference=alpha_ref,
        gamma_reference=gamma_ref,
        j_frame_x=frame[0].copy(),
        j_frame_y=frame[1].copy(),
        j_frame_z=frame[2].copy(),
    )
    return _PrecessionSamples(tau_array, lhat, states[9].copy(), peak_lhat, float(peak_state[9]), summary)


def _rotation_from_samples(samples: _PrecessionSamples) -> PrecessionRotation:
    # Normalize Lx-iLy directly; the pole convention matches atan2(0,0).
    lx, ly, cosbeta = samples.lhat
    peak_x, peak_y, peak_cosbeta = samples.peak_lhat
    transverse = np.hypot(lx, ly)
    alpha = np.divide(lx - 1j * ly, transverse, out=np.ones(lx.size, complex), where=transverse > 0.0)
    peak_transverse = math.hypot(peak_x, peak_y)
    peak_alpha = complex(peak_x, -peak_y) / peak_transverse if peak_transverse > 0.0 else 1.0
    reference = np.exp(-1j * samples.summary.alpha_reference)
    late = samples.tau[lx.size:] * samples.summary.ringdown_alpha_slope
    return PrecessionRotation(
        alpha_factor=reference * np.r_[alpha, peak_alpha * np.exp(-1j * late)],
        cos_half_beta=np.sqrt(0.5 * (1.0 + np.r_[cosbeta, np.full(late.size, peak_cosbeta)])),
        sin_half_beta=np.sqrt(0.5 * (1.0 - np.r_[cosbeta, np.full(late.size, peak_cosbeta)])),
        gamma_factor=np.exp(-1j * np.r_[samples.gamma, samples.peak_gamma - peak_cosbeta * late]),
    )


def evolve_euler_angles(carrier, config: PrecessionConfig, tau: Sequence[float] | np.ndarray,
                       *, _evolution: PrecessionEvolution | None = None,
                       include_rotation: bool = False) -> PrecessionTrajectory:
    """Evolve physical Euler angles on a strictly increasing source-time grid."""

    samples = _sample_precession(carrier, config, tau, _evolution=_evolution)
    tau_array = samples.tau
    alpha_ref = samples.summary.alpha_reference
    first_after_peak = samples.gamma.size
    raw_alpha = np.empty_like(tau_array)
    cosbeta = np.empty_like(tau_array)
    gamma = np.empty_like(tau_array)
    raw_alpha[:first_after_peak] = np.arctan2(samples.lhat[1], samples.lhat[0]) + alpha_ref
    cosbeta[:first_after_peak] = samples.lhat[2]
    gamma[:first_after_peak] = samples.gamma

    first_at_or_after_ref = int(np.searchsorted(tau_array, config.tau_ref, side="left"))
    previous = alpha_ref
    for index in range(first_at_or_after_ref, first_after_peak):
        raw_alpha[index] = _unwrap_near(float(raw_alpha[index]), previous)
        previous = float(raw_alpha[index])
    previous = alpha_ref
    for index in range(min(first_at_or_after_ref, first_after_peak) - 1, -1, -1):
        raw_alpha[index] = _unwrap_near(float(raw_alpha[index]), previous)
        previous = float(raw_alpha[index])

    peak_x, peak_y, peak_cosbeta = samples.peak_lhat
    peak_alpha_raw = math.atan2(peak_y, peak_x)
    previous_alpha = alpha_ref if first_after_peak == 0 else float(raw_alpha[first_after_peak - 1])
    peak_alpha = _unwrap_near(peak_alpha_raw + alpha_ref, previous_alpha)
    raw_alpha[first_after_peak:] = peak_alpha + samples.summary.ringdown_alpha_slope * tau_array[first_after_peak:]
    cosbeta[first_after_peak:] = peak_cosbeta
    gamma[first_after_peak:] = samples.peak_gamma - peak_cosbeta * (raw_alpha[first_after_peak:] - peak_alpha)

    return PrecessionTrajectory(
        tau=tau_array,
        alpha=raw_alpha,
        beta=np.arccos(np.clip(cosbeta, -1.0, 1.0)),
        gamma=gamma,
        summary=samples.summary,
        rotation=_rotation_from_samples(samples) if include_rotation else None,
    )


__all__ = [
    "PrecessionConfig",
    "PrecessionSummary",
    "PrecessionRotation",
    "PrecessionTrajectory",
    "PrecessionEvolution",
    "evolve_euler_angles",
]
