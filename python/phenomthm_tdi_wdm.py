#!/usr/bin/env python3
# Python LISA response and WDM port: Copyright (C) 2026 Neil Cornish.
# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed without warranty; see the GNU GPL for details.
# The imported LAL-derived waveform model retains its upstream notices.
"""Plain NumPy/Numba IMRPhenomTHM, LISA TDI, and fast WDM generator.

This is the full-mode counterpart of :mod:`phenomt_tdi_wdm`.  It uses the
local LAL-free :mod:`phenomthm` port, folds each aligned-spin ``+m/-m`` pair
into one real carrier, and applies the unequal-arm X/Y/Z response on a shared
pre-planned grid.  The default WDM path uses complementary, heterodyned complex
FFT blocks for the inspiral and one direct summed-carrier FFT for the common
merger/ringdown endpoint.  The older numerical-SPA plus endpoint-FFT path is
retained as an explicit comparison option.

The module has no JAX, Phentax, or LAL runtime dependency.  Its public API
returns arrays; file output is confined to the command-line driver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import argparse
from functools import lru_cache
import math
import time
import warnings
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq

try:
    from numba import njit
except ImportError:
    def njit(*_args, **_kwargs):
        return lambda function: function

from phenomthm import DEFAULT_POSITIVE_MODES, IMRPhenomTHM
from phenomt22 import IMRPhenomT22, TSUN
from tdi2_response import complex_tdi2
from phenomt_tdi_wdm import (
    AP_DTM_MAX,
    AP_MAX_PHASE_STEP,
    AP_STEP_GROWTH_LIMIT,
    CONSTELLATION_LIGHT_TIME_SECONDS,
    DEFAULT_WDM_BLEND_ENDPOINT,
    DEFAULT_WDM_BLEND_HALF_WIDTH_LAYERS,
    DTMIN,
    FSTAR,
    INTRINSIC_DTM_MAX,
    INTRINSIC_TDI_SWITCH_GUARD_SECONDS,
    NOMINAL_ARM_LIGHT_TIME_SECONDS,
    NUMBA_AVAILABLE,
    RESPONSE_LATE_MARGIN_SECONDS,
    SHORTFFT_MERGER_TAPER_MARGIN_SECONDS,
    SourceParams,
    T_CUT_FREQ,
    WDMChannel,
    WDMShape,
    _build_intrinsic_model_grid,
    _detector_adaptive_step,
    _detector_step_proposal,
    _extract_ap_jit,
    _intrinsic_tdi_switch_source_time,
    _stack_spline_coefficients,
    _spline_eval_stack_at_jit,
    _spline_interval_jit,
    _unique_sorted_times,
    apply_short_fft_threshold,
    barycenter_time,
    build_constellation_splines,
    coarsen_partition_sampling,
    extract_ap,
    ftran_spa_only,
    make_ap_spline,
    merge_pixel_plans,
    phitilde,
    plan_endpoint_taper_flat_time,
    prune_nonincreasing_frequency_samples,
    sky_vectors,
    spacecraft0_reference_time,
    tdi_frequency_track,
    transform_plan,
    wdm_channel_from_dense,
    wdm_pixels_add_merger_frequency_tail,
    wdm_pixels_range,
    wdm_track,
    write_track_pixels,
    write_wdm_matrix,
)


PI = math.pi
MODE_CODES = (22, 21, 33, 44, 55)
MODE_BY_CODE = dict(zip(MODE_CODES, DEFAULT_POSITIVE_MODES))
CHANNELS = ("X", "Y", "Z")
TRIPLES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
PARTITION_FFT_BANDWIDTH_HZ = 1.6e-2
PARTITION_FFT_ROLL_SECONDS = 1.0e5
PARTITION_FFT_MARGIN_CYCLES = 3.0
PARTITION_FFT_NYQUIST_GUARD_LAYERS = 2
PREPLANNED_RESPONSE_CAP = 4.0e4
_NUMPY_FFT_OUT = np.lib.NumpyVersion(np.__version__) >= "2.0.0"


@dataclass(frozen=True)
class THMIntrinsicGrid:
    """Shared source grid and the five positive-m real-amplitude carriers."""

    waveform_time: np.ndarray
    spline_time: np.ndarray
    response_time: np.ndarray
    detector_time: np.ndarray
    modes: tuple[tuple[int, int], ...]
    amplitude: np.ndarray
    phase: np.ndarray
    frequency: np.ndarray
    model_amplitude: np.ndarray
    model_phase: np.ndarray
    model_frequency: np.ndarray
    ring_frequency_hz: np.ndarray
    damping_rate_hz: np.ndarray
    model: IMRPhenomTHM
    response_switch_detector_time: np.ndarray
    exact_response_samples: int
    phase22_slope: np.ndarray | None = None
    response_phase22_slope: np.ndarray | None = None


@dataclass(frozen=True)
class THMTDIGrid:
    """Folded-carrier TDI quadratures and signed AP representations.

    ``time`` is the SSB output/data timestamp ``t``.  The compatibility field
    ``detector_time`` is the reference-spacecraft retarded source argument
    ``u=t-k.r_0(t)``, not a second output timestamp.
    """

    time: np.ndarray
    detector_time: np.ndarray
    modes: tuple[tuple[int, int], ...]
    intrinsic_amplitude: np.ndarray
    intrinsic_phase: np.ndarray
    intrinsic_frequency: np.ndarray
    raw_m: np.ndarray
    raw_mf: np.ndarray
    signed_amplitude: np.ndarray
    channel_phase: np.ndarray
    reference_phase: np.ndarray
    channel_strain: np.ndarray

    @property
    def ssb_output_time(self) -> np.ndarray:
        return self.time

    @property
    def center_source_time(self) -> np.ndarray:
        return self.detector_time


@dataclass(frozen=True)
class THMCarrierFourier:
    mode: tuple[int, int]
    frequency: np.ndarray
    phase: np.ndarray
    amplitude: np.ndarray
    setup: np.ndarray
    join_frequency: float


@dataclass(frozen=True)
class THMTDIWDMResult:
    source: SourceParams
    shape: WDMShape
    intrinsic: THMIntrinsicGrid
    tdi: THMTDIGrid
    channels: dict[str, WDMChannel]
    carrier_fourier: dict[str, tuple[THMCarrierFourier, ...]]
    timings: dict[str, float]


@dataclass(frozen=True)
class THMPartitionBlockDiagnostic:
    """Compact description of one heterodyned inspiral FFT block."""

    carrier_index: int
    block_index: int
    sample_start: float
    sample_dt: float
    sample_count: int
    nonzero_start: float
    nonzero_stop: float
    frequency_min: float
    frequency_max: float
    heterodyne_frequency: float


@dataclass
class _THMPartitionSpectrum:
    """One local spectrum shared by the requested X/Y/Z channels."""

    carrier_index: int
    block_start: float
    nonzero_start: float
    nonzero_stop: float
    frequency_min: float
    frequency_max: float
    frequency_pad: float
    heterodyne_layer: int
    sample_dt: float
    spectrum: np.ndarray


class _ScaledPlanningModel:
    """Cheap 22-based frequency proxy used only to place the shared grid."""

    def __init__(self, model: IMRPhenomT22, abs_m: int):
        self.model = model
        self.scale = 0.5 * float(abs_m)
        self.omega_ring = self.scale * model.omega_ring
        self.alpha1rd = model.alpha1rd
        self._omega: dict[float, float] = {}

    def omega22(self, tau: float) -> float:
        key = float(tau)
        value = self._omega.get(key)
        if value is None:
            value = self.scale * self.model.omega22(key)
            self._omega[key] = value
        return value

    def amplitude_complex(self, tau: float) -> complex:
        return self.model.amplitude_complex(tau)


class _CachedPlanning22:
    """Memoize identical 2,2 probes without changing planner decisions."""

    def __init__(self, model: IMRPhenomT22):
        self.model = model
        self.omega_ring = model.omega_ring
        self.alpha1rd = model.alpha1rd
        self._omega: dict[float, float] = {}
        self._amplitude: dict[float, complex] = {}

    def omega22(self, tau: float) -> float:
        key = float(tau)
        value = self._omega.get(key)
        if value is None:
            value = self.model.omega22(key)
            self._omega[key] = value
        return value

    def amplitude_complex(self, tau: float) -> complex:
        key = float(tau)
        value = self._amplitude.get(key)
        if value is None:
            value = self.model.amplitude_complex(key)
            self._amplitude[key] = value
        return value


def _normalize_modes(modes: Sequence[int | tuple[int, int]] | str) -> tuple[tuple[int, int], ...]:
    if isinstance(modes, str):
        name = modes.strip().lower()
        if name in {"default", "all", "hm"}:
            return DEFAULT_POSITIVE_MODES
        if name in {"22", "22pair", "2|2|"}:
            return ((2, 2),)
        tokens = [token.strip() for token in name.split(",") if token.strip()]
        codes = tuple(int(token) for token in tokens)
    else:
        codes = tuple(10 * value[0] + abs(value[1]) if isinstance(value, tuple) else int(value) for value in modes)
    selected: list[tuple[int, int]] = []
    for code in codes:
        if code not in MODE_BY_CODE:
            raise ValueError(f"unsupported folded THM carrier {code}")
        mode = MODE_BY_CODE[code]
        if mode not in selected:
            selected.append(mode)
    if not selected:
        raise ValueError("at least one THM carrier must be selected")
    return tuple(selected)


def _ring_data(model: IMRPhenomTHM, modes: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    from phenomthm import P_ALPHA1, P_OMEGA_RING

    ring: list[float] = []
    damping: list[float] = []
    for mode in modes:
        if mode == (2, 2):
            ring.append(model.mode22.omega_ring / (2.0 * PI * model.total_mass))
            damping.append(model.mode22.alpha1rd / model.total_mass)
        else:
            coeffs = model._positive_states[mode].phase_coeffs
            if coeffs is None:
                raise RuntimeError(f"missing phase coefficients for mode {mode}")
            ring.append(float(coeffs[P_OMEGA_RING]) / (2.0 * PI * model.total_mass))
            damping.append(float(coeffs[P_ALPHA1]) / model.total_mass)
    return np.asarray(ring), np.asarray(damping)


def _linear_log_linear_model_grid(
    model: IMRPhenomT22,
    start: float,
    stop: float,
    tc: float,
    max_m: int,
    capacity: int,
) -> np.ndarray:
    """Fixed source-time mesh for the smooth intrinsic THM amplitude and phase."""

    mass = model.total_mass
    step = 0.75 * mass
    # At fixed lookback time, the Newtonian frequency scales as
    # |m| M^(-5/8) eta^(-3/8). Scale the early 20 ks cap inversely.
    cap = min(
        INTRINSIC_DTM_MAX,
        20000.0 * (mass / (3.0e5 * TSUN))**(5.0 / 8.0)
        * (model.eta / (2.0 / 9.0))**(3.0 / 8.0) * (5.0 / max_m),
    )
    growth = 0.04
    dense_start = tc - mass * max(200.0, 1.2 * abs(model.t_cut22))
    # Moving backwards from dense_start, adjacent log intervals grow by 4%.
    log_end = max(0, int(np.ceil(np.log(max(cap / step, 1.0)) / np.log1p(growth))))
    lookback = (step / growth) * np.expm1(np.arange(log_end + 1) * np.log1p(growth))
    early_end = dense_start - lookback[-1]
    log_nodes = dense_start - lookback
    joins = tc + mass * np.array([model.t_early, model.t_cut22, T_CUT_FREQ, 0.0])

    def uniform(origin: float, lower: float, upper: float, stride: float) -> np.ndarray:
        first = int(np.ceil((lower - origin) / stride))
        last = int(np.floor((upper - origin) / stride))
        count = max(0, last - first + 1)
        if count > capacity:
            raise RuntimeError("fixed intrinsic waveform grid exceeded capacity")
        return origin + stride * (first + np.arange(count))

    early = uniform(early_end, start, min(stop, early_end), cap)
    dense = uniform(tc, max(start, dense_start), stop, step)
    interior = np.concatenate((early, log_nodes, dense, joins))
    knots = _unique_sorted_times(np.r_[start, interior[(interior > start) & (interior < stop)], stop])
    if knots.size > capacity:
        raise RuntimeError("fixed intrinsic waveform grid exceeded capacity")
    return knots


def _preplanned_response_times(
    start, stop, tc, mass, ring_frequency, damping_time, generation, capacity,
    *, early_step_cap=PREPLANNED_RESPONSE_CAP, spin_power_step=0.0,
):
    """Place response knots in reference-spacecraft source time u."""
    stencil = (8.0 if generation == 2 else 4.0) * NOMINAL_ARM_LIGHT_TIME_SECONDS
    dense_before = math.ceil(stencil / DTMIN) * DTMIN
    dense_stop = tc + math.ceil((stencil + 10.0*damping_time) / DTMIN) * DTMIN
    break_time = max(dense_before + DTMIN, 1.3e4*mass)
    break_step = max(DTMIN, 1.8e3*mass)
    anchor = max(start, min(stop, dense_stop))
    knots = [anchor]

    def append(t):
        if len(knots) >= capacity:
            raise RuntimeError("pre-planned THM response grid exceeded nsmax")
        knots.append(t)

    t = anchor
    while t > start:
        x = tc - t
        if x < dense_before:
            step = min(DTMIN, dense_before - x)
        elif x < break_time:
            step = DTMIN + (break_step-DTMIN)*(x-dense_before)/(break_time-dense_before)
        else:
            step = break_step*(x/break_time)**(3.0/8.0)
        if spin_power_step > 0.0 and x >= dense_before:
            # The integrated leading spin-orbit phase is linear in x**(3/8).
            earlier = (x**(3.0/8.0)+spin_power_step)**(8.0/3.0)
            step = min(step, max(DTMIN, earlier-x))
        t = max(start, t-min(step, early_step_cap))
        append(t)
    knots.reverse()

    tail_cap = 2.0e4
    if ring_frequency > 0.0:
        tail_cap = min(tail_cap, AP_MAX_PHASE_STEP/(2.0*PI*ring_frequency))
    tail_cap = max(DTMIN, tail_cap)
    t, step = anchor, DTMIN
    while t < stop:
        step = min(tail_cap, AP_STEP_GROWTH_LIMIT*step)
        t = min(stop, t+step)
        append(t)
    return np.asarray(knots, dtype=np.float64)


def _refine_preplanned_response_nulls(knots, mode22, orders, tc, early_stop_u, generation, capacity):
    """Resolve cells touching an equal-arm null of a live planner track."""
    if not orders:
        return knots
    margin = (8.0 if generation == 2 else 4.0) * NOMINAL_ARM_LIGHT_TIME_SECONDS
    spacing = PI*FSTAR/(2.0 if generation == 2 else 1.0)
    lo, hi = float(knots[0]), min(float(knots[-1]), early_stop_u+margin, tc)
    if hi <= lo:
        return knots
    mass = mode22.total_mass

    def frequency(u):
        return mode22.omega22((u-tc)/mass)/(2.0*PI*mass)

    fhi = frequency(hi)
    if fhi*max(orders)/2.0 < spacing:
        return knots
    flo = frequency(lo)
    if not 0.0 < flo <= fhi < math.inf:
        return knots
    cells = np.zeros(knots.size-1, dtype=bool)
    last_cell = min(knots.size-1, int(np.searchsorted(knots, early_stop_u)))
    for emm in orders:
        first_null = max(1, math.ceil(0.5*emm*flo/spacing))
        last_null = math.floor(0.5*emm*fhi/spacing)
        for n in range(first_null, last_null+1):
            target = 2.0*n*spacing/emm
            if not flo <= target <= fhi:
                continue
            u = brentq(lambda t: frequency(t)-target, lo, hi, xtol=1.0e-4)
            first = max(0, int(np.searchsorted(knots, u-margin))-1)
            last = min(last_cell, int(np.searchsorted(knots, u+margin)))
            cells[first:last] = True
    indices = np.flatnonzero(cells & (np.diff(knots) > 8.0))
    if not indices.size:
        return knots
    segments = np.ceil((knots[indices+1]-knots[indices])/8.0).astype(np.int64)
    if knots.size+int(np.sum(segments-1)) > capacity:
        raise RuntimeError("null-refined THM response grid exceeded nsmax")
    extra = [np.linspace(knots[i], knots[i+1], count+1)[1:-1] for i, count in zip(indices, segments)]
    return np.sort(np.concatenate([knots, *extra]))


def _partition_endpoint_window(source, shape, total_mass, generation):
    delay_margin = CONSTELLATION_LIGHT_TIME_SECONDS + (8.0 if generation == 2 else 4.0)*NOMINAL_ARM_LIGHT_TIME_SECONDS
    start = source.tc-delay_margin-10000.0*total_mass
    rise = 5000.0*total_mass
    stop = min(shape.Tobs, source.tc+CONSTELLATION_LIGHT_TIME_SECONDS+1000.0*total_mass)
    if start <= 0.0:
        start = min(0.25*stop, max(shape.DT, stop-rise))
    if start >= stop:
        start = max(0.0, stop-rise)
    return start, min(rise, stop-start), stop


def _phase22_slope(modes, frequency_hz, hermite_22):
    if hermite_22 and (2, 2) in modes:
        return (2.0 * PI) * frequency_hz[modes.index((2, 2))]
    return None


def _carrier_phase_splines(times, modes, phase, phase22_slope=None):
    return [
        CubicHermiteSpline(times, row, phase22_slope)
        if mode == (2, 2) and phase22_slope is not None
        else make_ap_spline(times, row)
        for mode, row in zip(modes, phase)
    ]


def _model_phase_splines(intrinsic):
    return _carrier_phase_splines(
        intrinsic.waveform_time, intrinsic.modes, intrinsic.model_phase, intrinsic.phase22_slope,
    )


def _thm_response_phase_splines(intrinsic):
    return _carrier_phase_splines(
        intrinsic.spline_time, intrinsic.modes, intrinsic.phase, intrinsic.response_phase22_slope,
    )


def build_thm_intrinsic_grid(
    source: SourceParams = SourceParams(),
    shape: WDMShape = WDMShape(),
    *,
    modes: Sequence[int | tuple[int, int]] | str = "default",
    nsmax: int = 10000,
    coefficient_backend: str = "auto",
    tdi_generation: int = 1,
    constellation_override: tuple[np.ndarray, list, list, list] | None = None,
    intrinsic_grid: str = "linear-log-linear",
    response_grid: str = "merger-seed",
    hermite_22: bool = True,
) -> tuple[THMIntrinsicGrid, tuple[np.ndarray, list, list, list]]:
    """Build one source grid that is safe for every selected folded carrier."""

    if response_grid not in ("adaptive", "merger-seed"):
        raise ValueError(f"unknown THM response grid: {response_grid!r}")
    selected_modes = _normalize_modes(modes)
    constellation = (build_constellation_splines(shape) if constellation_override is None
                     else constellation_override)
    constellation_time, _l_splines, p_splines, _v_splines = constellation
    m1, m2, chi1, chi2 = source.masses_seconds()
    total_mass = m1 + m2
    planning_22 = IMRPhenomT22.from_masses(
        m1, m2, chi1, chi2, coefficient_backend=coefficient_backend
    )
    cached_planning_22 = _CachedPlanning22(planning_22)
    planning_models = tuple(
        _ScaledPlanningModel(cached_planning_22, mode[1]) for mode in selected_modes
    )
    model = IMRPhenomTHM(
        m1,
        m2,
        chi1,
        chi2,
        modes=selected_modes,
        coefficient_backend=coefficient_backend,
    )

    tstart = max(0.0, float(constellation_time[0]) + CONSTELLATION_LIGHT_TIME_SECONDS)
    tstop = min(
        shape.Tobs,
        source.tc + RESPONSE_LATE_MARGIN_SECONDS + 1000.0 * total_mass,
        float(constellation_time[-1]) - CONSTELLATION_LIGHT_TIME_SECONDS,
    )
    if tstop <= tstart:
        raise ValueError("the requested merger and WDM observation have no overlapping response interval")
    source_bounds = barycenter_time(
        np.asarray((tstart, tstop), dtype=np.float64), source, p_splines
    )

    # The largest selected |m| drives the intrinsic curvature grid.  The
    # detector grid below still checks every carrier independently because
    # their TDI transfer crossings occur at different source times.
    driver = max(planning_models, key=lambda item: item.scale)
    if intrinsic_grid == "adaptive":
        model_time = _build_intrinsic_model_grid(
            driver, float(source_bounds[0]), float(source_bounds[1]),
            source.tc, total_mass, 2 * nsmax + 4,
        )
    elif intrinsic_grid == "linear-log-linear":
        model_time = _linear_log_linear_model_grid(
            planning_22, float(source_bounds[0]), float(source_bounds[1]),
            source.tc, max(mode[1] for mode in selected_modes), 2 * nsmax + 4,
        )
    else:
        raise ValueError(f"unknown THM intrinsic grid: {intrinsic_grid!r}")
    if response_grid == "merger-seed":
        switches = [tstop]*len(planning_models)
        live = tuple(mode for mode in selected_modes if not model._positive_states[mode].zero_by_symmetry)
        ring, damping = _ring_data(model, live or ((2, 2),))
        detector_all = _preplanned_response_times(
            tstart, tstop, source.tc, total_mass, float(np.max(np.abs(ring))),
            1.0/float(np.min(damping)), tdi_generation, nsmax,
        )
        ep, rise, _stop = _partition_endpoint_window(source, shape, total_mass, tdi_generation)
        end_u = spacecraft0_reference_time(np.array([ep+rise]), source, p_splines)[0]
        detector_all = _refine_preplanned_response_nulls(
            detector_all, model.mode22, sorted({m for _, m in live}), source.tc, end_u, tdi_generation, nsmax,
        )
    else:
        switches = []
        for planning in planning_models:
            source_switch = _intrinsic_tdi_switch_source_time(
                planning, model_time, float(model_time[0]), float(model_time[-1]), source.tc, total_mass,
            )
            switches.append(min(tstop, max(tstart, source_switch - INTRINSIC_TDI_SWITCH_GUARD_SECONDS)))
        _, _, kv = sky_vectors(source)
        const_x = np.ascontiguousarray(p_splines[0].x, dtype=np.float64)
        p_coeffs = _stack_spline_coefficients(p_splines)
        kv = np.ascontiguousarray(kv, dtype=np.float64)
        detector_points: list[float] = []
        t = tstart
        last_step = previous_step = AP_DTM_MAX
        history_count = 0
        while True:
            if len(detector_points) >= nsmax:
                raise RuntimeError("shared THM detector-response grid exceeded nsmax")
            detector_points.append(t)
            if t >= tstop:
                break
            proposal = _detector_step_proposal(last_step, previous_step, history_count)
            step = min(
                min(AP_DTM_MAX, switch-t) if t < switch else _detector_adaptive_step(
                    planning, t, tstop, proposal, source.tc, total_mass,
                    abs(planning.omega_ring)/(2.0*PI*total_mass), const_x, p_coeffs, kv,
                )
                for planning, switch in zip(planning_models, switches)
            )
            tnext = min(t + max(step, DTMIN), tstop)
            if tnext <= t:
                tnext = min(t+DTMIN, tstop)
            if t >= min(switches):
                previous_step, last_step = last_step, tnext-t
                history_count += 1
            t = tnext
        detector_all = np.asarray(detector_points, dtype=np.float64)
    bary_all = barycenter_time(detector_all, source, p_splines)
    exact = np.zeros(detector_all.size, dtype=bool)
    exact[0] = True
    exact[-1] = True
    spacing = np.diff(detector_all)
    eps = 1.0e-10 * AP_DTM_MAX
    exact[:-1] |= spacing < AP_DTM_MAX - eps
    exact[1:] |= spacing < AP_DTM_MAX - eps
    waveform_time = _unique_sorted_times(np.concatenate((model_time, bary_all[exact])))

    evaluated = model.evaluate_times(
        waveform_time,
        tc=source.tc,
        phic=source.phic,
        distance_gpc=source.distance_gpc,
    )
    model_amplitude = np.stack([evaluated[mode].amplitude for mode in selected_modes])
    model_phase = np.stack([evaluated[mode].phase for mode in selected_modes])
    model_frequency = np.stack(
        [np.abs(evaluated[mode].omega) / (2.0 * PI) for mode in selected_modes]
    )
    amplitude = np.stack(
        [make_ap_spline(waveform_time, values)(bary_all) for values in model_amplitude]
    )
    phase22_slope = _phase22_slope(selected_modes, model_frequency, hermite_22)
    phase_splines = _carrier_phase_splines(waveform_time, selected_modes, model_phase, phase22_slope)
    phase = np.stack([spline(bary_all) for spline in phase_splines])
    response_phase22_slope = None
    if phase22_slope is not None:
        # TDI-1 uses the legacy second source mesh. Its Hermite slopes must
        # come from the same phase interpolant that supplied the ordinates.
        response_phase22_slope = phase_splines[selected_modes.index((2, 2))].derivative()(bary_all)
    frequency = np.stack(
        [make_ap_spline(waveform_time, values)(bary_all) for values in model_frequency]
    )

    # Preserve the C trimming guard at the upper edge of the source spline.
    trim = 0
    while True:
        trim += 1
        if not detector_all[detector_all.size - trim] > waveform_time[-1]:
            break
    last = detector_all.size - trim
    if last < 3:
        raise RuntimeError("too few response samples remain after the endpoint guard")
    ring, damping = _ring_data(model, selected_modes)
    intrinsic = THMIntrinsicGrid(
        waveform_time=np.ascontiguousarray(waveform_time),
        spline_time=np.ascontiguousarray(bary_all),
        response_time=np.ascontiguousarray(bary_all[:last]),
        detector_time=np.ascontiguousarray(detector_all[:last]),
        modes=selected_modes,
        amplitude=np.ascontiguousarray(amplitude),
        phase=np.ascontiguousarray(phase),
        frequency=np.ascontiguousarray(frequency),
        model_amplitude=np.ascontiguousarray(model_amplitude),
        model_phase=np.ascontiguousarray(model_phase),
        model_frequency=np.ascontiguousarray(model_frequency),
        ring_frequency_hz=np.ascontiguousarray(ring),
        damping_rate_hz=np.ascontiguousarray(damping),
        model=model,
        response_switch_detector_time=np.asarray(switches),
        exact_response_samples=int(np.count_nonzero(exact)),
        phase22_slope=phase22_slope,
        response_phase22_slope=response_phase22_slope,
    )
    return intrinsic, constellation


def _swsh_minus2(theta: float, phi: float, ell: int, emm: int) -> complex:
    """The explicit Phentax/C conventions for the modes used by THM."""

    c = math.cos(theta)
    s = math.sin(theta)
    ch = math.cos(0.5 * theta)
    sh = math.sin(0.5 * theta)
    if (ell, emm) == (2, 2):
        angular = math.sqrt(5.0 / (64.0 * PI)) * (1.0 + c) ** 2
    elif (ell, emm) == (2, -2):
        angular = math.sqrt(5.0 / (64.0 * PI)) * (1.0 - c) ** 2
    elif (ell, emm) == (2, 1):
        angular = math.sqrt(5.0 / (16.0 * PI)) * s * (1.0 + c)
    elif (ell, emm) == (2, -1):
        angular = math.sqrt(5.0 / (16.0 * PI)) * s * (1.0 - c)
    elif (ell, emm) == (3, 3):
        angular = -math.sqrt(21.0 / (128.0 * PI)) * (1.0 + c) ** 2 * s
    elif (ell, emm) == (3, -3):
        angular = math.sqrt(21.0 / (128.0 * PI)) * (1.0 - c) ** 2 * s
    elif (ell, emm) == (4, 4):
        angular = 3.0 * math.sqrt(7.0 / PI) * ch**6 * sh**2
    elif (ell, emm) == (4, -4):
        angular = 3.0 * math.sqrt(7.0 / PI) * sh**6 * ch**2
    elif (ell, emm) == (5, 5):
        angular = -math.sqrt(330.0 / PI) * ch**7 * sh**3
    elif (ell, emm) == (5, -5):
        angular = math.sqrt(330.0 / PI) * ch**3 * sh**7
    else:
        raise ValueError(f"unsupported spin-weighted harmonic {(ell, emm)}")
    return angular * complex(math.cos(emm * phi), math.sin(emm * phi))


def folded_projection(source: SourceParams, modes: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Return the eight plus/cross quadrature coefficients for each pair."""

    theta = math.acos(max(-1.0, min(1.0, source.cos_inclination)))
    orbital_azimuth = 0.5 * PI
    rotation = complex(math.cos(2.0 * source.polarization), math.sin(2.0 * source.polarization))
    out = np.empty((len(modes), 8), dtype=np.float64)
    for i, (ell, emm) in enumerate(modes):
        ypos = _swsh_minus2(theta, orbital_azimuth, ell, emm) * rotation
        yneg = _swsh_minus2(theta, orbital_azimuth, ell, -emm) * rotation
        parity = 1.0 if ell % 2 == 0 else -1.0
        hp_cos = ypos.real + parity * yneg.real
        hp_sin = ypos.imag - parity * yneg.imag
        hc_cos = -ypos.imag - parity * yneg.imag
        hc_sin = ypos.real - parity * yneg.real
        out[i] = (
            hp_cos,
            hp_sin,
            hc_cos,
            hc_sin,
            hp_sin,
            -hp_cos,
            hc_sin,
            -hc_cos,
        )
    return out


def _response_geometry(times: np.ndarray, source: SourceParams, constellation) -> tuple[np.ndarray, ...]:
    _constellation_time, l_splines, p_splines, v_splines = constellation
    u, v, kv = sky_vectors(source)
    eplus = np.outer(v, v) - np.outer(u, u)
    ecross = np.outer(u, v) + np.outer(v, u)
    arm_length = np.stack([spline(times) for spline in l_splines], axis=1)
    position = np.stack([spline(times) for spline in p_splines], axis=1).reshape(times.size, 3, 3)
    arms = np.stack([spline(times) for spline in v_splines], axis=1).reshape(times.size, 3, 3)
    kr = np.einsum("nij,j->ni", position, kv)
    kn = np.einsum("nij,j->ni", arms, kv)
    plus = np.einsum("nij,nik,jk->ni", arms, arms, eplus)
    cross = np.einsum("nij,nik,jk->ni", arms, arms, ecross)
    return (
        arm_length,
        kr,
        0.5 * plus / (1.0 + kn),
        0.5 * plus / (1.0 - kn),
        0.5 * cross / (1.0 + kn),
        0.5 * cross / (1.0 - kn),
    )


def _tdi_delays_and_coefficients(
    triple: tuple[int, int, int],
    times: np.ndarray,
    arm_length: np.ndarray,
    kr: np.ndarray,
    app: np.ndarray,
    apm: np.ndarray,
    acp: np.ndarray,
    acm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = triple
    delays = np.stack(
        (
            times - kr[:, a] - 2.0 * arm_length[:, c] - 2.0 * arm_length[:, b],
            times - kr[:, b] - arm_length[:, c] - 2.0 * arm_length[:, b],
            times - kr[:, c] - arm_length[:, b] - 2.0 * arm_length[:, c],
            times - kr[:, a] - 2.0 * arm_length[:, b],
            times - kr[:, a] - 2.0 * arm_length[:, c],
            times - kr[:, c] - arm_length[:, b],
            times - kr[:, b] - arm_length[:, c],
            times - kr[:, a],
        ),
        axis=1,
    )
    coefp = np.stack(
        (
            app[:, c] - apm[:, b], -app[:, c] + apm[:, c],
            apm[:, b] - app[:, b], -apm[:, c] + apm[:, b],
            app[:, b] - app[:, c], -apm[:, b] + app[:, b],
            app[:, c] - apm[:, c], -app[:, b] + apm[:, c],
        ), axis=1,
    )
    coefc = np.stack(
        (
            acp[:, c] - acm[:, b], -acp[:, c] + acm[:, c],
            acm[:, b] - acp[:, b], -acm[:, c] + acm[:, b],
            acp[:, b] - acp[:, c], -acm[:, b] + acp[:, b],
            acp[:, c] - acm[:, c], -acp[:, b] + acm[:, c],
        ), axis=1,
    )
    return delays, coefp, coefc


def _intrinsic_endpoint_view(intrinsic: THMIntrinsicGrid) -> THMIntrinsicGrid:
    # Do not resample the rapid merger onto the coarser response mesh.
    return replace(
        intrinsic, spline_time=intrinsic.waveform_time,
        amplitude=intrinsic.model_amplitude, phase=intrinsic.model_phase,
        frequency=intrinsic.model_frequency,
        response_phase22_slope=intrinsic.phase22_slope,
    )


def _response_from_modes(
    times: np.ndarray,
    source: SourceParams,
    intrinsic: THMIntrinsicGrid,
    constellation,
    *,
    extract_carrier_ap: bool,
    tdi_generation: int = 1,
    intrinsic_source: bool = False,
) -> THMTDIGrid:
    if intrinsic_source and tdi_generation == 1:
        intrinsic = _intrinsic_endpoint_view(intrinsic)
    geometry = _response_geometry(times, source, constellation)
    arm_length, kr, app, apm, acp, acm = geometry
    projection = folded_projection(source, intrinsic.modes)
    ncarrier = len(intrinsic.modes)
    raw_m = np.empty((3, ncarrier, times.size), dtype=np.float64)
    raw_mf = np.empty_like(raw_m)
    amp_splines = [make_ap_spline(intrinsic.spline_time, values) for values in intrinsic.amplitude]
    model_phase = _model_phase_splines(intrinsic)

    if tdi_generation == 2:
        model_amp = [make_ap_spline(intrinsic.waveform_time, row)
                     for row in intrinsic.model_amplitude]

        def polarizations(source_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            live = ((source_time >= intrinsic.waveform_time[0]) &
                    (source_time <= intrinsic.waveform_time[-1]))
            oscillation = np.zeros((ncarrier, len(source_time)), dtype=np.complex128)
            if np.any(live):
                amplitude = np.stack([s(source_time[live]) for s in model_amp])
                phase = np.stack([s(source_time[live]) for s in model_phase])
                oscillation[:, live] = amplitude*np.exp(1j*phase)
            plus_coeff = projection[:, 0]-1j*projection[:, 1]
            cross_coeff = projection[:, 2]-1j*projection[:, 3]
            return oscillation*plus_coeff[:, None], oscillation*cross_coeff[:, None]

        analytic = complex_tdi2(times, source.ecliptic_colatitude,
                                source.ecliptic_longitude, constellation[2],
                                polarizations)
        raw_m[:] = analytic.real
        raw_mf[:] = -analytic.imag
    else:
        phase_splines = _thm_response_phase_splines(intrinsic)
        for channel, triple in enumerate(TRIPLES):
            delays, coefp, coefc = _tdi_delays_and_coefficients(
                triple, times, arm_length, kr, app, apm, acp, acm
            )
            for carrier in range(ncarrier):
                amplitude = np.asarray(amp_splines[carrier](delays), dtype=np.float64)
                phase = np.asarray(phase_splines[carrier](delays), dtype=np.float64)
                cp = np.cos(phase)
                sp = np.sin(phase)
                coeff = projection[carrier]
                hp = amplitude * (coeff[0] * cp + coeff[1] * sp)
                hc = amplitude * (coeff[2] * cp + coeff[3] * sp)
                hpf = amplitude * (coeff[4] * cp + coeff[5] * sp)
                hcf = amplitude * (coeff[6] * cp + coeff[7] * sp)
                raw_m[channel, carrier] = np.sum(hp * coefp + hc * coefc, axis=1)
                raw_mf[channel, carrier] = np.sum(hpf * coefp + hcf * coefc, axis=1)

    detector_reference = times - kr[:, 0]
    reference = np.stack([spline(detector_reference) for spline in model_phase])
    amplitude_at_response = np.stack(
        [np.asarray(spline(times), dtype=np.float64) for spline in amp_splines]
    )
    signed = np.empty_like(raw_m)
    channel_phase = np.empty_like(raw_m)
    if extract_carrier_ap:
        for channel in range(3):
            for carrier in range(ncarrier):
                if NUMBA_AVAILABLE:
                    signed[channel, carrier], offset = _extract_ap_jit(
                        np.ascontiguousarray(raw_m[channel, carrier]),
                        np.ascontiguousarray(raw_mf[channel, carrier]),
                        np.ascontiguousarray(reference[carrier]),
                    )
                else:
                    signed[channel, carrier], offset = extract_ap(
                        raw_m[channel, carrier], raw_mf[channel, carrier], reference[carrier]
                    )
                channel_phase[channel, carrier] = reference[carrier] + offset
    else:
        signed.fill(np.nan)
        channel_phase.fill(np.nan)

    frequency_at_response = np.stack(
        [make_ap_spline(intrinsic.spline_time, values)(times) for values in intrinsic.frequency]
    )
    return THMTDIGrid(
        time=np.ascontiguousarray(times),
        detector_time=np.ascontiguousarray(detector_reference),
        modes=intrinsic.modes,
        intrinsic_amplitude=np.ascontiguousarray(amplitude_at_response),
        intrinsic_phase=np.ascontiguousarray(reference),
        intrinsic_frequency=np.ascontiguousarray(frequency_at_response),
        raw_m=raw_m,
        raw_mf=raw_mf,
        signed_amplitude=signed,
        channel_phase=channel_phase,
        reference_phase=reference,
        channel_strain=np.sum(raw_m, axis=1),
    )


def compute_thm_tdi_grid(
    source: SourceParams,
    intrinsic: THMIntrinsicGrid,
    constellation,
    *,
    extract_carrier_ap: bool = True,
    tdi_generation: int = 1,
) -> THMTDIGrid:
    """Apply the folded-carrier TDI response on the shared sparse grid."""

    return _response_from_modes(
        intrinsic.response_time,
        source,
        intrinsic,
        constellation,
        extract_carrier_ap=extract_carrier_ap,
        tdi_generation=tdi_generation,
    )


def _empty_channel(shape: WDMShape) -> WDMChannel:
    empty_i = np.empty(0, dtype=np.int64)
    empty = np.empty(0, dtype=np.float64)
    nmid = np.full(shape.nf, -1, dtype=np.int64)
    nsize = np.zeros(shape.nf, dtype=np.int64)
    return WDMChannel(empty, empty, empty, nmid, nsize, empty_i, empty_i, empty)


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (int(value) - 1).bit_length()


def _smooth_step(times: np.ndarray, start: float, stop: float) -> np.ndarray:
    """Half-cosine step used by adjacent blocks and the endpoint."""

    values = np.asarray(times, dtype=np.float64)
    if stop <= start:
        return np.asarray(values >= start, dtype=np.float64)
    out = np.zeros_like(values)
    out[values >= stop] = 1.0
    transition = (values > start) & (values < stop)
    x = (values[transition] - start) / (stop - start)
    out[transition] = 0.5 * (1.0 - np.cos(PI * x))
    return out


def _track_range_linear(
    times: np.ndarray,
    frequency: np.ndarray,
    lower: float,
    upper: float,
) -> tuple[float, float]:
    """Conservative extrema of a sampled track without spline overshoot."""

    lower = max(float(lower), float(times[0]))
    upper = min(float(upper), float(times[-1]))
    if upper <= lower:
        value = float(np.interp(lower, times, frequency))
        return value, value
    inside = (times > lower) & (times < upper) & np.isfinite(frequency)
    values = np.concatenate(
        (
            np.asarray((np.interp(lower, times, frequency),), dtype=np.float64),
            np.asarray(frequency[inside], dtype=np.float64),
            np.asarray((np.interp(upper, times, frequency),), dtype=np.float64),
        )
    )
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("no finite THM track samples in FFT block")
    return float(np.min(values)), float(np.max(values))


def _centered_even_heterodyne_layer(layer_lo: int, layer_hi: int) -> int:
    center = 0.5 * float(layer_lo + layer_hi)
    return max(0, 2 * int(math.floor(0.5 * center + 0.5)))


def _packet_plan_from_bounds(
    jlo: int,
    jhi: int,
    shape: WDMShape,
) -> tuple[int, int]:
    """Return the standard even-centered, power-of-two packet container."""

    jlo = max(int(jlo), 0)
    jhi = min(int(jhi), shape.nt - 1)
    needed = max(jhi - jlo + 1, 1)
    block = _next_power_of_two(needed + 2)
    block = max(block, 2 * shape.mult)
    block = min(block, shape.nt)
    center = (jlo + jhi + 1) // 2
    center -= center % 2
    center = max(center, block // 2)
    center = min(center, shape.nt - block // 2)
    center -= center % 2
    while center - block // 2 > jlo:
        center -= 2
    while center + block // 2 - 1 < jhi:
        center += 2
    center = max(center, block // 2)
    center = min(center, shape.nt - block // 2)
    center -= center % 2
    return center, block


def _merge_sparse_channels(
    first: WDMChannel,
    second: WDMChannel,
    shape: WDMShape,
) -> WDMChannel:
    """Add two sparse channels, combining coefficients on shared pixels."""

    if first.values.size == 0:
        return second
    if second.values.size == 0:
        return first
    listn = np.concatenate((first.listn, second.listn))
    listm = np.concatenate((first.listm, second.listm))
    values = np.concatenate((first.values, second.values))
    order = np.lexsort((listn, listm))
    listn = listn[order]
    listm = listm[order]
    values = values[order]
    new_pixel = np.ones(values.size, dtype=bool)
    new_pixel[1:] = (listn[1:] != listn[:-1]) | (listm[1:] != listm[:-1])
    starts = np.flatnonzero(new_pixel)
    values = np.add.reduceat(values, starts)
    listn = listn[starts]
    listm = listm[starts]
    nmid = first.nmid.copy()
    nsize = first.nsize.copy()
    merge_pixel_plans(nmid, nsize, second.nmid, second.nsize, shape)
    empty = np.empty(0, dtype=np.float64)
    return WDMChannel(empty, empty, empty, nmid, nsize, listn, listm, values)


@njit(cache=True)
def _pixel_runs(
    listn: np.ndarray, listm: np.ndarray, nt: int, nf: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate the contiguous packet in each layer (in any layer order)."""

    start = np.full(nf, -1, dtype=np.int64)
    stop = np.zeros(nf, dtype=np.int64)
    previous = -1
    for j in range(listn.size):
        m = listm[j]
        n = listn[j]
        if m < 0 or m >= nf or n < 0 or n >= nt:
            return start[:0], stop[:0]
        if m != previous:
            if start[m] != -1:
                return start[:0], stop[:0]
            start[m] = j
            previous = m
        elif n != listn[j - 1] + 1:
            return start[:0], stop[:0]
        stop[m] = j + 1
    return start, stop


@njit(cache=True)
def _merge_packet_runs(
    first_n: np.ndarray, first_v: np.ndarray, first_start: np.ndarray, first_stop: np.ndarray,
    second_n: np.ndarray, second_v: np.ndarray, second_start: np.ndarray, second_stop: np.ndarray,
    nt: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    capacity = first_n.size + second_n.size
    listn = np.empty(capacity, dtype=np.int64)
    listm = np.empty(capacity, dtype=np.int64)
    values = np.empty((first_v.shape[0], capacity), dtype=np.float64)
    j = 0
    for m in range(first_start.size):
        a = max(first_start[m], 0)
        b = max(second_start[m], 0)
        a_stop = first_stop[m]
        b_stop = second_stop[m]
        while a < a_stop or b < b_stop:
            na = first_n[a] if a < a_stop else nt
            nb = second_n[b] if b < b_stop else nt
            listn[j] = min(na, nb)
            listm[j] = m
            for c in range(first_v.shape[0]):
                if na < nb:
                    values[c, j] = first_v[c, a]
                elif nb < na:
                    values[c, j] = second_v[c, b]
                else:
                    values[c, j] = first_v[c, a] + second_v[c, b]
            a += na <= nb
            b += nb <= na
            j += 1
    return listn[:j], listm[:j], values[:, :j]


def _merge_sparse_channel_lists(
    first: Sequence[WDMChannel],
    second: Sequence[WDMChannel],
    shape: WDMShape,
) -> list[WDMChannel]:
    """Merge shared packet coordinates once, keeping channel values separate."""

    def fallback() -> list[WDMChannel]:
        return [_merge_sparse_channels(a, b, shape) for a, b in zip(first, second, strict=True)]

    if not first or not second:
        return fallback()
    a, b = first[0], second[0]
    for channels in (first, second):
        ref = channels[0]
        if any(
            not np.array_equal(c.listn, ref.listn) or not np.array_equal(c.listm, ref.listm)
            or not np.array_equal(c.nmid, ref.nmid) or not np.array_equal(c.nsize, ref.nsize)
            for c in channels[1:]
        ):
            return fallback()
    if len(first) != len(second) or not a.values.size or not b.values.size:
        return fallback()
    a_start, a_stop = _pixel_runs(a.listn, a.listm, shape.nt, shape.nf)
    b_start, b_stop = _pixel_runs(b.listn, b.listm, shape.nt, shape.nf)
    if not a_start.size or not b_start.size:
        return fallback()
    listn, listm, values = _merge_packet_runs(
        a.listn, np.stack([c.values for c in first]), a_start, a_stop,
        b.listn, np.stack([c.values for c in second]), b_start, b_stop, shape.nt,
    )
    nmid, nsize = a.nmid.copy(), a.nsize.copy()
    merge_pixel_plans(nmid, nsize, b.nmid, b.nsize, shape)
    empty = np.empty(0, dtype=np.float64)
    return [
        WDMChannel(empty, empty, empty, nmid.copy(), nsize.copy(), listn.copy(), listm.copy(), v)
        for v in values
    ]


@njit(cache=True)
def _accumulate_partition_bins(
    data: np.ndarray,
    fgrid: np.ndarray,
    spectrum: np.ndarray,
    frequency_step: float,
    heterodyne_layer: int,
    sample_dt: float,
    phase_time: float,
) -> bool:
    """Add one native block spectrum to a packet's local Fourier bins."""

    nfft = spectrum.shape[1]
    heterodyne_frequency = heterodyne_layer * frequency_step
    used = False
    for bin_index in range(1, fgrid.size):
        frequency = fgrid[bin_index]
        residual = frequency - heterodyne_frequency
        if frequency <= 0.0 or abs(residual) >= 0.5 / sample_dt:
            continue
        bin_float = residual * nfft * sample_dt
        native_bin = int(round(bin_float))
        if abs(bin_float - native_bin) >= 1.0e-7:
            continue
        phase = 2.0 * math.pi * frequency * phase_time
        rotation = complex(math.cos(phase), math.sin(phase))
        native_bin %= nfft
        for channel in range(data.shape[0]):
            data[channel, bin_index] += spectrum[channel, native_bin] * rotation
        used = True
    return used


def _native_packet_block_geometry(block: _THMPartitionSpectrum, shape: WDMShape) -> tuple[int, int]:
    fft_time = block.sample_dt * block.spectrum.shape[1]
    dt = shape.DT
    fft_cols = round(fft_time / dt)
    origin_col = round(block.block_start / dt)
    if fft_cols % 2 or fft_cols * dt != fft_time or origin_col * dt != block.block_start:
        return 0, 0
    return fft_cols, origin_col


@njit(cache=True)
def _accumulate_aligned_partition_bins(
    data: np.ndarray,
    spectrum: np.ndarray,
    layer: int,
    heterodyne_layer: int,
    fft_cols: int,
    relative_col: int,
    roots: np.ndarray,
    frequency_step: float,
    sample_dt: float,
    packet_df: float,
) -> bool:
    """Gather exact native bins and rotate by the packet/block origin offset."""

    nfft = spectrum.shape[1]
    width = data.shape[1]
    half = width // 2
    stride = fft_cols // width
    center_bin = (layer - heterodyne_layer) * (fft_cols // 2)
    # f*DT = layer/2 + offset/width. The layer term is just a sign.
    phase_bias = ((layer * relative_col) % 2) * half
    # Restrict the loop to positive physical f and the native Nyquist band.
    limit = nfft // 2
    start = max(1 - half, 1 - layer * half, -((limit + center_bin) // stride))
    stop = min(half, (limit - center_bin) // stride + 1)
    if start < stop and nfft % 2 == 0:
        # At exact Nyquist the legacy floating-point comparison can round
        # either way. Preserve its decision rather than changing edge bins.
        center = layer * frequency_step
        heterodyne = heterodyne_layer * frequency_step
        nyquist = 0.5 / sample_dt
        if center_bin + start * stride == -limit:
            if abs(center + start * packet_df - heterodyne) >= nyquist:
                start += 1
        if center_bin + (stop - 1) * stride == limit:
            if abs(center + (stop - 1) * packet_df - heterodyne) >= nyquist:
                stop -= 1
    for offset in range(start, stop):
        native_bin = (center_bin + offset * stride) % nfft
        rotation = roots[(offset * relative_col + phase_bias) % width]
        for c in range(data.shape[0]):
            data[c, offset + half] += spectrum[c, native_bin] * rotation
    return start < stop


def _partition_endpoint_to_wdm(
    block: _THMPartitionSpectrum,
    nmid: np.ndarray,
    nsize: np.ndarray,
    shape: WDMShape,
    channel_count: int,
) -> list[WDMChannel] | None:
    """Batch a native, unshifted endpoint with one common packet geometry."""

    layers = np.flatnonzero(nsize > 0)
    if not layers.size:
        return [_empty_channel(shape) for _ in range(channel_count)]
    width = int(nsize[layers[0]])
    center = int(nmid[layers[0]])
    half = width // 2
    time_col = center - half
    nfft = block.spectrum.shape[1]
    fft_cols, rem = divmod(nfft, shape.nf)
    origin_col = round(block.block_start / shape.DT)
    if (
        block.heterodyne_layer != 0 or block.sample_dt != shape.dt
        or rem or fft_cols < width or fft_cols % 2 or fft_cols % width
        or block.block_start != origin_col * shape.DT
        or width < 2 or width % 2 or time_col < 0 or time_col + width > shape.nt
        or layers[0] < 1 or layers[-1] >= shape.nf
        or np.any(nsize[layers] != width) or np.any(nmid[layers] != center)
    ):
        return None

    packet_start = time_col * shape.DT
    packet_stop = packet_start + width * shape.DT
    frequency = layers * shape.DF
    layers = layers[
        (frequency + shape.FB >= block.frequency_min - block.frequency_pad)
        & (frequency - shape.FB <= block.frequency_max + block.frequency_pad)
    ]
    if not layers.size or packet_stop <= block.nonzero_start or packet_start >= block.nonzero_stop:
        return [_empty_channel(shape) for _ in range(channel_count)]

    local = np.arange(width, dtype=np.int64)
    offset = local - half
    omega = np.arange(half + 1, dtype=np.float64) * (2.0 * PI / (width * shape.DT))
    window = phitilde(omega, shape)[np.abs(offset)]
    # f * DT = m/2 + offset/width. The origin rotation is a layer sign
    # times a shared vector, and the same grid gives exact native FFT bins.
    relative_col = shape.nt + time_col - origin_col
    window = window * np.exp((2j * PI / width) * ((offset * relative_col) % width))
    window[0] = 0.0
    native_offsets = offset * (fft_cols // width)
    normalization = math.sqrt(PI) / shape.DT
    batch_size = max(1, (1 << 20) // (channel_count * width))
    parts = []
    for first in range(0, layers.size, batch_size):
        modes = layers[first:first + batch_size]
        bins = modes[:, None] * (fft_cols // 2) + native_offsets[None, :]
        # Interior WDM layers always lie strictly inside (0, Nyquist)
        # except for the first offset bin, suppressed by the Meyer window.
        data = block.spectrum[:, bins]
        data[..., 0] = 0.0
        layer_sign = 1 - 2 * ((modes * relative_col) % 2)
        data *= window[None, None, :]
        data *= layer_sign[None, :, None]
        packet = np.fft.ifft(data, axis=-1)
        even = ((modes[:, None] + local[None, :]) % 2) == 0
        imag_sign = 1 - 2 * (modes % 2)
        parts.append(normalization * np.where(even, packet.real, imag_sign[:, None] * packet.imag))

    values = np.ascontiguousarray(parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1))
    values = values.reshape(channel_count, -1)
    mid = np.full(shape.nf, -1, dtype=np.int64)
    size = np.zeros(shape.nf, dtype=np.int64)
    mid[layers] = center
    size[layers] = width
    listn = np.tile(time_col + local, layers.size)
    listm = np.repeat(layers, width)
    empty = np.empty(0, dtype=np.float64)
    return [
        WDMChannel(empty, empty, empty, mid.copy(), size.copy(), listn.copy(), listm.copy(), v)
        for v in values
    ]


def _partition_blocks_to_wdm(
    blocks: Sequence[_THMPartitionSpectrum],
    nmid: np.ndarray,
    nsize: np.ndarray,
    shape: WDMShape,
    channel_count: int,
    *,
    quadratures: bool = False,
    frequency_moment_order: int = 0,
) -> list[WDMChannel] | tuple[list[WDMChannel], ...]:
    """Assemble native block bins before each local Meyer packet IFFT."""

    if frequency_moment_order not in (0, 1) or (frequency_moment_order and not quadratures):
        raise ValueError("frequency moments require quadratures and order 0 or 1")
    if not quadratures and len(blocks) == 1 and blocks[0].carrier_index == -1:
        endpoint = _partition_endpoint_to_wdm(blocks[0], nmid, nsize, shape, channel_count)
        if endpoint is not None:
            return endpoint

    groups: dict[int, list[int]] = {}
    time_pixel = shape.DT
    frequency_step = shape.DF
    frequency_band = shape.FB
    observation_time = shape.Tobs
    block_frequency_lower = np.asarray(
        [block.frequency_min - block.frequency_pad for block in blocks], dtype=np.float64
    )
    block_frequency_upper = np.asarray(
        [block.frequency_max + block.frequency_pad for block in blocks], dtype=np.float64
    )
    block_time_lower = np.asarray([block.nonzero_start for block in blocks], dtype=np.float64)
    block_time_upper = np.asarray([block.nonzero_stop for block in blocks], dtype=np.float64)
    native_geometry = [_native_packet_block_geometry(block, shape) for block in blocks]
    for layer in np.flatnonzero(nsize > 0):
        groups.setdefault(int(nsize[layer]), []).append(int(layer))
    output_nmid = np.full(shape.nf, -1, dtype=np.int64)
    output_nsize = np.zeros(shape.nf, dtype=np.int64)
    listn_parts: list[np.ndarray] = []
    listm_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    quadrature_parts: list[np.ndarray] = []
    moment_parts: list[np.ndarray] = []
    moment_quadrature_parts: list[np.ndarray] = []

    for packet_size, layers in groups.items():
        half = packet_size // 2
        base_n = np.arange(packet_size, dtype=np.int64)
        offsets = np.arange(-half, half, dtype=np.float64)
        packet_df = 1.0 / (float(packet_size) * time_pixel)
        omega = np.arange(0, half + 1, dtype=np.float64) * (2.0 * PI * packet_df)
        window = phitilde(omega, shape)[np.abs(base_n - half)]
        window[0] = 0.0
        roots = np.exp((2j * PI / packet_size) * base_n)
        normalization = math.sqrt(PI) / time_pixel
        # Bound the workspace even when a large set of layers shares one width.
        batch_size = max(1, (1 << 18) // (channel_count * packet_size))
        for start in range(0, len(layers), batch_size):
            batch_layers = np.asarray(layers[start:start + batch_size], dtype=np.int64)
            time_cols = nmid[batch_layers] - half
            packet_start = time_cols * time_pixel
            packet_stop = packet_start + packet_size * time_pixel
            frequency = batch_layers * frequency_step
            candidates = (
                (frequency[:, None] + frequency_band >= block_frequency_lower)
                & (frequency[:, None] - frequency_band <= block_frequency_upper)
                & (packet_stop[:, None] > block_time_lower)
                & (packet_start[:, None] < block_time_upper)
            )
            data = np.zeros((batch_layers.size, channel_count, packet_size), dtype=np.complex128)
            used = np.zeros(batch_layers.size, dtype=bool)
            for j, layer in enumerate(batch_layers):
                fgrid = None
                for block_index in np.flatnonzero(candidates[j]):
                    block = blocks[block_index]
                    fft_cols, origin_col = native_geometry[block_index]
                    if fft_cols >= packet_size and fft_cols % packet_size == 0 and packet_size % 2 == 0:
                        used[j] |= _accumulate_aligned_partition_bins(
                            data[j], block.spectrum, layer, block.heterodyne_layer, fft_cols,
                            shape.nt + time_cols[j] - origin_col, roots,
                            frequency_step, block.sample_dt, packet_df,
                        )
                    else:
                        if fgrid is None:
                            fgrid = frequency[j] + offsets * packet_df
                        used[j] |= _accumulate_partition_bins(
                            data[j], fgrid, block.spectrum, frequency_step,
                            block.heterodyne_layer, block.sample_dt,
                            observation_time + packet_start[j] - block.block_start,
                        )
            if not np.any(used):
                continue
            if not np.all(used):
                data = data[used]
                batch_layers = batch_layers[used]
                time_cols = time_cols[used]
            even = ((batch_layers[:, None, None] + base_n) % 2) == 0
            imag_sign = 1 - 2 * (batch_layers[:, None, None] % 2)
            output_time = time_cols[:, None] + base_n
            keep = ((output_time >= 0) & (output_time < shape.nt)).ravel()
            listn_parts.append(output_time.ravel()[keep])
            listm_parts.append(np.repeat(batch_layers, packet_size)[keep])
            output_nmid[batch_layers] = time_cols + half
            output_nsize[batch_layers] = packet_size

            def project(window, real_parts, imag_parts):
                packet = np.fft.ifft(data * window, axis=-1)
                real = normalization * np.where(even, packet.real, imag_sign * packet.imag)
                real_parts.append(real.transpose(1, 0, 2).reshape(channel_count, -1)[:, keep])
                if imag_parts is not None:
                    imag = normalization * np.where(even, -packet.imag, imag_sign * packet.real)
                    imag_parts.append(imag.transpose(1, 0, 2).reshape(channel_count, -1)[:, keep])

            project(window, value_parts, quadrature_parts if quadratures else None)
            if frequency_moment_order:
                project(window * offsets * packet_df, moment_parts, moment_quadrature_parts)

    listn = np.concatenate(listn_parts) if listn_parts else np.empty(0, dtype=np.int64)
    listm = np.concatenate(listm_parts) if listm_parts else np.empty(0, dtype=np.int64)
    empty = np.empty(0, dtype=np.float64)

    def pack(parts: list[np.ndarray]) -> list[WDMChannel]:
        values = np.ascontiguousarray(np.concatenate(parts, axis=1)) if parts else np.empty((channel_count, 0))
        return [
            WDMChannel(empty, empty, empty, output_nmid.copy(), output_nsize.copy(),
                       listn.copy(), listm.copy(), v)
            for v in values
        ]

    channels = pack(value_parts)
    if not quadratures:
        return channels
    quadrature_channels = pack(quadrature_parts)
    if not frequency_moment_order:
        return channels, quadrature_channels
    return channels, quadrature_channels, pack(moment_parts), pack(moment_quadrature_parts)


def _build_response_envelope_splines(
    tdi: THMTDIGrid,
    intrinsic: THMIntrinsicGrid,
    channel_indices: Sequence[int],
) -> tuple[list, list, list]:
    """Factor each sparse TDI family into carrier phasor times envelope."""

    real_splines: list = []
    imag_splines: list = []
    phase_splines = _model_phase_splines(intrinsic)
    for carrier in range(len(tdi.modes)):
        # The response grid resolves the slow detector envelope, not the
        # increasingly rapid carrier phase.  Restore the latter from the
        # independently refined intrinsic spline, as in the C implementation.
        phase = tdi.reference_phase[carrier]
        phasor_conjugate = np.exp(-1j * phase)
        for channel in channel_indices:
            # raw_mf is the +pi/2 folded-carrier response, hence
            # raw_m - i raw_mf is the positive-frequency analytic signal.
            analytic = (
                np.asarray(tdi.raw_m[channel, carrier], dtype=np.float64)
                - 1j * np.asarray(tdi.raw_mf[channel, carrier], dtype=np.float64)
            )
            envelope = analytic * phasor_conjugate
            real_splines.append(make_ap_spline(tdi.time, envelope.real))
            imag_splines.append(make_ap_spline(tdi.time, envelope.imag))
    return real_splines, imag_splines, phase_splines


def _partition_pixel_plans(
    tdi: THMTDIGrid,
    endpoint_start: float,
    endpoint_rise: float,
    waveform_stop: float,
    shape: WDMShape,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Construct compact early and common-endpoint packet supports."""

    early_mid = np.full(shape.nf, -1, dtype=np.int64)
    early_size = np.zeros(shape.nf, dtype=np.int64)
    endpoint_stop = min(endpoint_start + endpoint_rise, float(tdi.time[-1]))
    endpoint_frequency_low = math.inf
    endpoint_frequency_high = 0.0
    for track in tdi.intrinsic_frequency:
        local_mid, local_size = wdm_pixels_range(
            tdi.time,
            track,
            float(tdi.time[0]),
            endpoint_stop,
            shape,
        )
        merge_pixel_plans(early_mid, early_size, local_mid, local_size, shape)
        mask = (
            (tdi.time >= endpoint_start)
            & (tdi.time <= waveform_stop)
            & np.isfinite(track)
            & (track > 0.0)
        )
        if np.any(mask):
            endpoint_frequency_low = min(
                endpoint_frequency_low, float(np.min(track[mask]))
            )
            endpoint_frequency_high = max(
                endpoint_frequency_high, float(np.max(track[mask]))
            )
    if not math.isfinite(endpoint_frequency_low):
        endpoint_frequency_low = max(shape.DF, float(np.min(tdi.intrinsic_frequency[:, -1])))
        endpoint_frequency_high = float(np.max(tdi.intrinsic_frequency[:, -1]))
    margin = shape.FB + PARTITION_FFT_MARGIN_CYCLES / max(endpoint_rise, shape.dt)
    endpoint_frequency_start = max(0.0, endpoint_frequency_low - margin)
    endpoint_frequency_stop = min(
        (shape.nf - 1) * shape.DF + shape.FB,
        endpoint_frequency_high + margin,
    )
    endpoint_mid = np.full(shape.nf, -1, dtype=np.int64)
    endpoint_size = np.zeros(shape.nf, dtype=np.int64)
    mlo = max(1, int(math.ceil((endpoint_frequency_start - shape.FB) / shape.DF)))
    mhi = min(
        shape.nf - 1,
        int(math.floor((endpoint_frequency_stop + shape.FB) / shape.DF)),
    )
    center, packet_size = _packet_plan_from_bounds(
        int(math.floor(endpoint_start / shape.DT)),
        int(math.ceil(waveform_stop / shape.DT)),
        shape,
    )
    if mhi >= mlo:
        endpoint_mid[mlo : mhi + 1] = center
        endpoint_size[mlo : mhi + 1] = packet_size
    return (
        early_mid,
        early_size,
        endpoint_mid,
        endpoint_size,
        endpoint_frequency_start,
        endpoint_frequency_stop,
    )


def _block_sample_bound(
    start: float, dt: float, count: int, boundary: float, *, right: bool = False,
) -> int:
    """Search the original sample lattice without materializing its padded tail."""

    lo, hi = 0, count
    while lo < hi:
        mid = (lo + hi) // 2
        t = start + dt * mid
        if t < boundary or (right and t == boundary):
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, inline="always")
def _advance_block_spline(x, t, interval):
    while interval < x.size - 2 and t >= x[interval + 1]:
        interval += 1
    while interval > 0 and t < x[interval]:
        interval -= 1
    return interval


@njit(cache=True, inline="always")
def _block_ramp(t, start, stop):
    if t <= start:
        return 0.0
    if t >= stop:
        return 1.0
    return 0.5 * (1.0 - math.cos(PI * ((t - start) / (stop - start))))


@njit(cache=True)
def _fill_early_block_samples(
    out, carrier, first, stop, origin, dt, rise_start, rise_stop, fall_start, fall_stop,
    heterodyne_omega, response_knots, phase_knots, orbit_knots,
    real_coeffs, imag_coeffs, phase_coeffs, position_coeffs, propagation,
):
    # Only the live interval is traversed. A single response interval lookup
    # serves both Cartesian components and all channels at a given time.
    initial_time = origin + dt * first
    envelope_interval = _spline_interval_jit(response_knots, initial_time)
    phase_interval = _spline_interval_jit(phase_knots, initial_time)
    has_orbit = orbit_knots.size > 0
    orbit_interval = _spline_interval_jit(orbit_knots, initial_time) if has_orbit else 0
    channel_count = out.shape[0]
    for j in range(first, stop):
        t = origin + dt * j
        u = t
        if has_orbit:
            orbit_interval = _advance_block_spline(orbit_knots, t, orbit_interval)
            x = _spline_eval_stack_at_jit(orbit_knots, position_coeffs, 0, t, orbit_interval)
            y = _spline_eval_stack_at_jit(orbit_knots, position_coeffs, 1, t, orbit_interval)
            z = _spline_eval_stack_at_jit(orbit_knots, position_coeffs, 2, t, orbit_interval)
            u -= x * propagation[0] + y * propagation[1] + z * propagation[2]
        envelope_interval = _advance_block_spline(response_knots, t, envelope_interval)
        phase_interval = _advance_block_spline(phase_knots, u, phase_interval)
        phase = _spline_eval_stack_at_jit(phase_knots, phase_coeffs, carrier, u, phase_interval)
        phase -= heterodyne_omega * (t - origin)
        weight = 1.0
        if rise_stop > rise_start:
            weight *= _block_ramp(t, rise_start, rise_stop)
        if fall_stop > fall_start:
            weight *= 1.0 - _block_ramp(t, fall_start, fall_stop)
        cp, sp = weight * math.cos(phase), weight * math.sin(phase)
        for channel in range(channel_count):
            i = carrier * channel_count + channel
            re = _spline_eval_stack_at_jit(response_knots, real_coeffs, i, t, envelope_interval)
            im = _spline_eval_stack_at_jit(response_knots, imag_coeffs, i, t, envelope_interval)
            out[channel, j] = complex(re * cp - im * sp, re * sp + im * cp)


class _EarlyBlockSampler:
    """Pack shared spline knots once for the early analytic FFT samples."""

    def __init__(self, real, imag, phase, channel_count, *, source=None, p_splines=None):
        self.splines = real, imag, phase
        self.channel_count = channel_count
        self.source = source
        self.p_splines = p_splines
        self.packed = None
        if NUMBA_AVAILABLE and channel_count:
            if p_splines is None:
                # Intrinsic polarizations (Tapestry) have no detector time map.
                orbit_knots = np.empty(0)
                position_coeffs = np.empty((0, 0, 0))
                propagation = np.empty(0)
            else:
                orbit_knots = p_splines[0].x
                position_coeffs = _stack_spline_coefficients(p_splines[:3])
                propagation = sky_vectors(source)[2]
            self.packed = (
                real[0].x, phase[0].x, orbit_knots,
                _stack_spline_coefficients(real), _stack_spline_coefficients(imag),
                _stack_spline_coefficients(phase), position_coeffs, propagation,
            )

    def sample(
        self, carrier, origin, dt, count, live_start, live_stop,
        rise_start, rise_stop, fall_start, fall_stop, heterodyne_frequency,
    ):
        first = _block_sample_bound(origin, dt, count, live_start)
        stop = _block_sample_bound(origin, dt, count, live_stop, right=True)
        out = np.zeros((self.channel_count, count), dtype=np.complex128)
        if first >= stop or not self.channel_count:
            return out
        omega = 2.0 * PI * heterodyne_frequency
        if self.packed is not None:
            _fill_early_block_samples(
                out, carrier, first, stop, origin, dt,
                rise_start, rise_stop, fall_start, fall_stop, omega, *self.packed,
            )
        else:
            real, imag, phase = self.splines
            times = origin + dt * np.arange(first, stop)
            weight = np.ones(times.size, dtype=np.float64)
            if rise_stop > rise_start:
                weight *= _smooth_step(times, rise_start, rise_stop)
            if fall_stop > fall_start:
                weight *= 1.0 - _smooth_step(times, fall_start, fall_stop)
            u = (spacecraft0_reference_time(times, self.source, self.p_splines)
                 if self.p_splines is not None else times)
            phasor = weight * np.exp(1j * (phase[carrier](u) - omega * (times - origin)))
            for channel in range(self.channel_count):
                i = carrier * self.channel_count + channel
                out[channel, first:stop] = (real[i](times) + 1j * imag[i](times)) * phasor
        return out


@lru_cache(maxsize=7)
def _early_fft_roots(nfft: int) -> np.ndarray:
    # One table per power-of-two length; the size limits below bound the
    # total cache at 8 MiB independently of the waveform parameters.
    quarter = nfft // 4
    roots = np.empty(nfft, dtype=np.complex128)
    first = roots[:quarter]
    np.exp((-2j * PI / nfft) * np.arange(quarter), out=first)
    roots[quarter:2 * quarter] = -1j * first
    roots[2 * quarter:3 * quarter] = -first
    roots[3 * quarter:] = 1j * first
    return roots


@njit(cache=True)
def _pack_early_fft_residues(work, samples, roots, live_stop):
    for residue in range(work.shape[1]):
        for n in range(live_stop):
            root = roots[residue * n]
            for channel in range(samples.shape[0]):
                work[channel, residue, n] = samples[channel, n] * root


def _early_block_fft(
    samples: np.ndarray,
    origin: float,
    dt: float,
    live_end: float,
) -> np.ndarray:
    """Transform disposable block samples without changing the native bins."""

    nfft = samples.shape[1]
    live_stop = _block_sample_bound(origin, dt, nfft, live_end, right=True)
    if live_stop == 0:
        return samples
    width = _next_power_of_two(live_stop)
    radix = nfft // width
    if NUMBA_AVAILABLE and 4096 <= nfft <= 262144 and radix >= 4 and not (nfft & (nfft - 1)):
        # With a zero tail past width, bin k = q*radix + p is bin q of a
        # width-point FFT modulated by exp(-2*pi*i*p*n/nfft).
        work = np.zeros((samples.shape[0], radix, width), dtype=np.complex128)
        _pack_early_fft_residues(work, samples, _early_fft_roots(nfft), live_stop)
        if _NUMPY_FFT_OUT:
            np.fft.fft(work, axis=-1, out=work)
        else:
            work = np.fft.fft(work, axis=-1)
        work *= dt
        samples.reshape(samples.shape[0], width, radix)[:] = work.transpose(0, 2, 1)
        return samples
    if _NUMPY_FFT_OUT:
        np.fft.fft(samples, axis=-1, out=samples)
    else:
        samples = np.fft.fft(samples, axis=-1)
    samples *= dt
    return samples


def _build_partitioned_early_blocks(
    tdi: THMTDIGrid,
    intrinsic: THMIntrinsicGrid,
    channel_indices: Sequence[int],
    early_mid: np.ndarray,
    early_size: np.ndarray,
    endpoint_start: float,
    endpoint_rise: float,
    shape: WDMShape,
    *,
    source: SourceParams,
    p_splines,
    bandwidth_hz: float,
    roll_seconds: float,
) -> tuple[list[_THMPartitionSpectrum], list[THMPartitionBlockDiagnostic], int]:
    """Build all per-carrier blocks from shared Cartesian response envelopes."""

    if bandwidth_hz <= 2.0 * shape.FB:
        raise ValueError("partition FFT bandwidth must exceed the Meyer support width")
    if roll_seconds <= 0.0:
        raise ValueError("partition FFT roll must be positive")
    times = np.asarray(tdi.time, dtype=np.float64)
    time_start = max(0.0, float(times[0]))
    plan_stop = min(float(endpoint_start), float(times[-1]))
    endpoint_support_stop = min(
        float(endpoint_start) + float(endpoint_rise), float(times[-1])
    )
    start_pixel = max(0, int(math.floor(time_start / shape.DT)))
    endpoint_pixel = min(shape.nt, int(math.floor(plan_stop / shape.DT)))
    endpoint_support_pixel = min(
        shape.nt, int(math.ceil(endpoint_support_stop / shape.DT))
    )
    if endpoint_pixel <= start_pixel:
        raise RuntimeError("THM partition ends before its first time pixel")
    roll_pixels = max(1, int(math.ceil(roll_seconds / shape.DT)))
    real_splines, imag_splines, phase_splines = _build_response_envelope_splines(
        tdi, intrinsic, channel_indices
    )
    channel_count = len(channel_indices)
    sampler = _EarlyBlockSampler(
        real_splines, imag_splines, phase_splines, channel_count,
        source=source, p_splines=p_splines,
    )
    blocks: list[_THMPartitionSpectrum] = []
    diagnostics: list[THMPartitionBlockDiagnostic] = []
    total_samples = 0

    for carrier, track_values in enumerate(tdi.intrinsic_frequency):
        track = np.asarray(track_values, dtype=np.float64)
        tiles: list[tuple[int, int]] = []
        tile_lo = start_pixel
        while tile_lo < endpoint_pixel:
            remaining = endpoint_pixel - tile_lo

            def width_fits(width: int) -> bool:
                support_lo = max(tile_lo - roll_pixels, start_pixel)
                support_hi = min(
                    tile_lo + width + roll_pixels, endpoint_support_pixel
                )
                fmin, fmax = _track_range_linear(
                    times,
                    track,
                    float(support_lo) * shape.DT,
                    float(support_hi) * shape.DT,
                )
                center = max(abs(fmin), abs(fmax))
                intrinsic_margin = 3.0e-4 * center + 4.0 / (365.25 * 86400.0)
                return (
                    abs(fmax - fmin)
                    + 2.0 * (shape.FB + intrinsic_margin)
                    <= bandwidth_hz
                )

            width = 1 << (remaining.bit_length() - 1)
            selected = 0
            while width >= 1:
                if width_fits(width):
                    selected = width
                    break
                width //= 2
            selected = max(selected, 1)
            tile_hi = min(tile_lo + selected, endpoint_pixel)
            tiles.append((tile_lo, tile_hi))
            tile_lo = tile_hi

        boundaries = np.asarray(
            [float(tile_hi) * shape.DT for _, tile_hi in tiles], dtype=np.float64
        )
        boundary_roll = np.full(len(tiles), roll_seconds, dtype=np.float64)
        for index in range(max(len(tiles) - 1, 0)):
            available = boundaries[index + 1] - boundaries[index]
            boundary_roll[index] = max(
                min(roll_seconds, available, plan_stop - boundaries[index]),
                shape.DT,
            )

        for index, (tile_lo, tile_hi) in enumerate(tiles):
            nonzero_start = time_start if index == 0 else boundaries[index - 1]
            nonzero_stop = (
                boundaries[index] + boundary_roll[index]
                if index < len(tiles) - 1
                else endpoint_support_stop
            )
            nonzero_stop = min(nonzero_stop, float(times[-1]), shape.Tobs)
            if nonzero_stop <= nonzero_start:
                continue
            rise_start = time_start if index == 0 else boundaries[index - 1]
            rise_stop = (
                rise_start if index == 0 else rise_start + boundary_roll[index - 1]
            )
            fall_start = boundaries[index] if index < len(tiles) - 1 else endpoint_start
            fall_stop = (
                fall_start + boundary_roll[index]
                if index < len(tiles) - 1
                else endpoint_start + endpoint_rise
            )
            fmin, fmax = _track_range_linear(
                times, track, nonzero_start, nonzero_stop
            )
            frequency_pad = shape.FB
            for duration in (rise_stop - rise_start, fall_stop - fall_start):
                if duration > 0.0:
                    frequency_pad = max(
                        frequency_pad,
                        shape.FB + PARTITION_FFT_MARGIN_CYCLES / duration,
                    )
            layer_lo = max(1, int(math.floor((fmin - frequency_pad) / shape.DF)))
            layer_hi = min(
                shape.nf - 1,
                int(math.ceil((fmax + frequency_pad) / shape.DF)),
            )
            heterodyne_layer = _centered_even_heterodyne_layer(layer_lo, layer_hi)
            shifted_extent = max(
                abs(layer_lo - heterodyne_layer),
                abs(layer_hi - heterodyne_layer),
                1,
            )
            local_bins = min(
                shape.nf,
                _next_power_of_two(
                    shifted_extent + PARTITION_FFT_NYQUIST_GUARD_LAYERS + 1
                ),
            )
            local_bins = coarsen_partition_sampling(
                local_bins, fmin, fmax, heterodyne_layer, frequency_pad - shape.FB, shape,
            )
            sample_start = math.floor(nonzero_start / shape.DT) * shape.DT
            support_pixels = max(
                1, int(math.ceil((nonzero_stop - sample_start) / shape.DT))
            )
            packet_time_pixels = _next_power_of_two(
                support_pixels + 2 * shape.mult
            )
            for layer in np.flatnonzero(early_size > 0):
                packet_start = (
                    float(early_mid[layer]) - 0.5 * float(early_size[layer])
                ) * shape.DT
                packet_stop = packet_start + float(early_size[layer]) * shape.DT
                layer_lower = float(layer) * shape.DF - shape.FB
                layer_upper = float(layer) * shape.DF + shape.FB
                if layer_upper < fmin - frequency_pad or layer_lower > fmax + frequency_pad:
                    continue
                if packet_stop <= nonzero_start or packet_start >= nonzero_stop:
                    continue
                packet_time_pixels = max(packet_time_pixels, int(early_size[layer]))
            packet_time_pixels = min(packet_time_pixels, shape.nt)
            sample_dt = shape.DT / float(local_bins)
            sample_count = packet_time_pixels * local_bins
            live_end = min(nonzero_stop, float(times[-1]), shape.Tobs)
            residual = sampler.sample(
                carrier, sample_start, sample_dt, sample_count,
                max(nonzero_start, float(times[0])), live_end,
                rise_start, rise_stop, fall_start, fall_stop, heterodyne_layer * shape.DF,
            )
            spectrum = _early_block_fft(residual, sample_start, sample_dt, live_end)
            blocks.append(
                _THMPartitionSpectrum(
                    carrier_index=carrier,
                    block_start=sample_start,
                    nonzero_start=nonzero_start,
                    nonzero_stop=nonzero_stop,
                    frequency_min=fmin,
                    frequency_max=fmax,
                    frequency_pad=frequency_pad,
                    heterodyne_layer=heterodyne_layer,
                    sample_dt=sample_dt,
                    spectrum=spectrum,
                )
            )
            diagnostics.append(
                THMPartitionBlockDiagnostic(
                    carrier_index=carrier,
                    block_index=index,
                    sample_start=sample_start,
                    sample_dt=sample_dt,
                    sample_count=sample_count,
                    nonzero_start=nonzero_start,
                    nonzero_stop=nonzero_stop,
                    frequency_min=fmin,
                    frequency_max=fmax,
                    heterodyne_frequency=float(heterodyne_layer) * shape.DF,
                )
            )
            total_samples += sample_count
    return blocks, diagnostics, total_samples


def _delay_sampled_polarization_sum(
    times: np.ndarray,
    source: SourceParams,
    constellation,
    channel_indices: Sequence[int],
    knots: np.ndarray,
    frequency_bound: np.ndarray,
    evaluate: Callable[[np.ndarray], np.ndarray],
    data_dt: float,
    tdi_generation: int,
    *,
    extrapolate_source: bool = False,
    zero_after_support: bool = False,
) -> np.ndarray | None:
    """Interpolate two summed analytic polarizations before applying TDI."""

    if tdi_generation == 1:
        geometry = _response_geometry(times, source, constellation)
        terms = [
            _tdi_delays_and_coefficients(TRIPLES[channel], times, *geometry)
            for channel in channel_indices
        ]
        first_delay = min(float(delays.min()) for delays, _, _ in terms)
        last_delay = max(float(delays.max()) for delays, _, _ in terms)
        outside_source = first_delay < knots[0] or last_delay > knots[-1]
        if zero_after_support and first_delay >= knots[-1]:
            return np.zeros((len(channel_indices), times.size), dtype=np.complex128)
        delay_evaluations = sum(delays.size for delays, _, _ in terms)
        needs_extrapolation = first_delay < knots[0] or (last_delay > knots[-1] and not zero_after_support)
        if needs_extrapolation and not extrapolate_source:
            return None
        lower = max(float(knots[0]), first_delay)
        upper = min(float(knots[-1]), last_delay)
    elif tdi_generation == 2:
        margin = CONSTELLATION_LIGHT_TIME_SECONDS + 8.0 * NOMINAL_ARM_LIGHT_TIME_SECONDS
        lower = max(float(knots[0]), float(times[0]) - margin)
        upper = min(float(knots[-1]), float(times[-1]) + margin)
        delay_evaluations = 3 * 32 * times.size
    else:
        raise ValueError("tdi_generation must be 1 or 2")
    if upper <= lower:
        return None

    # Resolve each part of the window locally, rather than sampling the
    # entire endpoint at the cadence required by its ringdown.
    edges = np.linspace(lower, upper, 33)
    lo = np.searchsorted(knots, edges[:-1], side="right") - 1
    hi = np.searchsorted(knots, edges[1:], side="left")
    local_maximum = np.array([
        np.max(frequency_bound[a:b]) for a, b in zip(lo, hi)
    ])
    inverse_step = np.maximum(2.0 / data_dt, 32.0 * local_maximum)
    samples_per_segment = np.ceil(np.diff(edges) * inverse_step)
    count = 1.0 + samples_per_segment.sum()
    if not count < min(delay_evaluations, 1_000_000):
        return None
    source_times = np.concatenate([
        np.linspace(start, stop, int(ns), endpoint=False)
        for start, stop, ns in zip(edges[:-1], edges[1:], samples_per_segment)
    ] + [np.array([upper])])
    polarization_spline = CubicSpline(source_times, evaluate(source_times), extrapolate=False)
    if tdi_generation == 1:
        response = np.empty((len(channel_indices), times.size), dtype=np.complex128)
        for index, (delays, plus, cross) in enumerate(terms):
            # Each delay word is monotone across output time. Evaluate one
            # word at a time in memory order to reuse the spline intervals.
            words = delays.T
            if outside_source:
                sampled = (words >= lower) & (words <= upper)
                values = np.zeros((*words.shape, 2), dtype=np.complex128)
                values[sampled] = polarization_spline(words[sampled])
                # Preserve the original THM spline extrapolation in this tail.
                outside = ~sampled if not zero_after_support else (~sampled & (words < knots[-1]))
                if np.any(outside):
                    values[outside] = evaluate(words[outside])
            else:
                values = polarization_spline(words)
            response[index] = np.sum(plus.T * values[..., 0] + cross.T * values[..., 1], axis=0)
        return response

    def polarizations(delays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        live = (delays >= knots[0]) & (delays <= knots[-1])
        sampled = live & (delays >= lower) & (delays <= upper)
        values = np.zeros((delays.size, 2), dtype=np.complex128)
        values[sampled] = polarization_spline(delays[sampled])
        outside = live & ~sampled
        if np.any(outside):
            values[outside] = evaluate(delays[outside])
        return values[:, 0], values[:, 1]

    return complex_tdi2(
        times, source.ecliptic_colatitude, source.ecliptic_longitude,
        constellation[2], polarizations,
    )[list(channel_indices), 0]


def _sampled_thm_endpoint_tdi(
    times: np.ndarray,
    source: SourceParams,
    intrinsic: THMIntrinsicGrid,
    constellation,
    channel_indices: Sequence[int],
    data_dt: float,
    tdi_generation: int,
) -> np.ndarray | None:
    knots = intrinsic.waveform_time
    amplitude, frequency = intrinsic.model_amplitude, intrinsic.model_frequency
    phase_splines = _model_phase_splines(intrinsic)
    amplitude_splines = [make_ap_spline(knots, row) for row in amplitude]
    projection = folded_projection(source, intrinsic.modes)
    plus = projection[:, 0] - 1j * projection[:, 1]
    cross = projection[:, 2] - 1j * projection[:, 3]
    peak_frequency = np.max(np.abs(frequency), axis=0)
    frequency_bound = np.maximum(peak_frequency[:-1], peak_frequency[1:])

    def evaluate(source_times: np.ndarray) -> np.ndarray:
        polarizations = np.zeros((source_times.size, 2), dtype=np.complex128)
        for amp, phi, p, c in zip(amplitude_splines, phase_splines, plus, cross):
            carrier = amp(source_times) * np.exp(1j * phi(source_times))
            polarizations[:, 0] += p * carrier
            polarizations[:, 1] += c * carrier
        return polarizations

    return _delay_sampled_polarization_sum(
        times, source, constellation, channel_indices, knots, frequency_bound,
        evaluate, data_dt, tdi_generation, extrapolate_source=True,
    )


@njit(cache=True)
def _sum_tdi1_delayed_carriers(delays, plus, cross, projection, knots, amplitude, phase):
    """Evaluate the existing source splines and reduce directly to one channel."""

    response = np.empty(delays.shape[0], dtype=np.complex128)
    for i in range(delays.shape[0]):
        real = 0.0
        imag = 0.0
        for j in range(delays.shape[1]):
            u = delays[i, j]
            interval = _spline_interval_jit(knots, u)
            for mode in range(projection.shape[0]):
                a = _spline_eval_stack_at_jit(knots, amplitude, mode, u, interval)
                phi = _spline_eval_stack_at_jit(knots, phase, mode, u, interval)
                cp, sp = math.cos(phi), math.sin(phi)
                co = plus[i, j] * projection[mode, 0] + cross[i, j] * projection[mode, 2]
                si = plus[i, j] * projection[mode, 1] + cross[i, j] * projection[mode, 3]
                real += a * (co * cp + si * sp)
                imag += a * (co * sp - si * cp)
        response[i] = complex(real, imag)
    return response


def _direct_thm_endpoint_tdi(
    times: np.ndarray,
    source: SourceParams,
    intrinsic: THMIntrinsicGrid,
    constellation,
    channel_indices: Sequence[int],
    tdi_generation: int,
) -> np.ndarray:
    if tdi_generation == 1 and NUMBA_AVAILABLE:
        intrinsic = _intrinsic_endpoint_view(intrinsic)
        knots = intrinsic.spline_time
        amp = _stack_spline_coefficients(
            [make_ap_spline(knots, values) for values in intrinsic.amplitude]
        )
        phase = _stack_spline_coefficients(_thm_response_phase_splines(intrinsic))
        projection = folded_projection(source, intrinsic.modes)
        geometry = _response_geometry(times, source, constellation)
        response = np.empty((len(channel_indices), times.size), dtype=np.complex128)
        for index, channel in enumerate(channel_indices):
            delays, plus, cross = _tdi_delays_and_coefficients(
                TRIPLES[channel], times, *geometry
            )
            response[index] = _sum_tdi1_delayed_carriers(
                delays, plus, cross, projection, knots, amp, phase
            )
        return response
    direct = _response_from_modes(
        times, source, intrinsic, constellation,
        extract_carrier_ap=False, tdi_generation=tdi_generation, intrinsic_source=True,
    )
    indices = list(channel_indices)
    return np.sum(direct.raw_m[indices] - 1j * direct.raw_mf[indices], axis=1)


def _build_partition_endpoint_block(
    source: SourceParams,
    intrinsic: THMIntrinsicGrid,
    constellation,
    channel_indices: Sequence[int],
    endpoint_mid: np.ndarray,
    endpoint_size: np.ndarray,
    endpoint_start: float,
    endpoint_rise: float,
    waveform_stop: float,
    endpoint_frequency_start: float,
    endpoint_frequency_stop: float,
    shape: WDMShape,
    tdi_generation: int = 1,
    summed_endpoint: bool | None = None,
) -> tuple[_THMPartitionSpectrum, int]:
    """Build the one full-cadence, all-carrier analytic endpoint transform."""

    sample_start = math.floor(endpoint_start / shape.DT) * shape.DT
    support_pixels = max(
        1, int(math.ceil((waveform_stop - sample_start) / shape.DT))
    )
    packet_time_pixels = _next_power_of_two(support_pixels + 2 * shape.mult)
    active_sizes = endpoint_size[endpoint_size > 0]
    if active_sizes.size:
        packet_time_pixels = max(packet_time_pixels, int(np.max(active_sizes)))
    packet_time_pixels = min(packet_time_pixels, shape.nt)
    sample_count = packet_time_pixels * shape.nf
    sample_times = sample_start + shape.dt * np.arange(sample_count)
    live = (
        (sample_times >= endpoint_start)
        & (sample_times <= waveform_stop)
        & (sample_times >= intrinsic.response_time[0])
    )
    analytic = np.zeros((len(channel_indices), sample_count), dtype=np.complex128)
    if np.any(live):
        live_times = sample_times[live]
        use_sampled_sum = tdi_generation == 2 if summed_endpoint is None else summed_endpoint
        response = (
            _sampled_thm_endpoint_tdi(
                live_times, source, intrinsic, constellation, channel_indices,
                shape.dt, tdi_generation,
            )
            if use_sampled_sum and len(intrinsic.modes) > 1 else None
        )
        if response is None:
            response = _direct_thm_endpoint_tdi(
                live_times, source, intrinsic, constellation, channel_indices, tdi_generation,
            )
        weight = _smooth_step(
            live_times, endpoint_start, endpoint_start + endpoint_rise
        )
        # The physical ringdown is negligible at waveform_stop.  A one-sample
        # numerical close avoids extending an ordinary long taper before the
        # merger, matching the current C endpoint construction.
        weight *= 1.0 - _smooth_step(
            live_times, waveform_stop, waveform_stop + shape.dt
        )
        analytic[:, live] = weight * response
    spectrum = np.fft.fft(analytic, axis=1) * shape.dt
    block = _THMPartitionSpectrum(
        carrier_index=-1,
        block_start=sample_start,
        nonzero_start=endpoint_start,
        nonzero_stop=waveform_stop + shape.dt,
        frequency_min=endpoint_frequency_start,
        frequency_max=endpoint_frequency_stop,
        frequency_pad=shape.FB,
        heterodyne_layer=0,
        sample_dt=shape.dt,
        spectrum=spectrum,
    )
    return block, sample_count


def _generate_partitioned_wdm(
    source: SourceParams,
    shape: WDMShape,
    intrinsic: THMIntrinsicGrid,
    tdi: THMTDIGrid,
    constellation,
    channel_indices: Sequence[int],
    endpoint_start: float,
    endpoint_rise: float,
    waveform_stop: float,
    *,
    bandwidth_hz: float,
    roll_seconds: float,
    tdi_generation: int = 1,
    summed_endpoint: bool | None = None,
) -> tuple[dict[str, WDMChannel], dict[str, tuple[THMCarrierFourier, ...]], dict[str, float]]:
    """Complex partitioned-FFT path shared by aligned-spin THM carriers."""

    local_timings: dict[str, float] = {}
    endpoint_start = float(endpoint_start)
    endpoint_rise = float(endpoint_rise)
    waveform_stop = min(shape.Tobs, float(waveform_stop))
    local_timings["partition_endpoint_start"] = endpoint_start
    local_timings["partition_endpoint_rise"] = endpoint_rise
    local_timings["partition_waveform_stop"] = waveform_stop
    start = time.perf_counter()
    (
        early_mid,
        early_size,
        endpoint_mid,
        endpoint_size,
        endpoint_frequency_start,
        endpoint_frequency_stop,
    ) = _partition_pixel_plans(
        tdi, endpoint_start, endpoint_rise, waveform_stop, shape
    )
    local_timings["partition_plan"] = time.perf_counter() - start

    start = time.perf_counter()
    early_blocks, diagnostics, early_samples = _build_partitioned_early_blocks(
        tdi,
        intrinsic,
        channel_indices,
        early_mid,
        early_size,
        endpoint_start,
        endpoint_rise,
        shape,
        source=source,
        p_splines=constellation[2],
        bandwidth_hz=bandwidth_hz,
        roll_seconds=roll_seconds,
    )
    local_timings["partition_early_fft"] = time.perf_counter() - start

    start = time.perf_counter()
    endpoint_block, endpoint_samples = _build_partition_endpoint_block(
        source,
        intrinsic,
        constellation,
        channel_indices,
        endpoint_mid,
        endpoint_size,
        endpoint_start,
        endpoint_rise,
        waveform_stop,
        endpoint_frequency_start,
        endpoint_frequency_stop,
        shape,
        tdi_generation=tdi_generation,
        summed_endpoint=summed_endpoint,
    )
    # The physical track does not bound the frequency width introduced by
    # the common endpoint taper.  Retain its measured FFT tail before
    # constructing the sparse Meyer packets.
    spectrum_power = np.sum(np.abs(endpoint_block.spectrum[:, :endpoint_samples//2+1])**2,
                            axis=0)
    total_spectrum_power = float(np.sum(spectrum_power))
    if total_spectrum_power > 0.0:
        tail = np.cumsum(spectrum_power[::-1])[::-1]
        occupied = np.flatnonzero(tail > 1.0e-8*total_spectrum_power)
        spectral_stop = (float(occupied[-1])/(endpoint_samples*shape.dt)
                         if occupied.size else endpoint_frequency_stop)
        spectral_stop = min(0.5/shape.dt,
                            max(endpoint_frequency_stop, spectral_stop+shape.FB))
        old_mhi = int(np.flatnonzero(endpoint_size > 0)[-1])
        new_mhi = min(shape.nf-1,
                      int(math.floor((spectral_stop+shape.FB)/shape.DF)))
        if new_mhi > old_mhi:
            endpoint_mid[old_mhi+1:new_mhi+1] = endpoint_mid[old_mhi]
            endpoint_size[old_mhi+1:new_mhi+1] = endpoint_size[old_mhi]
            endpoint_block.frequency_max = spectral_stop
        local_timings["partition_endpoint_tail_last_layer"] = float(new_mhi)
    local_timings["partition_endpoint_fft"] = time.perf_counter() - start

    start = time.perf_counter()
    early_channels = _partition_blocks_to_wdm(
        early_blocks, early_mid, early_size, shape, len(channel_indices)
    )
    endpoint_channels = _partition_blocks_to_wdm(
        (endpoint_block,), endpoint_mid, endpoint_size, shape, len(channel_indices)
    )
    merged = _merge_sparse_channel_lists(early_channels, endpoint_channels, shape)
    channels_out = {CHANNELS[channel]: result for channel, result in zip(channel_indices, merged)}
    carrier_fourier = {name: () for name in channels_out}
    local_timings["partition_packet_wdm"] = time.perf_counter() - start
    local_timings["partition_blocks"] = float(len(diagnostics) + 1)
    local_timings["partition_early_samples"] = float(early_samples)
    local_timings["partition_endpoint_samples"] = float(endpoint_samples)
    return channels_out, carrier_fourier, local_timings


def generate_thm_tdi_wdm(
    source: SourceParams = SourceParams(),
    shape: WDMShape = WDMShape(),
    channels: Iterable[str] = CHANNELS,
    *,
    modes: Sequence[int | tuple[int, int]] | str = "default",
    nsmax: int = 10000,
    coefficient_backend: str = "auto",
    compute_wdm: bool = True,
    wdm_method: str = "partitioned-fft",
    partition_bandwidth_hz: float = PARTITION_FFT_BANDWIDTH_HZ,
    partition_roll_seconds: float = PARTITION_FFT_ROLL_SECONDS,
    blend_endpoint: bool = DEFAULT_WDM_BLEND_ENDPOINT,
    blend_half_width_layers: float = DEFAULT_WDM_BLEND_HALF_WIDTH_LAYERS,
    tdi_generation: int = 1,
    constellation_override: tuple[np.ndarray, list, list, list] | None = None,
    intrinsic_grid: str = "linear-log-linear",
    response_grid: str = "merger-seed",
    summed_endpoint: bool | None = None,
    hermite_22: bool = True,
) -> THMTDIWDMResult:
    """Generate selected folded THM carriers, X/Y/Z TDI, and sparse WDM.

    ``partitioned-fft`` is the production default.  ``spa`` retains the older
    numerical-SPA plus common endpoint FFT for timing and regression studies;
    it is not accurate enough for high-SNR likelihood or Fisher analyses.
    The intrinsic and response grids are pre-planned by default. Select
    ``intrinsic_grid="adaptive", response_grid="adaptive"`` for the old planners.
    By default, TDI-1 evaluates the delayed carrier splines directly, while
    multimode TDI-2 samples the summed source polarizations before applying
    the delays. Set ``summed_endpoint=False`` to use direct TDI-2 for comparison.
    The 22 phase uses frequency-constrained Hermite interpolation by default.
    Set ``hermite_22=False`` to use the previous Akima spline.
    """

    requested = tuple(channel.upper() for channel in channels)
    if not requested or any(channel not in CHANNELS for channel in requested):
        raise ValueError("channels must be selected from X, Y, Z")
    method = wdm_method.strip().lower()
    if method in {"partition", "partitioned", "fft", "blocked-fft"}:
        method = "partitioned-fft"
    if method not in {"partitioned-fft", "spa"}:
        raise ValueError("wdm_method must be 'partitioned-fft' or 'spa'")
    if tdi_generation not in (1, 2):
        raise ValueError("tdi_generation must be 1 or 2")
    if tdi_generation == 2 and method != "partitioned-fft":
        raise ValueError("TDI-2 currently requires partitioned-fft WDM")
    if compute_wdm and method == "spa":
        warnings.warn(
            "The numerical SPA WDM path is a diagnostic approximation and is "
            "not accurate enough for high-SNR likelihood or Fisher analyses; "
            "use wdm_method='partitioned-fft'.",
            RuntimeWarning,
            stacklevel=2,
        )
    timings: dict[str, float] = {}

    start = time.perf_counter()
    intrinsic, constellation = build_thm_intrinsic_grid(
        source,
        shape,
        modes=modes,
        nsmax=nsmax,
        coefficient_backend=coefficient_backend,
        tdi_generation=tdi_generation,
        constellation_override=constellation_override,
        intrinsic_grid=intrinsic_grid,
        response_grid=response_grid,
        hermite_22=hermite_22,
    )
    timings["adaptive_ap"] = time.perf_counter() - start

    start = time.perf_counter()
    tdi = compute_thm_tdi_grid(
        source,
        intrinsic,
        constellation,
        extract_carrier_ap=(not compute_wdm or method == "spa"),
        tdi_generation=tdi_generation,
    )
    timings["fast_tdi"] = time.perf_counter() - start

    if not compute_wdm:
        start_fd = time.perf_counter()
        m1, m2, _chi1, _chi2 = source.masses_seconds()
        total_mass = m1 + m2
        chirp_mass = (m1 * m2) ** (3.0 / 5.0) / total_mass ** (1.0 / 5.0)
        t_transition = source.tc + total_mass * T_CUT_FREQ
        carrier_fourier: dict[str, tuple[THMCarrierFourier, ...]] = {}
        for name in requested:
            channel = CHANNELS.index(name)
            spectra: list[THMCarrierFourier] = []
            for carrier, mode in enumerate(intrinsic.modes):
                track = tdi_frequency_track(
                    tdi.time,
                    tdi.channel_phase[channel, carrier],
                    tdi.intrinsic_frequency[carrier],
                )
                setup = transform_plan(
                    chirp_mass,
                    total_mass,
                    source.tc,
                    tdi.time,
                    2.0 * PI * track,
                    t_transition,
                    float(intrinsic.ring_frequency_hz[carrier]),
                    float(intrinsic.damping_rate_hz[carrier]),
                    float(tdi.time[-1]),
                    shape,
                    center_source_time=tdi.detector_time,
                )
                join = float(np.interp(float(setup[5]), tdi.time, track))
                setup_spa = setup.copy()
                jstop = min(max(int(setup_spa[4]), 1), tdi.time.size - 1)
                fstop = join + shape.FB
                while jstop + 1 < tdi.time.size and float(track[jstop]) < fstop:
                    jstop += 1
                setup_spa[4] = float(jstop)
                freq, phase, amplitude = ftran_spa_only(
                    setup_spa,
                    tdi.time,
                    tdi.signed_amplitude[channel, carrier],
                    tdi.channel_phase[channel, carrier],
                    shape,
                )
                freq, phase, amplitude = prune_nonincreasing_frequency_samples(
                    freq, phase, amplitude
                )
                spectra.append(
                    THMCarrierFourier(mode, freq, phase, amplitude, setup_spa, join)
                )
            carrier_fourier[name] = tuple(spectra)
        channels_out = {channel: _empty_channel(shape) for channel in requested}
        timings.update(
            fast_frequency_domain=time.perf_counter() - start_fd,
            fast_wdm_packets=0.0,
            fast_wdm=0.0,
        )
        return THMTDIWDMResult(
            source, shape, intrinsic, tdi, channels_out, carrier_fourier, timings
        )

    start_wdm = time.perf_counter()
    if method == "partitioned-fft":
        m1, m2, _chi1, _chi2 = source.masses_seconds()
        total_mass = m1 + m2
        endpoint_start, endpoint_rise, waveform_stop = _partition_endpoint_window(
            source, shape, total_mass, tdi_generation,
        )
        if endpoint_rise <= 0.0:
            raise ValueError("partition endpoint has no overlap with the observation")
        channels_out, carrier_fourier, partition_timings = _generate_partitioned_wdm(
            source,
            shape,
            intrinsic,
            tdi,
            constellation,
            [CHANNELS.index(channel) for channel in requested],
            endpoint_start,
            endpoint_rise,
            waveform_stop,
            bandwidth_hz=float(partition_bandwidth_hz),
            roll_seconds=float(partition_roll_seconds),
            tdi_generation=tdi_generation,
            summed_endpoint=summed_endpoint,
        )
        timings.update(partition_timings)
        timings["fast_frequency_domain"] = 0.0
        timings["fast_wdm_packets"] = partition_timings["partition_packet_wdm"]
        timings["fast_wdm"] = time.perf_counter() - start_wdm
        return THMTDIWDMResult(
            source, shape, intrinsic, tdi, channels_out, carrier_fourier, timings
        )

    m1, m2, _chi1, _chi2 = source.masses_seconds()
    total_mass = m1 + m2
    chirp_mass = (m1 * m2) ** (3.0 / 5.0) / total_mass ** (1.0 / 5.0)
    t_transition = source.tc + total_mass * T_CUT_FREQ
    blend_width = float(blend_half_width_layers) * shape.DF if blend_endpoint else 0.0
    channel_indices = [CHANNELS.index(channel) for channel in requested]
    host: dict[int, list[dict[str, object]]] = {index: [] for index in channel_indices}
    driver_setup: np.ndarray | None = None
    driver_score = -1.0
    frequency_domain_time = 0.0

    for channel in channel_indices:
        for carrier, mode in enumerate(intrinsic.modes):
            track = tdi_frequency_track(
                tdi.time,
                tdi.channel_phase[channel, carrier],
                tdi.intrinsic_frequency[carrier],
            )
            setup = transform_plan(
                chirp_mass,
                total_mass,
                source.tc,
                tdi.time,
                2.0 * PI * track,
                t_transition,
                float(intrinsic.ring_frequency_hz[carrier]),
                float(intrinsic.damping_rate_hz[carrier]),
                float(tdi.time[-1]),
                shape,
                center_source_time=tdi.detector_time,
            )
            join = float(np.interp(float(setup[5]), tdi.time, track))
            if not math.isfinite(join) or join <= 0.0:
                valid = track[np.isfinite(track) & (track > 0.0)]
                join = float(valid[-1]) if valid.size else shape.DF
            host[channel].append(
                {"carrier": carrier, "mode": mode, "track": track, "setup": setup, "join": join}
            )
            score = float(setup[6]) / (float(setup[0]) * float(setup[1]))
            if score > driver_score:
                driver_score = score
                driver_setup = setup.copy()
    if driver_setup is None:
        raise RuntimeError("THM endpoint planner did not find a valid FFT driver")

    response_merger = float(
        np.interp(source.tc, tdi.center_source_time, tdi.ssb_output_time)
    )
    desired_replace_start: dict[int, float] = {}
    blend_lower_frequencies: list[float] = []
    channel_tracks: list[list[np.ndarray]] = []
    for channel in channel_indices:
        entries = host[channel]
        preferred = [float(entry["join"]) for entry in entries if entry["mode"][1] >= 3]
        if not preferred:
            preferred = [float(entry["join"]) for entry in entries]
        original_flat_time = float(driver_setup[2]) + float(driver_setup[3])
        original_taper_guard = max(
            float(np.interp(original_flat_time, tdi.time, np.asarray(entry["track"])))
            for entry in entries
        )
        # Preserve the former center-at-taper-guard handoff frequency.  The
        # endpoint planner below moves taper-flat earlier so that the *lower*
        # edge of the blend, rather than its midpoint, is safe at that same
        # frequency.
        desired_replace_start[channel] = max(min(preferred), original_taper_guard)
        blend_lower_frequencies.append(
            max(0.0, desired_replace_start[channel] - blend_width)
        )
        channel_tracks.append(
            [np.asarray(entry["track"], dtype=np.float64) for entry in entries]
        )
    driver_setup = plan_endpoint_taper_flat_time(
        driver_setup,
        tdi.time,
        channel_tracks,
        blend_lower_frequencies,
        response_merger,
    )

    endpoint_time = float(driver_setup[2]) + float(driver_setup[0]) * np.arange(
        int(driver_setup[1]), dtype=np.float64
    )
    endpoint_tdi = _response_from_modes(
        endpoint_time, source, intrinsic, constellation,
        extract_carrier_ap=False, intrinsic_source=True,
    )
    rise = float(driver_setup[3])
    taper = np.ones(endpoint_time.size, dtype=np.float64)
    if rise > 0.0:
        local = endpoint_time - float(driver_setup[2])
        mask = local < rise
        taper[mask] = 0.5 * (1.0 - np.cos(PI * local[mask] / rise))

    channels_out: dict[str, WDMChannel] = {}
    carrier_fourier: dict[str, tuple[THMCarrierFourier, ...]] = {}
    packet_time = 0.0
    direct_start = float(driver_setup[2]) + rise + SHORTFFT_MERGER_TAPER_MARGIN_SECONDS
    direct_stop = float(driver_setup[2]) + float(driver_setup[0]) * float(driver_setup[1])
    f_replace_stop = min(driver_score, 0.5 / float(driver_setup[0]))

    for channel in channel_indices:
        entries = host[channel]
        replace_start = desired_replace_start[channel]
        flat_time = float(driver_setup[2]) + rise
        taper_guard = max(
            float(np.interp(flat_time, tdi.time, np.asarray(entry["track"]))) for entry in entries
        )
        if math.isfinite(taper_guard) and taper_guard > 0.0:
            # ``replace_start`` is the center of the coefficient blend.  Keep
            # its lower edge, not merely its midpoint, beyond the frequency
            # reached when the endpoint taper first becomes flat.
            replace_start = max(replace_start, taper_guard + blend_width)

        spa_stop_frequency = replace_start + shape.FB + blend_width
        spa_union_mid = np.full(shape.nf, -1, dtype=np.int64)
        spa_union_size = np.zeros(shape.nf, dtype=np.int64)
        endpoint_mid = np.full(shape.nf, -1, dtype=np.int64)
        endpoint_size = np.zeros(shape.nf, dtype=np.int64)
        spectra: list[THMCarrierFourier] = []
        dense = np.zeros((shape.nt, shape.nf + 1), dtype=np.float64)

        for entry in entries:
            fd_start = time.perf_counter()
            setup_spa = np.asarray(entry["setup"], dtype=np.float64).copy()
            track = np.asarray(entry["track"], dtype=np.float64)
            jstop = min(max(int(setup_spa[4]), 1), tdi.time.size - 1)
            while jstop + 1 < tdi.time.size and float(track[jstop]) < spa_stop_frequency:
                jstop += 1
            setup_spa[4] = float(jstop)
            freq, phase, amplitude = ftran_spa_only(
                setup_spa,
                tdi.time,
                tdi.signed_amplitude[channel, int(entry["carrier"])],
                tdi.channel_phase[channel, int(entry["carrier"])],
                shape,
            )
            freq, phase, amplitude = prune_nonincreasing_frequency_samples(freq, phase, amplitude)
            frequency_domain_time += time.perf_counter() - fd_start
            spa_mid, spa_size = wdm_pixels_range(
                tdi.time, track, float(tdi.time[0]), float(tdi.time[jstop]), shape
            )
            merge_pixel_plans(spa_union_mid, spa_union_size, spa_mid, spa_size, shape)
            local_mid, local_size = wdm_pixels_range(
                tdi.time, track, direct_start, direct_stop, shape
            )
            merge_pixel_plans(endpoint_mid, endpoint_size, local_mid, local_size, shape)

            packet_start = time.perf_counter()
            component = wdm_track(freq, phase, amplitude, spa_mid, spa_size, shape)
            # Each carrier packet is already sparse.  Expanding it to a full
            # 4096x4097 matrix here allocated and cleared about 134 MB per
            # carrier solely to perform this addition.
            dense[component.listn, component.listm] += component.values
            packet_time += time.perf_counter() - packet_start
            spectra.append(
                THMCarrierFourier(
                    mode=entry["mode"],
                    frequency=freq,
                    phase=phase,
                    amplitude=amplitude,
                    setup=setup_spa,
                    join_frequency=float(entry["join"]),
                )
            )

        peak_index = int(np.argmax(np.abs(tdi.channel_strain[channel])))
        wdm_pixels_add_merger_frequency_tail(
            endpoint_mid,
            endpoint_size,
            f_replace_stop,
            float(tdi.time[peak_index]),
            shape,
        )
        total_mid = spa_union_mid.copy()
        total_size = spa_union_size.copy()
        merge_pixel_plans(total_mid, total_size, endpoint_mid, endpoint_size, shape)
        packet_start = time.perf_counter()
        apply_short_fft_threshold(
            dense,
            endpoint_mid,
            endpoint_size,
            endpoint_tdi.channel_strain[channel] * taper,
            driver_setup,
            replace_start,
            f_replace_stop,
            shape,
            blend_half_width=blend_width,
        )
        packet_time += time.perf_counter() - packet_start
        all_frequency = np.concatenate([item.frequency for item in spectra])
        all_phase = np.concatenate([item.phase for item in spectra])
        all_amplitude = np.concatenate([item.amplitude for item in spectra])
        name = CHANNELS[channel]
        channels_out[name] = wdm_channel_from_dense(
            all_frequency,
            all_phase,
            all_amplitude,
            total_mid,
            total_size,
            dense,
            shape,
        )
        carrier_fourier[name] = tuple(spectra)

    timings["fast_frequency_domain"] = frequency_domain_time
    timings["fast_wdm_packets"] = packet_time
    timings["fast_wdm"] = time.perf_counter() - start_wdm
    return THMTDIWDMResult(
        source, shape, intrinsic, tdi, channels_out, carrier_fourier, timings
    )


def _write_carrier_frequency(prefix: str, channel: str, carrier: THMCarrierFourier) -> str:
    code = f"{carrier.mode[0]}{carrier.mode[1]}"
    path = f"{prefix}_{channel}_{code}_freq_ap.dat"
    real = carrier.amplitude * np.cos(carrier.phase)
    imag = carrier.amplitude * np.sin(carrier.phase)
    np.savetxt(
        path,
        np.column_stack((carrier.frequency, carrier.amplitude, carrier.phase, real, imag)),
        fmt="%.15e",
        header="f amplitude phase real imag",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="default", help="Folded carriers: default, 22pair, or comma-separated 22,21,33,44,55.")
    parser.add_argument("--channel", action="append", choices=CHANNELS, help="Repeat to select channels; defaults to X,Y,Z.")
    parser.add_argument("--m1-solar", type=float, default=2.0e5)
    parser.add_argument("--m2-solar", type=float, default=1.0e5)
    parser.add_argument("--chi1", type=float, default=0.42)
    parser.add_argument("--chi2", type=float, default=0.85)
    parser.add_argument("--phic", type=float, default=0.0)
    parser.add_argument("--tc", type=float, default=3.0e7)
    parser.add_argument("--distance-gpc", type=float, default=1.0)
    parser.add_argument("--theta", type=float, default=2.31, help="Ecliptic colatitude in radians.")
    parser.add_argument("--lambda", dest="longitude", type=float, default=0.57, help="Ecliptic longitude in radians.")
    parser.add_argument("--psi", type=float, default=0.4, help="Polarization angle in radians.")
    parser.add_argument("--cosi", type=float, default=0.3, help="Cosine of inclination.")
    parser.add_argument("--nf", type=int, default=4096)
    parser.add_argument("--nt", type=int, default=4096)
    parser.add_argument("--dt", type=float, default=1.875)
    parser.add_argument("--tdi-generation", type=int, choices=(1, 2), default=1)
    parser.add_argument("--nsmax", type=int, default=10000)
    parser.add_argument("--coefficient-backend", choices=("auto", "native", "python", "reference"), default="auto")
    parser.add_argument("--intrinsic-grid", choices=("adaptive", "linear-log-linear"), default="linear-log-linear")
    parser.add_argument("--response-grid", choices=("adaptive", "merger-seed"), default="merger-seed")
    parser.add_argument(
        "--hermite-22", action=argparse.BooleanOptionalAction, default=True,
        help="use a frequency-constrained spline for the 22 phase (default: enabled)",
    )
    parser.add_argument(
        "--summed-endpoint", action=argparse.BooleanOptionalAction, default=None,
        help="sample the summed source polarizations before applying endpoint delays "
        "(default for multimode TDI-2; disabled for TDI-1)",
    )
    parser.add_argument(
        "--wdm-method",
        choices=("partitioned-fft", "spa"),
        default="partitioned-fft",
        help="Sparse WDM engine; SPA is diagnostic only and not accurate enough for high-SNR inference.",
    )
    parser.add_argument("--partition-bandwidth-hz", type=float, default=PARTITION_FFT_BANDWIDTH_HZ)
    parser.add_argument("--partition-roll-seconds", type=float, default=PARTITION_FFT_ROLL_SECONDS)
    parser.add_argument("--wdm-blend-endpoint", action=argparse.BooleanOptionalAction, default=DEFAULT_WDM_BLEND_ENDPOINT)
    parser.add_argument("--wdm-blend-half-width-layers", type=float, default=DEFAULT_WDM_BLEND_HALF_WIDTH_LAYERS)
    parser.add_argument("--frequency-domain-only", action="store_true", help="Stop after per-carrier SPA spectra.")
    parser.add_argument("--write-prefix", default="phenomthm_tdi")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--write-frequency-domain", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--timing-warmup-runs", type=int, default=1)
    parser.add_argument("--timing-repeat-runs", type=int, default=1)
    args = parser.parse_args()
    if args.timing_warmup_runs < 0 or args.timing_repeat_runs < 1:
        raise SystemExit("timing warmup must be non-negative and repeat count at least one")

    source = SourceParams(
        m1_solar=args.m1_solar,
        m2_solar=args.m2_solar,
        chi1=args.chi1,
        chi2=args.chi2,
        phic=args.phic,
        tc=args.tc,
        distance_gpc=args.distance_gpc,
        ecliptic_colatitude=args.theta,
        ecliptic_longitude=args.longitude,
        polarization=args.psi,
        cos_inclination=args.cosi,
    )
    shape = WDMShape(nf=args.nf, nt=args.nt, dt=args.dt)
    channels = tuple(args.channel) if args.channel else CHANNELS

    def run_once() -> THMTDIWDMResult:
        return generate_thm_tdi_wdm(
            source,
            shape,
            channels,
            modes=args.modes,
            nsmax=args.nsmax,
            coefficient_backend=args.coefficient_backend,
            compute_wdm=not args.frequency_domain_only,
            wdm_method=args.wdm_method,
            intrinsic_grid=args.intrinsic_grid,
            response_grid=args.response_grid,
            hermite_22=args.hermite_22,
            summed_endpoint=args.summed_endpoint,
            partition_bandwidth_hz=args.partition_bandwidth_hz,
            partition_roll_seconds=args.partition_roll_seconds,
            blend_endpoint=args.wdm_blend_endpoint,
            blend_half_width_layers=args.wdm_blend_half_width_layers,
            tdi_generation=args.tdi_generation,
        )

    for _ in range(args.timing_warmup_runs if args.timing else 0):
        run_once()
    repeats = args.timing_repeat_runs if args.timing else 1
    results: list[THMTDIWDMResult] = []
    elapsed: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        results.append(run_once())
        elapsed.append(time.perf_counter() - start)
    result = results[-1]

    print(f"modes {' '.join(f'{ell}{emm}' for ell, emm in result.intrinsic.modes)}")
    print(
        f"intrinsic_samples {result.intrinsic.waveform_time.size} "
        f"response_samples {result.tdi.time.size} "
        f"exact_response_samples {result.intrinsic.exact_response_samples}"
    )
    print(f"wdm_method {args.wdm_method}")
    if args.wdm_method == "partitioned-fft" and not args.frequency_domain_only:
        print(
            f"partition_blocks {int(result.timings['partition_blocks'])} "
            f"early_fft_samples {int(result.timings['partition_early_samples'])} "
            f"endpoint_fft_samples {int(result.timings['partition_endpoint_samples'])}"
        )
    print(f"wdm_grid nt {shape.nt} nf {shape.nf} dt {shape.dt:.15e} Tobs {shape.Tobs:.15e}")
    written: list[str] = []
    for channel in channels:
        output = result.channels[channel]
        if args.frequency_domain_only:
            print(f"channel {channel} active_pixels skipped")
        else:
            print(f"channel {channel} active_pixels {output.values.size}")
        if args.no_write:
            continue
        if args.write_frequency_domain or args.frequency_domain_only:
            for carrier in result.carrier_fourier.get(channel, ()):
                written.append(_write_carrier_frequency(args.write_prefix, channel, carrier))
        if not args.frequency_domain_only:
            track_path = f"{args.write_prefix}_{channel}_track_pixels.dat"
            write_track_pixels(track_path, output)
            written.append(track_path)
            if not args.sparse_only:
                dense_path = f"{args.write_prefix}_{channel}_wtranfast.dat"
                write_wdm_matrix(dense_path, output.dense(shape))
                written.append(dense_path)
    print("output_files " + ("none" if not written else " ".join(written)))
    if args.timing:
        keys = ["adaptive_ap", "fast_tdi"]
        if args.wdm_method == "partitioned-fft" and not args.frequency_domain_only:
            keys.extend(
                (
                    "partition_plan",
                    "partition_early_fft",
                    "partition_endpoint_fft",
                    "partition_packet_wdm",
                )
            )
        keys.extend(("fast_frequency_domain", "fast_wdm_packets", "fast_wdm"))
        print("timing_seconds")
        print(f"warmup_runs {args.timing_warmup_runs}")
        print(f"measured_runs {repeats}")
        for key in keys:
            values = [item.timings[key] for item in results]
            print(f"{key} {np.mean(values):.6f}")
    print(f"elapsed_seconds {np.mean(elapsed):.6f}")


if __name__ == "__main__":
    main()


__all__ = [
    "CHANNELS",
    "MODE_CODES",
    "PARTITION_FFT_BANDWIDTH_HZ",
    "PARTITION_FFT_ROLL_SECONDS",
    "THMCarrierFourier",
    "THMIntrinsicGrid",
    "THMTDIGrid",
    "THMTDIWDMResult",
    "THMPartitionBlockDiagnostic",
    "build_thm_intrinsic_grid",
    "compute_thm_tdi_grid",
    "folded_projection",
    "generate_thm_tdi_wdm",
]
