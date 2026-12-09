#!/usr/bin/env python3
# Python LISA response and WDM port: Copyright (C) 2026 Neil Cornish.
# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed without warranty; see the GNU GPL for details.
# The imported LAL-derived waveform model retains its upstream notices.
"""LAL-free numerical IMRPhenomTPHM, sparse LISA TDI, and fast WDM.

The rapidly varying co-precessing phase of each folded THM parent carrier is
kept explicit.  Precession and the sky projection are represented by slowly
varying complex plus/cross envelopes, splined in Cartesian form.  Unequal-arm
TDI is then evaluated at every delayed source time before complementary,
heterodyned FFT blocks are sent to the sparse Meyer-packet engine.

This is deliberately a partitioned-FFT implementation.  A numerical SPA of a
folded precessing carrier would have to resolve all of its precession sidebands
as separate stationary points, defeating the compact five-carrier interface.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import math
import time
from typing import Iterable, Sequence

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*_args, **_kwargs):
        return lambda function: function

from phenomt_tdi_wdm import (
    AP_DTM_MAX,
    EXACT_SOURCE_KNOT_STEP,
    ORBITAL_RESPONSE_MAX_STEP,
    CONSTELLATION_LIGHT_TIME_SECONDS,
    DTMIN,
    INTRINSIC_TDI_SWITCH_GUARD_SECONDS,
    NOMINAL_ARM_LIGHT_TIME_SECONDS,
    RESPONSE_LATE_MARGIN_SECONDS,
    SourceParams,
    WDMChannel,
    WDMShape,
    _build_intrinsic_model_grid,
    _detector_adaptive_step,
    _detector_step_proposal,
    _intrinsic_tdi_switch_source_time,
    _stack_spline_coefficients,
    _unique_sorted_times,
    barycenter_time,
    build_constellation_splines,
    coarsen_partition_sampling,
    make_ap_spline,
    sky_vectors,
    spacecraft0_reference_time,
)
from phenomthm_tdi_wdm import (
    CHANNELS,
    MODE_BY_CODE,
    PARTITION_FFT_BANDWIDTH_HZ,
    PARTITION_FFT_MARGIN_CYCLES,
    PARTITION_FFT_NYQUIST_GUARD_LAYERS,
    PARTITION_FFT_ROLL_SECONDS,
    THMPartitionBlockDiagnostic,
    THMTDIGrid,
    TRIPLES,
    _CachedPlanning22,
    _EarlyBlockSampler,
    _ScaledPlanningModel,
    _THMPartitionSpectrum,
    _centered_even_heterodyne_layer,
    _carrier_phase_splines,
    _delay_sampled_polarization_sum,
    _early_block_fft,
    _empty_channel,
    _linear_log_linear_model_grid,
    _merge_sparse_channel_lists,
    _model_phase_splines,
    _next_power_of_two,
    _packet_plan_from_bounds,
    _phase22_slope,
    _partition_blocks_to_wdm,
    _partition_endpoint_window as _endpoint_window,
    _preplanned_response_times,
    _refine_preplanned_response_nulls as _refine_fixed_response_nulls,
    _response_geometry,
    _ring_data,
    _smooth_step,
    _tdi_delays_and_coefficients,
    _track_range_linear,
)
from phenomtphm import IMRPhenomTPHM
from phenomthm import A_TSHIFT, _rd_omega
from phenomt22 import TSUN
from tdi2_response import complex_tdi2


PI = math.pi
SECONDS_PER_YEAR = 365.25 * 86400.0
TPHM_ENVELOPE_FAR_DT = 2.0e4
TPHM_ENVELOPE_SO_PHASE_STEP = 0.25
TPHM_RESPONSE_EARLY_DT = ORBITAL_RESPONSE_MAX_STEP
TPHM_RESPONSE_SO_PHASE_STEP = 0.5


@dataclass(frozen=True)
class TPHMSourceParams(SourceParams):
    """Masses, full spin vectors, and extrinsic TPHM parameters.

    The inherited ``chi1`` and ``chi2`` fields are the components parallel to
    the reference orbital angular momentum.  ``tau_ref=None`` places the spin
    reference at the first source time required by the response.
    """

    chi1x: float = 0.35
    chi1y: float = 0.10
    chi2x: float = -0.20
    chi2y: float = 0.25
    tau_ref: float | None = None

    def masses_and_spins_seconds(
        self,
    ) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
        m1 = self.m1_solar * TSUN
        m2 = self.m2_solar * TSUN
        spin1 = (self.chi1x, self.chi1y, self.chi1)
        spin2 = (self.chi2x, self.chi2y, self.chi2)
        if m2 > m1:
            m1, m2 = m2, m1
            spin1, spin2 = spin2, spin1
        return m1, m2, spin1, spin2


@dataclass(frozen=True)
class TPHMIntrinsicGrid:
    """Carrier phase tracks and slow precession-polarization envelopes."""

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
    plus_envelope: np.ndarray
    cross_envelope: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    model: IMRPhenomTPHM
    response_switch_detector_time: np.ndarray
    exact_response_samples: int
    coalescence_time: float
    ringdown_taper: tuple[float, float] | None = None
    ringdown_output_stop: float = math.inf
    phase22_slope: np.ndarray | None = None


@dataclass(frozen=True)
class TPHMPlanningBands:
    time: np.ndarray
    center: np.ndarray
    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class TPHMTDIWDMResult:
    source: TPHMSourceParams
    shape: WDMShape
    intrinsic: TPHMIntrinsicGrid
    tdi: THMTDIGrid
    planning_bands: TPHMPlanningBands
    channels: dict[str, WDMChannel]
    block_diagnostics: tuple[THMPartitionBlockDiagnostic, ...]
    timings: dict[str, float]


def _normalize_modes(
    modes: Sequence[int | tuple[int, int]] | str,
) -> tuple[tuple[int, int], ...]:
    if isinstance(modes, str):
        name = modes.strip().lower()
        if name in {"default", "all", "hm"}:
            return tuple(MODE_BY_CODE.values())
        if name in {"22", "22pair", "2|2|"}:
            return ((2, 2),)
        codes = tuple(int(token) for token in name.split(",") if token.strip())
    else:
        codes = tuple(
            10 * value[0] + abs(value[1]) if isinstance(value, tuple) else int(value)
            for value in modes
        )
    selected: list[tuple[int, int]] = []
    for code in codes:
        if code not in MODE_BY_CODE:
            raise ValueError(f"unsupported folded TPHM parent carrier {code}")
        if MODE_BY_CODE[code] not in selected:
            selected.append(MODE_BY_CODE[code])
    if not selected:
        raise ValueError("at least one TPHM parent carrier is required")
    return tuple(selected)


def _spin_orbit_step_scale(mass: float, eta: float, angle: float) -> float:
    """Local step is scale * lookback**(5/8) at leading spin-orbit order."""
    small_fraction = 2.0*eta/(1.0+math.sqrt(max(0.0, 1.0-4.0*eta)))
    rate_coefficient = 1.5-small_fraction-0.5*small_fraction**2
    # The faster SO angular rate is proportional to v**5 / M. With the
    # leading PN v(x) this gives h_SO = scale * x**(5/8), x = tc - t.
    return angle*mass/(rate_coefficient*(5.0*mass/(256.0*eta))**(5.0/8.0))


def _spin_orbit_envelope_times(
    lower: float, upper: float, tc: float, mass: float, eta: float,
    angle: float = TPHM_ENVELOPE_SO_PHASE_STEP,
) -> np.ndarray:
    """Far-inspiral envelope knots, spaced in an integrated PN knot density."""
    cap = TPHM_ENVELOPE_FAR_DT
    scale = _spin_orbit_step_scale(mass, eta, angle)
    crossing = (cap/scale)**(8.0/5.0)
    if tc-upper >= crossing:
        return np.r_[np.arange(lower, upper, cap), upper]

    power = 3.0/8.0
    cross_power = crossing**power

    def coordinate(x):
        if x >= crossing:
            return (x-crossing)/cap
        return (x**power-cross_power)/(power*scale)

    first, last = coordinate(tc-lower), coordinate(tc-upper)
    # Equal steps in knot count avoid a short leftover interval at the join.
    count = max(1, math.ceil(first-last))
    coord = np.linspace(first, last, count+1)
    lookback = crossing+cap*coord
    chirp = coord < 0.0
    lookback[chirp] = (cross_power+power*scale*coord[chirp])**(1.0/power)
    times = tc-lookback
    times[[0, -1]] = lower, upper
    return times


def _piecewise_envelope_times(
    lower: float, upper: float, tc: float, mass: float, *, spin_orbit_eta: float | None = None,
) -> np.ndarray:
    """C-compatible sparse grid for the slow twist-up envelopes."""

    far_dt = TPHM_ENVELOPE_FAR_DT
    near_dt = min(far_dt, min(1000.0, max(50.0, 32.0 * mass)))
    plunge_dt = min(near_dt, min(50.0, max(0.5, 2.0 * mass)))
    near_start = tc - 1.0e5
    plunge_start = max(near_start, tc - 2000.0 * mass)
    values: list[float] = []
    current = lower
    # Keep the existing mass-scaled near and plunge grids. The PN rule
    # only replaces the constant far cadence before the near grid begins.
    if spin_orbit_eta is not None and lower < min(upper, near_start):
        far_stop = min(upper, near_start)
        far = _spin_orbit_envelope_times(lower, far_stop, tc, mass, spin_orbit_eta)
        values.extend(far[:-1][far[:-1] < far_stop])
        current = far_stop
    while current < upper:
        values.append(current)
        if current < near_start:
            step = far_dt
            boundary = near_start
        elif current < plunge_start:
            step = near_dt
            boundary = plunge_start
        else:
            step = plunge_dt
            boundary = upper
        following = current + step
        if current < boundary < following:
            following = boundary
        if following <= current:
            following = current + step
        current = min(following, upper)
    values.append(upper)
    return np.asarray(values, dtype=np.float64)


def _fixed_tphm_response_grid(
    start: float,
    stop: float,
    tc: float,
    mass: float,
    ring_frequency: float,
    damping_time: float,
    tdi_generation: int,
    capacity: int,
    *,
    early_step_cap: float = TPHM_RESPONSE_EARLY_DT,
    spin_orbit_eta: float | None = None,
) -> np.ndarray:
    """Pre-planned TPHM response knots in u = t - k.r_0(t), before null refinement."""

    spin_power_step = 0.0 if spin_orbit_eta is None else (
        (3.0/8.0)*_spin_orbit_step_scale(mass, spin_orbit_eta, TPHM_RESPONSE_SO_PHASE_STEP)
    )
    return _preplanned_response_times(
        start, stop, tc, mass, ring_frequency, damping_time, tdi_generation, capacity,
        early_step_cap=early_step_cap, spin_power_step=spin_power_step,
    )


def _ringdown_limits(model, source, shape, modes, positions, tdi_generation):
    """Waveform-time taper and a conservative end time for all TDI links."""
    carrier = model.carrier
    live = tuple(mode for mode in modes if not carrier._positive_states[mode].zero_by_symmetry)
    if not live:
        return None, math.inf
    _, rates = _ring_data(carrier, live)
    damping_rate = float(np.min(rates))
    if not math.isfinite(damping_rate) or damping_rate <= 0.0:
        return None, math.inf
    peak_offset = max(
        0.0 if mode == (2, 2) else float(carrier._positive_states[mode].amplitude_coeffs[A_TSHIFT])
        for mode in live
    )
    peak = source.tc + carrier.total_mass * max(0.0, peak_offset)
    taper = peak + 16.0 / damping_rate, peak + 20.0 / damping_rate
    _, _, old_stop = _endpoint_window(source, shape, carrier.total_mass, tdi_generation)
    if taper[1] >= old_stop + CONSTELLATION_LIGHT_TIME_SECONDS:
        return None, math.inf
    # The reference-to-output map removes the large barycentric offset.
    # Two extra arm times cover spacecraft offsets and breathing of the arms.
    path = (8.0 if tdi_generation == 2 else 4.0) + 2.0
    mapped_stop = barycenter_time(np.array([taper[1]]), source, positions)[0]
    output_stop = float(mapped_stop) + path * NOMINAL_ARM_LIGHT_TIME_SECONDS
    return (taper, output_stop) if output_stop + shape.dt < old_stop else (None, math.inf)




def _adaptive_tphm_response_grid(
    planning_models: Sequence[_ScaledPlanningModel],
    switches: Sequence[float],
    tstart: float,
    tstop: float,
    source: TPHMSourceParams,
    total_mass: float,
    p_splines,
    nsmax: int,
) -> np.ndarray:
    _, _, propagation = sky_vectors(source)
    const_x = np.ascontiguousarray(p_splines[0].x, dtype=np.float64)
    p_coeffs = _stack_spline_coefficients(p_splines)
    propagation = np.ascontiguousarray(propagation, dtype=np.float64)
    detector_points: list[float] = []
    output_time = tstart
    last_step = AP_DTM_MAX
    previous_step = AP_DTM_MAX
    history_count = 0
    while True:
        if len(detector_points) >= nsmax:
            raise RuntimeError("shared TPHM detector-response grid exceeded nsmax")
        detector_points.append(output_time)
        if output_time >= tstop:
            break
        proposal = _detector_step_proposal(last_step, previous_step, history_count)
        candidates: list[float] = []
        for planning, switch in zip(planning_models, switches):
            if output_time < switch:
                candidates.append(min(AP_DTM_MAX, switch - output_time))
            else:
                candidates.append(
                    _detector_adaptive_step(
                        planning,
                        output_time,
                        tstop,
                        proposal,
                        source.tc,
                        total_mass,
                        abs(planning.omega_ring) / (2.0 * PI * total_mass),
                        const_x,
                        p_coeffs,
                        propagation,
                    )
                )
        step = min(candidates)
        following = min(output_time + max(step, DTMIN), tstop)
        if following <= output_time:
            following = min(output_time + DTMIN, tstop)
        if output_time >= min(switches):
            previous_step = last_step
            last_step = following - output_time
            history_count += 1
        output_time = following
    return np.asarray(detector_points, dtype=np.float64)


def build_tphm_intrinsic_grid(
    source: TPHMSourceParams = TPHMSourceParams(),
    shape: WDMShape = WDMShape(),
    *,
    modes: Sequence[int | tuple[int, int]] | str = "default",
    nsmax: int = 10000,
    coefficient_backend: str = "auto",
    intrinsic_grid: str = "linear-log-linear",
    response_grid: str = "merger-seed",
    refine_response_nulls: bool = True,
    tdi_generation: int = 1,
    rotation_basis: str = "euler",
    truncate_ringdown: bool = False,
    hermite_22: bool = True,
    spin_orbit_envelope: bool = True,
    spin_orbit_response: bool = True,
) -> tuple[TPHMIntrinsicGrid, tuple[np.ndarray, list, list, list]]:
    """Build one carrier grid and one shared numerical-precession trajectory."""

    if intrinsic_grid not in ("adaptive", "linear-log-linear"):
        raise ValueError(f"unknown TPHM intrinsic grid: {intrinsic_grid!r}")
    if response_grid not in ("adaptive", "merger-seed"):
        raise ValueError(f"unknown TPHM response grid: {response_grid!r}")
    if tdi_generation not in (1, 2):
        raise ValueError("tdi_generation must be 1 or 2")
    selected_modes = _normalize_modes(modes)
    constellation = build_constellation_splines(shape)
    constellation_time, _l_splines, p_splines, _v_splines = constellation
    m1, m2, spin1, spin2 = source.masses_and_spins_seconds()
    has_precession = any((*spin1[:2], *spin2[:2]))
    total_mass = m1 + m2
    tstart = max(0.0, float(constellation_time[0]) + CONSTELLATION_LIGHT_TIME_SECONDS)
    tstop = min(
        shape.Tobs,
        source.tc + RESPONSE_LATE_MARGIN_SECONDS + 1000.0 * total_mass,
        float(constellation_time[-1]) - CONSTELLATION_LIGHT_TIME_SECONDS,
    )
    if tstop <= tstart:
        raise ValueError("the requested merger and observation do not overlap")
    source_bounds = barycenter_time(
        np.asarray((tstart, tstop), dtype=np.float64), source, p_splines
    )
    delay_margin = CONSTELLATION_LIGHT_TIME_SECONDS + 4.0 * NOMINAL_ARM_LIGHT_TIME_SECONDS
    source_lower = float(source_bounds[0]) - delay_margin
    source_upper = float(source_bounds[1]) + delay_margin
    tau_ref = (
        float(source.tau_ref)
        if source.tau_ref is not None
        else (source_lower - source.tc) / total_mass
    )
    model = IMRPhenomTPHM(
        m1,
        m2,
        spin1,
        spin2,
        tau_ref=tau_ref,
        modes=selected_modes,
        coefficient_backend=coefficient_backend,
    )
    ringdown_taper, ringdown_output_stop = (
        _ringdown_limits(model, source, shape, selected_modes, p_splines, tdi_generation)
        if truncate_ringdown else (None, math.inf)
    )
    if ringdown_taper is not None:
        source_upper = min(source_upper, ringdown_taper[1])

    planning_models = ()
    if intrinsic_grid == "adaptive" or response_grid == "adaptive":
        cached_22 = _CachedPlanning22(model.carrier.mode22)
        planning_models = tuple(_ScaledPlanningModel(cached_22, mode[1]) for mode in selected_modes)
    if intrinsic_grid == "adaptive":
        driver = max(planning_models, key=lambda item: item.scale)
        model_time = _build_intrinsic_model_grid(
            driver, source_lower, source_upper, source.tc, total_mass, 2 * nsmax + 4,
        )
    else:
        model_time = _linear_log_linear_model_grid(
            model.carrier.mode22, source_lower, source_upper, source.tc,
            2 * nsmax + 4,
        )
    if response_grid == "adaptive":
        switches = [
            min(tstop, max(tstart, _intrinsic_tdi_switch_source_time(
                planning, model_time, source_lower, source_upper, source.tc, total_mass,
            ) - INTRINSIC_TDI_SWITCH_GUARD_SECONDS))
            for planning in planning_models
        ]
        center_source_time = _adaptive_tphm_response_grid(
            planning_models, switches, tstart, tstop, source, total_mass, p_splines, nsmax,
        )
    else:
        switches = [tstop] * len(selected_modes)
        live_modes = tuple(m for m in selected_modes if not model.carrier._positive_states[m].zero_by_symmetry)
        ring, damping = _ring_data(model.carrier, live_modes or ((2, 2),))
        center_source_time = _fixed_tphm_response_grid(
            tstart, tstop, source.tc, total_mass, float(np.max(np.abs(ring))),
            1.0 / float(np.min(damping)), tdi_generation, nsmax,
            spin_orbit_eta=model.carrier.eta if spin_orbit_response and has_precession else None,
        )
        if refine_response_nulls:
            ep, rise, _stop = _endpoint_window(source, shape, total_mass, tdi_generation)
            early_stop_u = spacecraft0_reference_time(np.asarray([ep + rise]), source, p_splines)[0]
            center_source_time = _refine_fixed_response_nulls(
                center_source_time, model.carrier.mode22, sorted({m for _, m in live_modes}),
                source.tc, float(early_stop_u), tdi_generation, nsmax,
            )
    ssb_output_time = barycenter_time(center_source_time, source, p_splines)
    exact = np.zeros(center_source_time.size, dtype=bool)
    exact[0] = True
    exact[-1] = True
    spacing = np.diff(center_source_time)
    exact[:-1] |= spacing < EXACT_SOURCE_KNOT_STEP * (1.0 - 1.0e-10)
    exact[1:] |= spacing < EXACT_SOURCE_KNOT_STEP * (1.0 - 1.0e-10)

    envelope_time = _piecewise_envelope_times(
        source_lower, source_upper, source.tc, total_mass,
        spin_orbit_eta=model.carrier.eta if spin_orbit_envelope and has_precession else None,
    )
    waveform_time = _unique_sorted_times(
        np.concatenate((model_time, ssb_output_time[exact & (ssb_output_time <= source_upper)], envelope_time))
    )
    waveform = model.evaluate_times(
        waveform_time,
        tc=source.tc,
        phic=source.phic,
        observer_theta=math.acos(max(-1.0, min(1.0, source.cos_inclination))),
        observer_phi=0.5 * PI,
        polarization=source.polarization,
        distance_gpc=source.distance_gpc,
        rotation_basis=rotation_basis,
    )

    model_amplitude = np.stack(
        [waveform.carriers[mode].amplitude for mode in selected_modes]
    )
    model_phase = np.stack(
        [waveform.carriers[mode].phase for mode in selected_modes]
    )
    model_frequency = np.stack(
        [np.abs(waveform.carriers[mode].omega) / (2.0 * PI) for mode in selected_modes]
    )
    plus_envelope = []
    cross_envelope = []
    for mode in selected_modes:
        carrier = waveform.carriers[mode]
        analytic_plus = carrier.strain.real - 1j * carrier.quadrature.real
        analytic_cross = -carrier.strain.imag + 1j * carrier.quadrature.imag
        carrier_conjugate = np.exp(-1j * carrier.phase)
        plus_envelope.append(analytic_plus * carrier_conjugate)
        cross_envelope.append(analytic_cross * carrier_conjugate)
    plus_envelope_array = np.asarray(plus_envelope, dtype=np.complex128)
    cross_envelope_array = np.asarray(cross_envelope, dtype=np.complex128)

    track_times = ssb_output_time if ringdown_taper is None else np.minimum(ssb_output_time, source_upper)
    amplitude = np.stack(
        [make_ap_spline(waveform_time, values)(track_times) for values in model_amplitude]
    )
    phase22_slope = _phase22_slope(selected_modes, model_frequency, hermite_22)
    phase = np.stack([
        spline(track_times) for spline in
        _carrier_phase_splines(waveform_time, selected_modes, model_phase, phase22_slope)
    ])
    frequency = np.stack(
        [make_ap_spline(waveform_time, values)(track_times) for values in model_frequency]
    )

    # Preserve a strict interpolation guard at both source-time ends.  Delayed
    # source evaluations themselves use the wider waveform_time interval.
    keep = (ssb_output_time >= waveform_time[0]) & (track_times <= waveform_time[-1])
    indices = np.flatnonzero(keep)
    if indices.size < 3:
        raise RuntimeError("too few TPHM response samples survive endpoint guards")
    last = int(indices[-1]) + 1
    intrinsic = TPHMIntrinsicGrid(
        waveform_time=np.ascontiguousarray(waveform_time),
        spline_time=np.ascontiguousarray(ssb_output_time),
        response_time=np.ascontiguousarray(ssb_output_time[:last]),
        detector_time=np.ascontiguousarray(center_source_time[:last]),
        modes=selected_modes,
        amplitude=np.ascontiguousarray(amplitude),
        phase=np.ascontiguousarray(phase),
        frequency=np.ascontiguousarray(frequency),
        model_amplitude=np.ascontiguousarray(model_amplitude),
        model_phase=np.ascontiguousarray(model_phase),
        model_frequency=np.ascontiguousarray(model_frequency),
        plus_envelope=np.ascontiguousarray(plus_envelope_array),
        cross_envelope=np.ascontiguousarray(cross_envelope_array),
        alpha=np.ascontiguousarray(waveform.alpha),
        beta=np.ascontiguousarray(waveform.beta),
        gamma=np.ascontiguousarray(waveform.gamma),
        model=model,
        response_switch_detector_time=np.asarray(switches),
        exact_response_samples=int(np.count_nonzero(exact)),
        coalescence_time=source.tc,
        ringdown_taper=ringdown_taper,
        ringdown_output_stop=ringdown_output_stop,
        phase22_slope=phase22_slope,
    )
    return intrinsic, constellation


def _complex_spline_pair(times: np.ndarray, values: np.ndarray) -> tuple[object, object]:
    return make_ap_spline(times, values.real), make_ap_spline(times, values.imag)


def _source_envelope_splines(intrinsic: TPHMIntrinsicGrid):
    phase = _model_phase_splines(intrinsic)
    plus = [_complex_spline_pair(intrinsic.waveform_time, row) for row in intrinsic.plus_envelope]
    cross = [_complex_spline_pair(intrinsic.waveform_time, row) for row in intrinsic.cross_envelope]
    return phase, plus, cross


def _response_from_tphm_envelopes(
    times: np.ndarray,
    source: TPHMSourceParams,
    intrinsic: TPHMIntrinsicGrid,
    constellation,
    *,
    envelope_splines=None,
    tdi_generation: int = 1,
) -> THMTDIGrid:
    """Apply unequal-arm TDI to every reconstructed carrier analytic signal."""

    times = np.ascontiguousarray(np.asarray(times, dtype=np.float64))
    geometry = _response_geometry(times, source, constellation)
    arm_length, kr, app, apm, acp, acm = geometry
    phase_splines, plus_splines, cross_splines = (
        _source_envelope_splines(intrinsic)
        if envelope_splines is None
        else envelope_splines
    )
    ncarrier = len(intrinsic.modes)
    raw_m = np.empty((3, ncarrier, times.size), dtype=np.float64)
    raw_mf = np.empty_like(raw_m)
    taper = intrinsic.ringdown_taper

    def polarizations(source_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        live = ((source_time >= intrinsic.waveform_time[0]) &
                (source_time <= intrinsic.waveform_time[-1]))
        if taper is not None:
            live &= source_time < taper[1]
        plus = np.zeros((ncarrier, len(source_time)), dtype=np.complex128)
        cross = np.zeros_like(plus)
        if np.any(live):
            local = source_time[live]
            weight = 1.0 if taper is None else 1.0 - _smooth_step(local, *taper)
            for carrier in range(ncarrier):
                phasor = weight * np.exp(1j*phase_splines[carrier](local))
                plus_re, plus_im = plus_splines[carrier]
                cross_re, cross_im = cross_splines[carrier]
                plus[carrier, live] = (plus_re(local)+1j*plus_im(local))*phasor
                cross[carrier, live] = (cross_re(local)+1j*cross_im(local))*phasor
        return plus, cross

    if tdi_generation == 2:
        analytic = complex_tdi2(times, source.ecliptic_colatitude,
                                source.ecliptic_longitude, constellation[2],
                                polarizations)
        raw_m[:] = analytic.real
        raw_mf[:] = -analytic.imag
    else:
        for channel, triple in enumerate(TRIPLES):
            delays, coefp, coefc = _tdi_delays_and_coefficients(
                triple, times, arm_length, kr, app, apm, acp, acm
            )
            if taper is not None and np.max(delays) > taper[0]:
                hp, hc = polarizations(delays.ravel())
                hp = hp.reshape(ncarrier, *delays.shape)
                hc = hc.reshape(ncarrier, *delays.shape)
                analytic = np.sum(hp * coefp + hc * coefc, axis=-1)
                raw_m[channel] = analytic.real
                raw_mf[channel] = -analytic.imag
                continue
            for carrier in range(ncarrier):
                carrier_phase = np.asarray(phase_splines[carrier](delays), dtype=np.float64)
                phasor = np.exp(1j * carrier_phase)
                plus_re, plus_im = plus_splines[carrier]
                cross_re, cross_im = cross_splines[carrier]
                hplus = (
                    np.asarray(plus_re(delays), dtype=np.float64)
                    + 1j * np.asarray(plus_im(delays), dtype=np.float64)
                ) * phasor
                hcross = (
                    np.asarray(cross_re(delays), dtype=np.float64)
                    + 1j * np.asarray(cross_im(delays), dtype=np.float64)
                ) * phasor
                analytic = np.sum(hplus * coefp + hcross * coefc, axis=1)
                raw_m[channel, carrier] = analytic.real
                raw_mf[channel, carrier] = -analytic.imag

    detector_reference = times - kr[:, 0]
    reference_times = detector_reference
    track_times = times
    if taper is not None:
        reference_times = np.minimum(detector_reference, taper[1])
        track_times = np.minimum(times, taper[1])
    reference = np.stack([spline(reference_times) for spline in phase_splines])
    amplitude_splines = [
        make_ap_spline(intrinsic.waveform_time, row) for row in intrinsic.model_amplitude
    ]
    frequency_splines = [
        make_ap_spline(intrinsic.waveform_time, row) for row in intrinsic.model_frequency
    ]
    amplitude = np.stack([spline(track_times) for spline in amplitude_splines])
    frequency = np.stack([spline(track_times) for spline in frequency_splines])
    if taper is not None:
        amplitude *= 1.0 - _smooth_step(times, *taper)
    nan_values = np.full_like(raw_m, np.nan)
    return THMTDIGrid(
        time=times,
        detector_time=detector_reference,
        modes=intrinsic.modes,
        intrinsic_amplitude=np.ascontiguousarray(amplitude),
        intrinsic_phase=np.ascontiguousarray(reference),
        intrinsic_frequency=np.ascontiguousarray(frequency),
        raw_m=raw_m,
        raw_mf=raw_mf,
        signed_amplitude=nan_values.copy(),
        channel_phase=nan_values.copy(),
        reference_phase=np.ascontiguousarray(reference),
        channel_strain=np.sum(raw_m, axis=1),
    )


def compute_tphm_tdi_grid(
    source: TPHMSourceParams,
    intrinsic: TPHMIntrinsicGrid,
    constellation,
    *,
    tdi_generation: int = 1,
) -> THMTDIGrid:
    return _response_from_tphm_envelopes(
        intrinsic.response_time, source, intrinsic, constellation,
        tdi_generation=tdi_generation,
    )


def _response_times_through_blend(times: np.ndarray, blend_stop: float) -> np.ndarray:
    if not times[0] < blend_stop < times[-1]:
        return times
    # Give the sparse envelope spline a knot at the blend boundary, without
    # making it extrapolate or evaluating any points beyond the boundary.
    tolerance = 32.0 * np.finfo(np.float64).eps * max(1.0, abs(blend_stop))
    count = int(np.searchsorted(times, blend_stop - tolerance, side="left"))
    return np.r_[times[:max(1, count)], blend_stop]


def build_tphm_planning_bands(
    intrinsic: TPHMIntrinsicGrid,
    tdi: THMTDIGrid,
    shape: WDMShape,
) -> TPHMPlanningBands:
    """Bound each folded carrier's precession sideband family in frequency."""

    start = max(0.0, math.floor(float(tdi.time[0]) / shape.DT) * shape.DT)
    # The endpoint needs the full frequency track even when sparse TDI ends
    # at the blend. The frequency track uses the intrinsic model, not TDI.
    stop = min(shape.Tobs, float(intrinsic.response_time[-1]))
    count = max(2, int(math.ceil((stop - start) / shape.DT)) + 1)
    track_time = start + shape.DT * np.arange(count, dtype=np.float64)
    track_time[-1] = min(track_time[-1], stop)
    sample_time = track_time
    if intrinsic.ringdown_taper is not None:
        sample_time = np.minimum(track_time, intrinsic.waveform_time[-1])
    alpha_spline = make_ap_spline(intrinsic.waveform_time, intrinsic.alpha)
    gamma_spline = make_ap_spline(intrinsic.waveform_time, intrinsic.gamma)
    alpha = np.asarray(alpha_spline(sample_time), dtype=np.float64)
    gamma = np.asarray(gamma_spline(sample_time), dtype=np.float64)
    center = np.stack(
        [
            np.asarray(
                make_ap_spline(intrinsic.waveform_time, row)(sample_time),
                dtype=np.float64,
            )
            for row in intrinsic.model_frequency
        ]
    )
    if intrinsic.ringdown_taper is not None:
        # The packet plan still uses the nominal frequency support. Continue the
        # ringdown tracks analytically here without reconstructing the strain.
        late = track_time > sample_time
        if np.any(late):
            model = intrinsic.model
            mass = model.total_mass
            step = (track_time[late] - sample_time[late]) / mass
            d_alpha = model.precession_summary.ringdown_alpha_slope * step
            alpha[late] += d_alpha
            gamma[late] -= math.cos(float(intrinsic.beta[-1])) * d_alpha
            tau = (track_time[late] - intrinsic.coalescence_time) / mass
            for index, mode in enumerate(intrinsic.modes):
                state = model.carrier._positive_states[mode]
                if mode == (2, 2):
                    omega = model.carrier.mode22.evaluate_tau(tau)["omega22"]
                elif not state.zero_by_symmetry:
                    omega = np.asarray([_rd_omega(t, state.phase_coeffs) for t in tau])
                else:
                    continue
                center[index, late] = np.abs(omega) / (2.0 * PI * mass)
    edge_order = 2 if track_time.size > 2 else 1
    alpha_dot = np.gradient(alpha, track_time, edge_order=edge_order)
    gamma_dot = np.gradient(gamma, track_time, edge_order=edge_order)
    low = np.empty_like(center)
    high = np.empty_like(center)
    for carrier, (ell, abs_m) in enumerate(intrinsic.modes):
        sideband = (
            float(ell) * np.abs(alpha_dot) + float(abs_m) * np.abs(gamma_dot)
        ) / (2.0 * PI)
        margin = 3.0e-4 * center[carrier] + 4.0 / SECONDS_PER_YEAR
        low[carrier] = np.maximum(0.0, center[carrier] - sideband - margin)
        high[carrier] = center[carrier] + sideband + margin
    return TPHMPlanningBands(track_time, center, low, high)


@njit(cache=True)
def _compact_bounds_kernel(
    times: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    center: np.ndarray,
    endpoint_start: float,
    early_stop: float,
    waveform_stop: float,
    nt: int,
    nf: int,
    dt: float,
    df: float,
    fb: float,
    first_layer: int,
    last_layer: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    earliest = np.full(nf, nt + 1, dtype=np.int64)
    latest = np.full(nf, -1, dtype=np.int64)
    endpoint_center_low = math.inf
    endpoint_high = -math.inf
    for carrier in range(center.shape[0]):
        for index in range(times.size - 1):
            segment_start = times[index]
            segment_stop = times[index + 1]
            flo = min(low[carrier, index], low[carrier, index + 1])
            fhi = max(high[carrier, index], high[carrier, index + 1])
            if segment_stop >= endpoint_start and segment_start <= waveform_stop and fhi > 0.0:
                center_lo = min(center[carrier, index], center[carrier, index + 1])
                if center_lo > 0.0:
                    endpoint_center_low = min(endpoint_center_low, center_lo)
                endpoint_high = max(endpoint_high, fhi)
            if segment_stop < times[0] or segment_start > early_stop or fhi <= 0.0:
                continue
            lower_time = max(segment_start, times[0])
            upper_time = min(segment_stop, early_stop)
            if upper_time < lower_time:
                continue
            layer_lo = max(first_layer, int(math.ceil((flo - fb) / df)))
            layer_hi = min(last_layer, int(math.floor((fhi + fb) / df)))
            if layer_hi < layer_lo:
                continue
            pixel_lo = max(0, int(math.floor(lower_time / dt)))
            pixel_hi = min(nt - 1, int(math.ceil(upper_time / dt)))
            for layer in range(layer_lo, layer_hi + 1):
                earliest[layer] = min(earliest[layer], pixel_lo)
                latest[layer] = max(latest[layer], pixel_hi)
    return earliest, latest, endpoint_center_low, endpoint_high


def _compact_packet_plans(
    bands: TPHMPlanningBands,
    endpoint_start: float,
    endpoint_rise: float,
    waveform_stop: float,
    shape: WDMShape,
    *,
    first_layer: int = 1,
    last_layer: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Port of the compact physical-band support used by the C TPHM path.

    Optional inclusive layer limits restrict the track search and packet
    construction, not just the output map. Defaults preserve the LISA path.
    """

    first_layer = max(1, first_layer)
    last_layer = min(shape.nf - 1, shape.nf - 1 if last_layer is None else last_layer)
    early_stop = min(waveform_stop, endpoint_start + endpoint_rise)
    earliest, latest, endpoint_center_low, endpoint_high = _compact_bounds_kernel(
        bands.time,
        bands.low,
        bands.high,
        bands.center,
        endpoint_start,
        early_stop,
        waveform_stop,
        shape.nt,
        shape.nf,
        shape.DT,
        shape.DF,
        shape.FB,
        first_layer,
        last_layer,
    )

    if not math.isfinite(endpoint_center_low) or not math.isfinite(endpoint_high):
        endpoint_center_low = max(shape.DF, float(np.min(bands.center[:, -1])))
        endpoint_high = float(np.max(bands.high[:, -1]))
    endpoint_margin = 3.0 / endpoint_rise + shape.FB
    endpoint_margin = min(endpoint_margin, 0.5 * endpoint_center_low)
    endpoint_frequency_start = max(0.0, endpoint_center_low - endpoint_margin)
    endpoint_frequency_stop = min(
        (shape.nf - 1) * shape.DF + shape.FB,
        endpoint_high + 3.0 / endpoint_rise + shape.FB,
    )

    early_mid = np.full(shape.nf, -1, dtype=np.int64)
    early_size = np.zeros(shape.nf, dtype=np.int64)
    for layer in np.flatnonzero(latest >= earliest):
        early_mid[layer], early_size[layer] = _packet_plan_from_bounds(
            int(earliest[layer]), int(latest[layer]), shape
        )
    endpoint_mid = np.full(shape.nf, -1, dtype=np.int64)
    endpoint_size = np.zeros(shape.nf, dtype=np.int64)
    layer_lo = max(
        first_layer, int(math.ceil((endpoint_frequency_start - shape.FB) / shape.DF))
    )
    layer_hi = min(
        last_layer,
        int(math.floor((endpoint_frequency_stop + shape.FB) / shape.DF)),
    )
    if layer_hi >= layer_lo:
        center, size = _packet_plan_from_bounds(
            int(math.floor(endpoint_start / shape.DT)),
            int(math.ceil(waveform_stop / shape.DT)),
            shape,
        )
        endpoint_mid[layer_lo : layer_hi + 1] = center
        endpoint_size[layer_lo : layer_hi + 1] = size
    return (
        early_mid,
        early_size,
        endpoint_mid,
        endpoint_size,
        endpoint_frequency_start,
        endpoint_frequency_stop,
    )


def _response_envelope_splines(
    tdi: THMTDIGrid,
    intrinsic: TPHMIntrinsicGrid,
    channel_indices: Sequence[int],
):
    real_splines: list[object] = []
    imag_splines: list[object] = []
    phase_splines = _model_phase_splines(intrinsic)
    for carrier in range(len(intrinsic.modes)):
        phase = tdi.reference_phase[carrier]
        for channel in channel_indices:
            analytic = tdi.raw_m[channel, carrier] - 1j * tdi.raw_mf[channel, carrier]
            envelope = analytic * np.exp(-1j * phase)
            real_splines.append(make_ap_spline(tdi.time, envelope.real))
            imag_splines.append(make_ap_spline(tdi.time, envelope.imag))
    return real_splines, imag_splines, phase_splines


def _build_early_blocks(
    tdi: THMTDIGrid,
    intrinsic: TPHMIntrinsicGrid,
    bands: TPHMPlanningBands,
    channel_indices: Sequence[int],
    early_mid: np.ndarray,
    early_size: np.ndarray,
    endpoint_start: float,
    endpoint_rise: float,
    shape: WDMShape,
    *,
    bandwidth_hz: float,
    roll_seconds: float,
    envelope_splines=None,
    source: TPHMSourceParams | None = None,
    p_splines=None,
) -> tuple[list[_THMPartitionSpectrum], list[THMPartitionBlockDiagnostic], int]:
    frequency_band = shape.FB
    frequency_step = shape.DF
    time_pixel = shape.DT
    if bandwidth_hz <= 2.0 * frequency_band:
        raise ValueError("partition bandwidth must exceed the Meyer support width")
    if envelope_splines is None and (source is None or p_splines is None):
        raise ValueError("TDI envelopes need the reference-spacecraft geometry")
    times = np.asarray(bands.time, dtype=np.float64)
    time_start = max(0.0, float(times[0]))
    plan_stop = min(endpoint_start, float(times[-1]))
    endpoint_support_stop = min(endpoint_start + endpoint_rise, float(times[-1]))
    start_pixel = max(0, int(math.floor(time_start / time_pixel)))
    endpoint_pixel = min(shape.nt, int(math.floor(plan_stop / time_pixel)))
    roll_pixels = max(1, int(math.ceil(roll_seconds / time_pixel)))
    real_splines, imag_splines, phase_splines = (
        _response_envelope_splines(tdi, intrinsic, channel_indices)
        if envelope_splines is None
        else envelope_splines
    )
    channel_count = len(channel_indices)
    sampler = _EarlyBlockSampler(
        real_splines, imag_splines, phase_splines, channel_count,
        source=source if envelope_splines is None else None,
        p_splines=p_splines if envelope_splines is None else None,
    )
    blocks: list[_THMPartitionSpectrum] = []
    diagnostics: list[THMPartitionBlockDiagnostic] = []
    total_samples = 0
    active_layers = np.flatnonzero(early_size > 0)
    active_size = early_size[active_layers]
    packet_start_by_layer = (early_mid[active_layers] - 0.5 * active_size) * time_pixel
    packet_stop_by_layer = packet_start_by_layer + active_size * time_pixel
    layer_lower = active_layers * frequency_step - frequency_band
    layer_upper = active_layers * frequency_step + frequency_band

    for carrier in range(len(intrinsic.modes)):
        low_track = bands.low[carrier]
        high_track = bands.high[carrier]
        tiles: list[tuple[int, int]] = []
        tile_lo = start_pixel
        while tile_lo < endpoint_pixel:
            remaining = endpoint_pixel - tile_lo

            def width_fits(width: int) -> bool:
                support_lo = max(tile_lo - roll_pixels, start_pixel)
                support_hi = min(
                    (tile_lo + width + roll_pixels) * time_pixel,
                    endpoint_support_stop,
                )
                flo = _track_range_linear(
                    times, low_track, support_lo * time_pixel, support_hi
                )[0]
                fhi = _track_range_linear(
                    times, high_track, support_lo * time_pixel, support_hi
                )[1]
                taper_pad = frequency_band + PARTITION_FFT_MARGIN_CYCLES / roll_seconds
                return fhi - flo + 2.0 * taper_pad <= bandwidth_hz

            width = 1 << (remaining.bit_length() - 1)
            while width > 1 and not width_fits(width):
                width //= 2
            tiles.append((tile_lo, min(tile_lo + width, endpoint_pixel)))
            tile_lo = tiles[-1][1]

        boundaries = np.asarray(
            [float(tile_hi) * time_pixel for _, tile_hi in tiles], dtype=np.float64
        )
        boundary_roll = np.full(len(tiles), roll_seconds, dtype=np.float64)
        for index in range(max(len(tiles) - 1, 0)):
            available = boundaries[index + 1] - boundaries[index]
            boundary_roll[index] = max(
                min(roll_seconds, available, plan_stop - boundaries[index]), time_pixel
            )

        for index, (_tile_lo, _tile_hi) in enumerate(tiles):
            nonzero_start = time_start if index == 0 else boundaries[index - 1]
            nonzero_stop = (
                boundaries[index] + boundary_roll[index]
                if index < len(tiles) - 1
                else endpoint_support_stop
            )
            if nonzero_stop <= nonzero_start:
                continue
            rise_start = time_start if index == 0 else boundaries[index - 1]
            rise_stop = rise_start if index == 0 else rise_start + boundary_roll[index - 1]
            fall_start = boundaries[index] if index < len(tiles) - 1 else endpoint_start
            fall_stop = (
                fall_start + boundary_roll[index]
                if index < len(tiles) - 1
                else endpoint_start + endpoint_rise
            )
            fmin = _track_range_linear(times, low_track, nonzero_start, nonzero_stop)[0]
            fmax = _track_range_linear(times, high_track, nonzero_start, nonzero_stop)[1]
            frequency_pad = frequency_band
            for duration in (rise_stop - rise_start, fall_stop - fall_start):
                if duration > 0.0:
                    frequency_pad = max(
                        frequency_pad, frequency_band + PARTITION_FFT_MARGIN_CYCLES / duration
                    )
            layer_lo = max(1, int(math.floor((fmin - frequency_pad) / frequency_step)))
            layer_hi = min(shape.nf - 1, int(math.ceil((fmax + frequency_pad) / frequency_step)))
            heterodyne_layer = _centered_even_heterodyne_layer(layer_lo, layer_hi)
            shifted_extent = max(
                abs(layer_lo - heterodyne_layer), abs(layer_hi - heterodyne_layer), 1
            )
            local_bins = min(
                shape.nf,
                _next_power_of_two(
                    shifted_extent + PARTITION_FFT_NYQUIST_GUARD_LAYERS + 1
                ),
            )
            local_bins = coarsen_partition_sampling(
                local_bins, fmin, fmax, heterodyne_layer, frequency_pad - frequency_band, shape,
            )
            sample_start = math.floor(nonzero_start / time_pixel) * time_pixel
            support_pixels = max(1, int(math.ceil((nonzero_stop - sample_start) / time_pixel)))
            packet_time_pixels = _next_power_of_two(support_pixels + 2 * shape.mult)
            intersects = (
                (layer_upper >= fmin - frequency_pad)
                & (layer_lower <= fmax + frequency_pad)
                & (packet_stop_by_layer > nonzero_start)
                & (packet_start_by_layer < nonzero_stop)
            )
            if np.any(intersects):
                packet_time_pixels = max(packet_time_pixels, int(np.max(active_size[intersects])))
            packet_time_pixels = min(packet_time_pixels, shape.nt)
            sample_dt = time_pixel / float(local_bins)
            sample_count = packet_time_pixels * local_bins
            live_end = min(nonzero_stop, float(tdi.time[-1]), shape.Tobs)
            residual = sampler.sample(
                carrier, sample_start, sample_dt, sample_count,
                max(nonzero_start, float(tdi.time[0])), live_end,
                rise_start, rise_stop, fall_start, fall_stop,
                heterodyne_layer * frequency_step,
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
                    heterodyne_frequency=heterodyne_layer * frequency_step,
                )
            )
            total_samples += sample_count
    return blocks, diagnostics, total_samples


def _summed_source_polarizations(times: np.ndarray, envelope_splines, taper=None) -> np.ndarray:
    """Reconstruct the two analytic polarizations before taking any TDI delays."""

    phase_splines, plus_splines, cross_splines = envelope_splines
    if taper is not None and np.any(times > taper[0]):
        live = times < taper[1]
        values = np.zeros((times.size, 2), dtype=np.complex128)
        local = times[live]
        values[live] = _summed_source_polarizations(local, envelope_splines) * (
            1.0 - _smooth_step(local, *taper)
        )[:, None]
        return values
    result = np.zeros((times.size, 2), dtype=np.complex128)
    for phase, plus, cross in zip(phase_splines, plus_splines, cross_splines):
        phasor = np.exp(1j * phase(times))
        result[:, 0] += (plus[0](times) + 1j * plus[1](times)) * phasor
        result[:, 1] += (cross[0](times) + 1j * cross[1](times)) * phasor
    return result


def _sampled_endpoint_tdi(
    times: np.ndarray,
    source: TPHMSourceParams,
    intrinsic: TPHMIntrinsicGrid,
    constellation,
    envelope_splines,
    channel_indices: Sequence[int],
    data_dt: float,
    tdi_generation: int,
) -> np.ndarray | None:
    """Spline the summed polarizations on a fine source-time grid, then delay them."""

    knots = intrinsic.waveform_time
    spacing = np.diff(knots)
    alpha_rate = np.abs(np.diff(intrinsic.alpha)) / spacing
    beta_rate = np.abs(np.diff(intrinsic.beta)) / spacing
    gamma_rate = np.abs(np.diff(intrinsic.gamma)) / spacing
    carrier = np.abs(intrinsic.model_frequency)
    frequency_bound = np.max(np.stack([
        np.maximum(carrier[index, :-1], carrier[index, 1:])
        + (ell * (alpha_rate + beta_rate) + abs_m * gamma_rate) / (2.0 * PI)
        for index, (ell, abs_m) in enumerate(intrinsic.modes)
    ]), axis=0)
    return _delay_sampled_polarization_sum(
        times, source, constellation, channel_indices, knots, frequency_bound,
        lambda source_times: _summed_source_polarizations(source_times, envelope_splines, intrinsic.ringdown_taper),
        data_dt, tdi_generation,
        zero_after_support=intrinsic.ringdown_taper is not None,
    )


def _build_endpoint_block(
    source: TPHMSourceParams,
    intrinsic: TPHMIntrinsicGrid,
    constellation,
    envelope_splines,
    channel_indices: Sequence[int],
    endpoint_size: np.ndarray,
    endpoint_start: float,
    endpoint_rise: float,
    waveform_stop: float,
    frequency_start: float,
    frequency_stop: float,
    shape: WDMShape,
    tdi_generation: int = 1,
    summed_endpoint: bool = True,
) -> tuple[_THMPartitionSpectrum, int]:
    sample_start = math.floor(endpoint_start / shape.DT) * shape.DT
    support_pixels = max(1, int(math.ceil((waveform_stop - sample_start) / shape.DT)))
    packet_time_pixels = _next_power_of_two(support_pixels + 2 * shape.mult)
    active = endpoint_size[endpoint_size > 0]
    if active.size:
        packet_time_pixels = max(packet_time_pixels, int(np.max(active)))
    packet_time_pixels = min(packet_time_pixels, shape.nt)
    sample_count = packet_time_pixels * shape.nf
    sample_times = sample_start + shape.dt * np.arange(sample_count)
    sample_stop = (intrinsic.waveform_time[-1] if intrinsic.ringdown_taper is None
                   else intrinsic.ringdown_output_stop)
    live = (
        (sample_times >= endpoint_start)
        & (sample_times <= min(waveform_stop, sample_stop))
        & (sample_times >= intrinsic.waveform_time[0])
    )
    analytic = np.zeros((len(channel_indices), sample_count), dtype=np.complex128)
    if np.any(live):
        live_times = sample_times[live]
        response = (
            _sampled_endpoint_tdi(
                live_times, source, intrinsic, constellation, envelope_splines,
                channel_indices, shape.dt, tdi_generation,
            )
            if summed_endpoint else None
        )
        if response is None:
            endpoint_tdi = _response_from_tphm_envelopes(
                live_times, source, intrinsic, constellation,
                envelope_splines=envelope_splines, tdi_generation=tdi_generation,
            )
            indices = list(channel_indices)
            response = np.sum(
                endpoint_tdi.raw_m[indices] - 1j * endpoint_tdi.raw_mf[indices], axis=1,
            )
        weight = _smooth_step(live_times, endpoint_start, endpoint_start + endpoint_rise)
        weight *= 1.0 - _smooth_step(live_times, waveform_stop, waveform_stop + shape.dt)
        analytic[:, live] = weight * response
    spectrum = np.fft.fft(analytic, axis=1) * shape.dt
    return (
        _THMPartitionSpectrum(
            carrier_index=-1,
            block_start=sample_start,
            nonzero_start=endpoint_start,
            nonzero_stop=waveform_stop + shape.dt,
            frequency_min=frequency_start,
            frequency_max=frequency_stop,
            frequency_pad=shape.FB,
            heterodyne_layer=0,
            sample_dt=shape.dt,
            spectrum=spectrum,
        ),
        sample_count,
    )


def generate_tphm_tdi_wdm(
    source: TPHMSourceParams = TPHMSourceParams(),
    shape: WDMShape = WDMShape(),
    channels: Iterable[str] = CHANNELS,
    *,
    modes: Sequence[int | tuple[int, int]] | str = "default",
    nsmax: int = 10000,
    coefficient_backend: str = "auto",
    compute_wdm: bool = True,
    wdm_method: str = "partitioned-fft",
    tapestry_response_order: int = 1,
    partition_bandwidth_hz: float = PARTITION_FFT_BANDWIDTH_HZ,
    partition_roll_seconds: float = PARTITION_FFT_ROLL_SECONDS,
    tdi_generation: int = 1,
    summed_endpoint: bool = True,
    intrinsic_grid: str = "linear-log-linear",
    response_grid: str = "merger-seed",
    refine_response_nulls: bool = True,
    rotation_basis: str = "euler",
    truncate_ringdown: bool = True,
    full_sparse_tdi: bool = False,
    hermite_22: bool = True,
    spin_orbit_envelope: bool = True,
    spin_orbit_response: bool = True,
) -> TPHMTDIWDMResult:
    """Generate sparse TPHM WDM pixels with partitioned FFTs or Tapestry.

    Set ``summed_endpoint=False`` to evaluate each carrier separately at
    every delayed source time in the full-cadence endpoint.
    The intrinsic and response grids are pre-planned by default. Select
    ``intrinsic_grid="adaptive", response_grid="adaptive"`` for the old planners.
    The merger seed limits the spin-orbit advance and refines cells near
    transfer nulls before hand-off. ``spin_orbit_response=False`` and
    ``refine_response_nulls=False`` disable those controls independently.
    Neither changes the adaptive precession integration.
    ``truncate_ringdown=False`` retains the full modeled tail for comparisons.
    ``full_sparse_tdi=True`` evaluates the sparse response past the blend for
    diagnostics. Response-only requests always return the full sparse grid.
    The 22 phase uses frequency-constrained Hermite interpolation by default.
    Set ``hermite_22=False`` to use the previous Akima spline.
    Set ``spin_orbit_envelope=False`` for the old fixed early envelope cadence.
    ``rotation_basis="cartesian"`` uses phasors for the Wigner rotations;
    the planning bands still use the Euler angle histories.
    """

    requested = tuple(channel.upper() for channel in channels)
    if not requested or any(channel not in CHANNELS for channel in requested):
        raise ValueError("channels must be selected from X, Y, Z")
    if wdm_method not in {"partitioned-fft", "tapestry"}:
        raise ValueError("wdm_method must be 'partitioned-fft' or 'tapestry'")
    if tdi_generation not in (1, 2):
        raise ValueError("tdi_generation must be 1 or 2")
    if tapestry_response_order not in (0, 1):
        raise ValueError("tapestry_response_order must be 0 or 1")
    channel_indices = [CHANNELS.index(channel) for channel in requested]
    timings: dict[str, float] = {}

    started = time.perf_counter()
    intrinsic, constellation = build_tphm_intrinsic_grid(
        source,
        shape,
        modes=modes,
        nsmax=nsmax,
        coefficient_backend=coefficient_backend,
        intrinsic_grid=intrinsic_grid,
        response_grid=response_grid,
        refine_response_nulls=refine_response_nulls,
        tdi_generation=tdi_generation,
        rotation_basis=rotation_basis,
        truncate_ringdown=truncate_ringdown and compute_wdm,
        hermite_22=hermite_22,
        spin_orbit_envelope=spin_orbit_envelope,
        spin_orbit_response=spin_orbit_response,
    )
    timings["intrinsic_and_precession"] = time.perf_counter() - started

    response_times = intrinsic.response_time
    if compute_wdm:
        endpoint_start, endpoint_rise, waveform_stop = _endpoint_window(
            source, shape, intrinsic.model.total_mass, tdi_generation,
        )
        if endpoint_rise <= 0.0:
            raise ValueError("partition endpoint has no overlap with the observation")
        if not full_sparse_tdi:
            response_times = _response_times_through_blend(
                response_times, endpoint_start + endpoint_rise,
            )

    envelope_splines = _source_envelope_splines(intrinsic)
    started = time.perf_counter()
    tdi = _response_from_tphm_envelopes(
        response_times,
        source,
        intrinsic,
        constellation,
        envelope_splines=envelope_splines,
        tdi_generation=tdi_generation,
    )
    timings["sparse_tdi"] = time.perf_counter() - started

    started = time.perf_counter()
    bands = build_tphm_planning_bands(intrinsic, tdi, shape)
    timings["track_planning"] = time.perf_counter() - started
    if not compute_wdm:
        empty = {channel: _empty_channel(shape) for channel in requested}
        timings["fast_wdm"] = 0.0
        return TPHMTDIWDMResult(
            source, shape, intrinsic, tdi, bands, empty, (), timings
        )

    started = time.perf_counter()
    (
        early_mid,
        early_size,
        endpoint_mid,
        endpoint_size,
        endpoint_frequency_start,
        endpoint_frequency_stop,
    ) = _compact_packet_plans(
        bands, endpoint_start, endpoint_rise, waveform_stop, shape
    )
    timings["partition_plan"] = time.perf_counter() - started

    early_blocks = None
    tapestry_channels = None
    if wdm_method == "partitioned-fft":
        started = time.perf_counter()
        early_blocks, diagnostics, early_samples = _build_early_blocks(
            tdi,
            intrinsic,
            bands,
            channel_indices,
            early_mid,
            early_size,
            endpoint_start,
            endpoint_rise,
            shape,
            bandwidth_hz=float(partition_bandwidth_hz),
            roll_seconds=float(partition_roll_seconds),
            source=source,
            p_splines=constellation[2],
        )
        timings["partition_early_fft"] = time.perf_counter() - started
    else:
        from phenomtphm_tdi_tapestry import build_tapestry_early_wdm

        started = time.perf_counter()
        tapestry_channels, diagnostics, early_samples, tapestry_timings = (
            build_tapestry_early_wdm(
                source,
                intrinsic,
                tdi,
                bands,
                constellation,
                requested,
                early_mid,
                early_size,
                endpoint_start,
                endpoint_rise,
                shape,
                bandwidth_hz=float(partition_bandwidth_hz),
                roll_seconds=float(partition_roll_seconds),
                response_order=tapestry_response_order,
                tdi_generation=tdi_generation,
            )
        )
        timings.update(tapestry_timings)
        timings["tapestry_early_total"] = time.perf_counter() - started

    started = time.perf_counter()
    endpoint_block, endpoint_samples = _build_endpoint_block(
        source,
        intrinsic,
        constellation,
        envelope_splines,
        channel_indices,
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
    timings["partition_endpoint_fft"] = time.perf_counter() - started

    started = time.perf_counter()
    early_channels = (
        _partition_blocks_to_wdm(
            early_blocks, early_mid, early_size, shape, len(channel_indices)
        )
        if early_blocks is not None
        else [tapestry_channels[channel] for channel in requested]
    )
    endpoint_channels = _partition_blocks_to_wdm(
        (endpoint_block,), endpoint_mid, endpoint_size, shape, len(channel_indices)
    )
    merged = _merge_sparse_channel_lists(early_channels, endpoint_channels, shape)
    output = {CHANNELS[channel]: result for channel, result in zip(channel_indices, merged)}
    timings["partition_packet_wdm"] = time.perf_counter() - started
    timings["partition_blocks"] = float(len(diagnostics) + 1)
    timings["partition_early_samples"] = float(early_samples)
    timings["partition_endpoint_samples"] = float(endpoint_samples)
    timings["partition_endpoint_start"] = endpoint_start
    timings["partition_endpoint_rise"] = endpoint_rise
    timings["fast_wdm"] = (
        timings["partition_plan"]
        + timings.get("partition_early_fft", timings.get("tapestry_early_total", 0.0))
        + timings["partition_endpoint_fft"]
        + timings["partition_packet_wdm"]
    )
    return TPHMTDIWDMResult(
        source,
        shape,
        intrinsic,
        tdi,
        bands,
        output,
        tuple(diagnostics),
        timings,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="default")
    parser.add_argument("--channels", default="XYZ")
    parser.add_argument("--m1-solar", type=float, default=TPHMSourceParams.m1_solar)
    parser.add_argument("--m2-solar", type=float, default=TPHMSourceParams.m2_solar)
    parser.add_argument("--chi1x", type=float, default=TPHMSourceParams.chi1x)
    parser.add_argument("--chi1y", type=float, default=TPHMSourceParams.chi1y)
    parser.add_argument("--chi1z", type=float, default=TPHMSourceParams.chi1)
    parser.add_argument("--chi2x", type=float, default=TPHMSourceParams.chi2x)
    parser.add_argument("--chi2y", type=float, default=TPHMSourceParams.chi2y)
    parser.add_argument("--chi2z", type=float, default=TPHMSourceParams.chi2)
    parser.add_argument("--phic", type=float, default=TPHMSourceParams.phic)
    parser.add_argument("--tc", type=float, default=TPHMSourceParams.tc)
    parser.add_argument("--distance-gpc", type=float, default=TPHMSourceParams.distance_gpc)
    parser.add_argument("--theta", type=float, default=TPHMSourceParams.ecliptic_colatitude)
    parser.add_argument("--lambda", dest="longitude", type=float, default=TPHMSourceParams.ecliptic_longitude)
    parser.add_argument("--psi", type=float, default=TPHMSourceParams.polarization)
    parser.add_argument("--cosi", type=float, default=TPHMSourceParams.cos_inclination)
    parser.add_argument("--tau-ref", type=float)
    parser.add_argument("--nf", type=int, default=WDMShape.nf)
    parser.add_argument("--nt", type=int, default=WDMShape.nt)
    parser.add_argument("--dt", type=float, default=WDMShape.dt)
    parser.add_argument("--tdi-generation", type=int, choices=(1, 2), default=1)
    parser.add_argument("--nsmax", type=int, default=10000)
    parser.add_argument(
        "--coefficient-backend",
        choices=("auto", "native", "python", "reference"),
        default="auto",
    )
    parser.add_argument("--partition-bandwidth-hz", type=float, default=PARTITION_FFT_BANDWIDTH_HZ)
    parser.add_argument("--partition-roll-seconds", type=float, default=PARTITION_FFT_ROLL_SECONDS)
    parser.add_argument("--wdm-method", choices=("partitioned-fft", "tapestry"), default="partitioned-fft")
    parser.add_argument("--intrinsic-grid", choices=("adaptive", "linear-log-linear"), default="linear-log-linear")
    parser.add_argument("--response-grid", choices=("adaptive", "merger-seed"), default="merger-seed")
    parser.add_argument("--no-null-refinement", action="store_true", help="use the raw merger-seed response grid")
    parser.add_argument("--full-ringdown", action="store_true", help="retain the full modeled ringdown tail")
    parser.add_argument("--full-sparse-tdi", action="store_true", help="evaluate sparse TDI past the endpoint blend")
    parser.add_argument(
        "--hermite-22", action=argparse.BooleanOptionalAction, default=True,
        help="use a frequency-constrained spline for the 22 phase (default: enabled)",
    )
    parser.add_argument(
        "--spin-orbit-envelope", action=argparse.BooleanOptionalAction, default=True,
        help="tighten the early precession envelope cadence using the spin-orbit rate",
    )
    parser.add_argument(
        "--spin-orbit-response", action=argparse.BooleanOptionalAction, default=True,
        help="limit the spin-orbit phase advance between pre-planned TDI response knots",
    )
    parser.add_argument("--rotation-basis", choices=("euler", "cartesian"), default="euler")
    parser.add_argument("--tapestry-response-order", type=int, choices=(0, 1), default=1)
    parser.add_argument("--no-wdm", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    source = TPHMSourceParams(
        m1_solar=args.m1_solar,
        m2_solar=args.m2_solar,
        chi1=args.chi1z,
        chi2=args.chi2z,
        chi1x=args.chi1x,
        chi1y=args.chi1y,
        chi2x=args.chi2x,
        chi2y=args.chi2y,
        phic=args.phic,
        tc=args.tc,
        distance_gpc=args.distance_gpc,
        ecliptic_colatitude=args.theta,
        ecliptic_longitude=args.longitude,
        polarization=args.psi,
        cos_inclination=args.cosi,
        tau_ref=args.tau_ref,
    )
    shape = WDMShape(nf=args.nf, nt=args.nt, dt=args.dt)
    result = generate_tphm_tdi_wdm(
        source,
        shape,
        channels=tuple(args.channels.upper()),
        modes=args.modes,
        nsmax=args.nsmax,
        coefficient_backend=args.coefficient_backend,
        compute_wdm=not args.no_wdm,
        wdm_method=args.wdm_method,
        tapestry_response_order=args.tapestry_response_order,
        partition_bandwidth_hz=args.partition_bandwidth_hz,
        partition_roll_seconds=args.partition_roll_seconds,
        tdi_generation=args.tdi_generation,
        intrinsic_grid=args.intrinsic_grid,
        response_grid=args.response_grid,
        refine_response_nulls=not args.no_null_refinement,
        rotation_basis=args.rotation_basis,
        truncate_ringdown=not args.full_ringdown,
        full_sparse_tdi=args.full_sparse_tdi,
        hermite_22=args.hermite_22,
        spin_orbit_envelope=args.spin_orbit_envelope,
        spin_orbit_response=args.spin_orbit_response,
    )
    print(f"waveform_samples {result.intrinsic.waveform_time.size}")
    print(f"response_samples {result.tdi.time.size}")
    for channel in result.channels:
        print(f"channel {channel} active_pixels {result.channels[channel].values.size}")
    if args.timing:
        for key, value in result.timings.items():
            print(f"{key} {value:.9e}")


if __name__ == "__main__":
    _main()


__all__ = [
    "TPHMIntrinsicGrid",
    "TPHMPlanningBands",
    "TPHMSourceParams",
    "TPHMTDIWDMResult",
    "build_tphm_intrinsic_grid",
    "build_tphm_planning_bands",
    "compute_tphm_tdi_grid",
    "generate_tphm_tdi_wdm",
]
