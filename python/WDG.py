# Copyright (C) Neil Cornish and Noah Pearson.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Meyer/WDM and modified Gaussian/Wilson transforms and their inverses."""

import argparse
import math
import operator
from functools import lru_cache
import numpy as np
import sys

def tw_freq(x, NF, NT, fs, q=8, window_choice="meyer"):
    """transform time domain to time-frequency using the frequency domain version of the transform
    * x: time series data
    * NF, NT: number of frequency, time pixels
    * fs: sampling frequency
    * q: Wilson frequency-tail truncation in half-band units.

    The Meyer window used by the C codes is compact in frequency, so q does
    not affect that branch. The modified Gaussian/Wilson window is formally
    infinite in both time and frequency. For the frequency-domain transform we
    therefore keep q half-bands of its exponentially decaying frequency tail.
    """

    N = NF*NT

    dt = 1/fs
    Tobs = N*dt

    dataf = np.fft.fft(x)*dt
    return fw_freq(dataf, NF, NT, fs, q=q, window_choice=window_choice)

def load_table(path):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data

def uniform_spacing(values, path, label):
    values = np.asarray(values, dtype=float)
    diffs = np.diff(values)
    if diffs.size == 0:
        raise ValueError(f"{path} needs at least two rows to infer {label} spacing")

    spacing = np.median(diffs)
    if spacing <= 0:
        raise ValueError(f"{path} has non-positive {label} spacing")

    atol = max(1.0e-12, 1.0e-8*abs(spacing))
    if not np.allclose(diffs, spacing, rtol=1.0e-6, atol=atol):
        raise ValueError(f"{path} has non-uniform {label} spacing")

    return spacing

def infer_fs_from_time_column(times, path):
    dt = uniform_spacing(times, path, "time")
    return 1.0/dt

def infer_fs_from_frequency_column(freqs, N, path):
    df = uniform_spacing(freqs, path, "frequency")
    expected = df*np.arange(1, N//2)
    atol = max(1.0e-9, 1.0e-6*abs(df))
    if not np.allclose(freqs, expected, rtol=1.0e-6, atol=atol):
        raise ValueError(
            f"{path} frequency column is not consistent with bins 1..N/2-1 "
            f"for N={N}"
        )
    return N*df

def choose_sample_rate(requested_fs, inferred_fs, source):
    if requested_fs is None:
        return inferred_fs
    if requested_fs <= 0:
        raise ValueError("--fs must be positive")
    if not np.isclose(requested_fs, inferred_fs, rtol=1.0e-6, atol=0.0):
        print(
            f"Warning: --fs={requested_fs:.12g} Hz differs from "
            f"{source}-column inference {inferred_fs:.12g} Hz; using --fs.",
            file=sys.stderr,
        )
    return requested_fs

def read_time_data(path, NF, NT):
    data = load_table(path)
    if data.shape[0] != NF*NT or data.shape[1] < 2:
        raise ValueError(f"{path} does not match NF*NT={NF*NT} two-column time data")
    inferred_fs = infer_fs_from_time_column(data[:, 0], path)
    return data[:, 1], inferred_fs

def read_freq_data(path, NF, NT):
    rows = load_table(path)
    N = NF*NT
    if rows.shape[0] != N//2-1 or rows.shape[1] < 3:
        raise ValueError(f"{path} does not match N/2-1={N//2-1} three-column frequency data")

    inferred_fs = infer_fs_from_frequency_column(rows[:, 0], N, path)
    dataf = np.zeros(N, dtype=np.complex128)
    dataf[1:N//2] = rows[:, 1] + 1j*rows[:, 2]
    dataf[N//2+1:] = np.conj(dataf[1:N//2][::-1])
    return dataf, inferred_fs

def fw_freq(dataf, NF, NT, fs, q=8, window_choice="meyer"):
    """Frequency-domain WDM transform using the C-code conventions.

    For Meyer, this is the same compact-support Eq. 17 implementation as
    wdm_viafreq.c. For Wilson, the Gaussian frequency-domain window is not
    compact: samples outside the principal |l| < NT/2 band still contribute.
    Those tail samples are accumulated into the NT-point inverse FFT modulo NT.
    This is the frequency-domain analogue of truncating the long time-domain
    Meyer window in wdm_transform.c.
    """

    N = NF*NT
    dt = 1/fs
    Tobs = N*dt

    max_l, phif = _frequency_window(NF, NT, fs, q, window_choice)

    # object to store wavelet coefficients
    wave = np.zeros((NT, NF+1))
    scale = 2*np.sqrt(np.pi)/Tobs

    # loop through frequencies and apply Meyer wavelet window
    for m in range(NF+1):
        DX = np.zeros(NT,dtype=np.complex128)

        for l in range(-max_l,max_l):
            n = l + NT//2 # index range [0,NT-1]
            jj = l + m*NT//2

            if window_choice == 'wilson':
                # Tails beyond the principal NT samples have the same Fourier
                # phase on the WDM time grid up to periodic wrapping, so they
                # add into the same length-NT inverse FFT bins. This is the
                # essential difference from the compact Meyer branch below.
                DX[l % NT] += dataf[jj % N]*phif[abs(l)]
            else:
                if m == 0 or m == NF:
                    DX[n] = dataf[jj % N]*phif[abs(l)]
                elif jj > 0 and jj < N//2:
                    DX[n] = dataf[jj]*phif[abs(l)]

        # inverse transform
        data = np.fft.ifft(DX)*NT

        for n in range(NT):
            if m == 0 or m == NF:
                if (n+m) % 2 == 0:
                    wave[n,m] = scale*np.real(data[n])/np.sqrt(2.0)
            elif m % 2 == 0:
                if (n+m) % 2 == 0:
                    wave[n,m] = scale*np.real(data[n])
                else:
                    wave[n,m] = scale*np.imag(data[n])
            else:
                if (n+m) % 2 == 0:
                    wave[n,m] = scale*np.real(data[n])
                else:
                    wave[n,m] = -scale*np.imag(data[n])

    return wave


def _positive_integer(value, name):
    """Require integer grid sizes, not bools or silently truncated floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


@lru_cache(maxsize=8)
def _frequency_window(NF, NT, fs, q, window_choice):
    """Share the unchanged forward window with synthesis and refinement."""
    Tobs = NF*NT/fs
    DF = fs/(2*NF)
    if window_choice == "meyer":
        max_l = NT//2
        phif = np.array([meyer_fd(i*(2*np.pi/Tobs), DF)
                        for i in range(max_l+1)])
    elif window_choice == "wilson":
        q = _positive_integer(q, "q")
        max_l = q*NT//2
        phif = wilson_fd(np.arange(max_l+1)/Tobs, DF, 0.5)
        phif = np.real_if_close(phif, tol=1000).astype(float)/np.sqrt(2*np.pi*DF)
    else:
        raise ValueError("window_choice must be 'meyer' or 'wilson'")
    phif.setflags(write=False)
    return max_l, phif


class _InversePlan:
    """Matrix-free analysis/physical adjoint with the original parity rules."""

    def __init__(self, NF, NT, fs, q, window_choice):
        self.nf, self.nt, self.fs = NF, NT, fs
        self.n = NF*NT
        self.duration = self.n/fs
        self.scale = 2*np.sqrt(np.pi)/self.duration
        self.wilson = window_choice == "wilson"
        max_l, phif = _frequency_window(NF, NT, fs, q, window_choice)
        # Keep the forward transform's half-open, possibly multiply wrapped
        # tail interval exactly. Symmetrizing it would change the transform.
        self.offsets = np.arange(-max_l, max_l, dtype=np.int64)
        self.weights = phif[np.abs(self.offsets)]
        self.packet_bins = (self.offsets % NT if self.wilson
                            else self.offsets+NT//2)
        layers = np.arange(NF+1)
        self.even = (layers[:, None]+np.arange(NT)) % 2 == 0
        self.sign = np.where(layers % 2 == 0, 1., -1.)[:, None]
        self.ends = (layers == 0) | (layers == NF)
        self.negative_bins = (-np.arange(self.n)) % self.n

    def _bins_and_weights(self, layer):
        bins = layer*(self.nt//2)+self.offsets
        weights = self.weights
        if not self.wilson and layer not in (0, self.nf):
            weights = weights*((bins > 0) & (bins < self.n//2))
        return bins % self.n, weights

    def analysis(self, spectrum):
        """Same map as fw_freq, vectorized for repeated residual checks."""
        packets = np.zeros((self.nf+1, self.nt), dtype=complex)
        for layer in range(self.nf+1):
            bins, weights = self._bins_and_weights(layer)
            if self.wilson:
                np.add.at(packets[layer], self.packet_bins, spectrum[bins]*weights)
            else:
                packets[layer] = spectrum[bins]*weights
        data = np.fft.ifft(packets, axis=-1)*self.nt
        wave = self.scale*np.where(self.even, data.real, self.sign*data.imag)
        wave[self.ends] = np.where(self.even[self.ends],
                                  self.scale*data.real[self.ends]/np.sqrt(2.), 0.)
        return np.ascontiguousarray(wave.T)

    def adjoint(self, wave):
        """Adjoint for sum(w*v) versus sum(X*conj(Y))/duration."""
        dual = self.scale*wave.T*np.where(self.even, 1., 1j*self.sign)
        dual[self.ends] = self.scale*wave.T[self.ends]/np.sqrt(2.)
        packets = np.fft.fft(dual, axis=-1)
        result = np.zeros(self.n, dtype=complex)
        for layer in range(self.nf+1):
            bins, weights = self._bins_and_weights(layer)
            # Both packet tails and full-FFT bins can wrap more than once.
            np.add.at(result, bins, packets[layer, self.packet_bins]*weights)
        return .5*self.duration*(result+np.conj(result[self.negative_bins]))


@lru_cache(maxsize=4)
def _inverse_plan(NF, NT, fs, q, window_choice):
    return _InversePlan(NF, NT, fs, q, window_choice)


def _inverse_inputs(wave, NF, NT, fs, q, window_choice):
    NF = _positive_integer(NF, "NF")
    NT = _positive_integer(NT, "NT")
    if NT % 2:
        raise ValueError("NT must be even")
    try:
        fs = float(fs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fs must be finite and positive") from exc
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive")
    if window_choice not in ("meyer", "wilson"):
        raise ValueError("window_choice must be 'meyer' or 'wilson'")
    q = _positive_integer(q, "q") if window_choice == "wilson" else 1
    wave = np.asarray(wave)
    if wave.shape != (NT, NF+1) or np.iscomplexobj(wave):
        raise ValueError(f"real coefficients with shape {(NT, NF+1)} required")
    wave = np.asarray(wave, dtype=float)
    if not np.all(np.isfinite(wave)):
        raise ValueError("coefficients must be finite")
    # These are not basis coefficients. Silently dropping them would make
    # the promise of coefficient-space round trips misleading.
    for layer in (0, NF):
        if np.any(wave[(np.arange(NT)+layer) % 2 != 0, layer] != 0):
            raise ValueError("nonzero invalid endpoint-parity coefficients")
    return wave, _inverse_plan(NF, NT, fs, q, window_choice)


def adjoint_freq(wave, NF, NT, fs, q=8, window_choice="meyer"):
    """Sum the original basis atoms; return full physical FFT, fft(x)/fs.

    For Meyer this is also the inverse. For finite-tail Gaussian/Wilson
    coefficients it is only approximately the inverse: use wf_freq for
    residual-corrected inversion. All omitted pixels must be explicitly
    zero-filled in the complete real (NT, NF+1) array. Invalid endpoint
    parity pixels must be zero. The input is never modified.
    """
    wave, plan = _inverse_inputs(wave, NF, NT, fs, q, window_choice)
    return plan.adjoint(wave)


def adjoint_time(wave, NF, NT, fs, q=8, window_choice="meyer"):
    """Sum the original real basis atoms in time, with physical normalization."""
    spectrum = adjoint_freq(wave, NF, NT, fs, q=q, window_choice=window_choice)
    return np.fft.ifft(spectrum).real*float(fs)


def wf_freq(wave, NF, NT, fs, q=8, window_choice="meyer", *,
            rtol=1.e-12, maxiter=100):
    """Inverse wavelet -> full Hermitian physical FFT, matching fw_freq input.

    The output has NF*NT bins and normalization fft(x)/fs, including DC
    and Nyquist. Use exactly the same grid, sample rate, window and Wilson
    tail cutoff q as in the forward transform.

    Meyer uses its orthonormal adjoint directly. Gaussian/Wilson uses the
    adjoint plus matrix-free conjugate-gradient refinement because the
    finite-tail window is not exactly orthogonal. The stopping criterion
    is ||fw_freq(result)-wave||_2 <= rtol*||wave||_2. Failure to meet it
    raises RuntimeError; maxiter counts correction steps, not samples.
    No dense transform matrix is formed.

    Coefficients must be a finite real array of shape (NT, NF+1), with
    zero invalid endpoint-parity pixels. Masking other pixels to zero is
    supported. For Wilson, this reconstructs with the dual basis; use
    adjoint_freq instead to sum the original truncated basis atoms.
    """
    wave, plan = _inverse_inputs(wave, NF, NT, fs, q, window_choice)
    try:
        rtol = float(rtol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("rtol must be finite and between zero and one") from exc
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and between zero and one")
    maxiter = _positive_integer(maxiter, "maxiter")
    amplitude = float(np.max(np.abs(wave)))
    if amplitude == 0:
        return np.zeros(plan.n, dtype=complex)
    # Normalize once to protect the iterative dot products for physical
    # strain (~1e-21), and for unusually large or small test inputs.
    target = wave/amplitude
    result = plan.adjoint(target)
    if not plan.wilson:
        return result*amplitude
    tolerance = rtol*np.linalg.norm(target)
    residual = target-plan.analysis(result)
    if np.linalg.norm(residual) <= tolerance:
        return result*amplitude
    direction = residual.copy()
    rr = float(np.sum(residual*residual))
    # Solve W W* y = wave, accumulating x = W* y in Fourier space.
    # W* is the physical adjoint, so W W* is symmetric positive definite
    # on the valid coefficient layout, without Fourier endpoint weights
    # having to enter this coefficient-space CG inner product.
    for _ in range(maxiter):
        step = plan.adjoint(direction)
        mapped = plan.analysis(step)
        curvature = float(np.sum(direction*mapped))
        if not np.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("Wilson inverse lost positive curvature")
        alpha = rr/curvature
        result += alpha*step
        residual -= alpha*mapped
        new_rr = float(np.sum(residual*residual))
        if np.sqrt(new_rr) <= tolerance:
            # Check the true forward residual, not just CG's recurrence.
            residual = target-plan.analysis(result)
            new_rr = float(np.sum(residual*residual))
            if np.sqrt(new_rr) <= tolerance:
                return result*amplitude
            direction = residual.copy()
        else:
            direction = residual+(new_rr/rr)*direction
        rr = new_rr
    relative_error = np.linalg.norm(target-plan.analysis(result))/np.linalg.norm(target)
    raise RuntimeError(f"Wilson inverse did not converge after {maxiter} corrections "
                       f"(relative coefficient residual {relative_error:.3g})")


def wt_freq(wave, NF, NT, fs, q=8, window_choice="meyer", *,
            rtol=1.e-12, maxiter=100):
    """Inverse wavelet -> real time series; inverse of tw_freq.

    See wf_freq for Wilson residual correction and the distinction from
    adjoint_time. The result is fs*ifft(wf_freq(...)).real, with NF*NT
    samples and no additional user normalization needed.
    """
    spectrum = wf_freq(wave, NF, NT, fs, q=q, window_choice=window_choice,
                       rtol=rtol, maxiter=maxiter)
    return np.fft.ifft(spectrum).real*float(fs)

def write_gnuplot_data(path, wave, NF, NT, fs):
    dt = 1/fs
    DT = dt*NF
    DF = 1/(2*dt*NF)

    with open(path, "w", encoding="utf-8") as out:
        for m in range(NF+1):
            if m == 0:
                fplot = 0.25*DF
            elif m == NF:
                fplot = (NF-0.25)*DF
            else:
                fplot = m*DF

            for n in range(NT):
                if (m == 0 or m == NF) and (n+m) % 2 != 0:
                    continue
                out.write(f"{n*DT:e} {fplot:e} {wave[n,m]:.14e}\n")
            out.write("\n")

def write_gnuplot_script(path, data_path, output_png, NF, NT, fs, zmax):
    dt = 1/fs
    Tobs = NF*NT*dt
    with open(path, "w", encoding="utf-8") as out:
        out.write("set term png enhanced truecolor crop font Helvetica 18  size 1200,800\n")
        out.write(f"set output '{output_png}'\n")
        out.write("set pm3d map corners2color c1\n")
        out.write("set ylabel 'f (Hz)'\n")
        out.write("set xlabel 't (s)'\n")
        out.write(f"set xrange [0:{Tobs:e}]\n")
        out.write(f"set yrange [0:{0.5/dt:e}]\n")
        out.write(f"set cbrange [{-zmax:e}:{zmax:e}]\n")
        out.write("set palette defined (0 '#b2182b', 1 '#ef8a62', 2 '#fddbc7', 3 '#ffffff', 4 '#d1e5f0', 5 '#67a9cf', 6 '#2166ac')\n")
        out.write(f"splot '{data_path}' using 1:2:3 notitle\n")

def rounded_color_scale(wave):
    ymax = np.max(np.abs(wave))
    if ymax == 0:
        return 1.0
    decade = 10.0**np.floor(np.log10(ymax))
    return np.ceil(ymax/decade)*decade

def main():
    parser = argparse.ArgumentParser(description="Compute a WDM transform and write gnuplot-ready output.")
    parser.add_argument("filename")
    parser.add_argument("domain", choices=["time", "freq", "0", "1"], help="input type: time/0 or freq/1")
    parser.add_argument("--nf", type=int, default=256)
    parser.add_argument("--nt", type=int, default=256)
    parser.add_argument(
        "--fs",
        type=float,
        default=None,
        help="sample rate in Hz; omit to infer it from the input file's first column",
    )
    parser.add_argument("--q", type=int, default=8, help="Wilson frequency-tail truncation in half-band units")
    parser.add_argument("--window", choices=["meyer", "wilson"], default="meyer")
    parser.add_argument("--data-out", default="BinaryPy.dat")
    parser.add_argument("--script-out", default="tranpy.gnu")
    parser.add_argument("--png-out", default="tranpy.png")
    args = parser.parse_args()

    if args.domain in ("time", "0"):
        x, inferred_fs = read_time_data(args.filename, args.nf, args.nt)
        fs = choose_sample_rate(args.fs, inferred_fs, "time")
        input_power = np.sum(x*x)/fs
        wave = tw_freq(x, args.nf, args.nt, fs, q=args.q, window_choice=args.window)
    else:
        dataf, inferred_fs = read_freq_data(args.filename, args.nf, args.nt)
        fs = choose_sample_rate(args.fs, inferred_fs, "frequency")
        input_power = 2*np.sum(np.abs(dataf[1:args.nf*args.nt//2])**2)/(args.nf*args.nt/fs)
        wave = fw_freq(dataf, args.nf, args.nt, fs, q=args.q, window_choice=args.window)

    total_power = np.sum(wave*wave)
    print(f"Sample rate {fs:e} Hz")
    print(f"Total input power {input_power:e}")
    print(f"Total power {total_power:f}")
    print(f"Parseval fractional error {(total_power-input_power)/input_power:e}")

    write_gnuplot_data(args.data_out, wave, args.nf, args.nt, fs)
    write_gnuplot_script(args.script_out, args.data_out, args.png_out, args.nf, args.nt, fs, rounded_color_scale(wave))
    print(f"Wrote {args.data_out}")
    print(f"Wrote {args.script_out}")

def meyer_fd(w,DF):
    """function to compute the FD Meyer window function
    - takes angular frequency argument (single value)"""
    
    DOmega = 2*np.pi*DF
    
    # choose the wavelet morphological parameters -> 2A+B = DOmega
    #A,B,d = DOmega/4,DOmega/2,4
    
    # NEW PARAMETER CHOICE - June 2025
    A,B,d = 0,DOmega,6

    if abs(w) < A:
        phi = 1/np.sqrt(DOmega)
        
    elif A <= abs(w) and abs(w) <= A+B:
        
        arg = (abs(w)-A)/B
        
        # normalized incomplete Beta function
        nu = beta_inc_integer(d, arg)

        
        phi = np.cos(np.pi*nu/2)/np.sqrt(DOmega)
        
    else:
        phi = 0
        
    return phi

def beta_inc_integer(d, x):
    """Regularized incomplete beta I_x(d,d), for positive integer d."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return sum(
        math.comb(2*d-1, j) * x**j * (1.0-x)**(2*d-1-j)
        for j in range(d, 2*d)
    )

def wilson_fd(fn,DF,nu):
    """function to compute the 'Wilson' window (modified gaussians) in the frequency domain
    * fn: list of frequencies
    * DF: wavelet frequency pixel span
    * nu: gaussian width shape parameter (0.5 is TF symmetric)"""

    # number of terms in nm sum; n = (-N,N), m = (-M,M)
    M = 20
    N = 20
    Kmax = 40

    # index lattice
    pairs = [(m, n) for m in range(-M, M + 1)
                    for n in range(-N, N + 1)]

    P = len(pairs)
    center_index = pairs.index((0, 0))
    
    # compute prefactor
    A, B, t_min, s_min, t_max, s_max = frame_bounds(nu)
    
    A_nu = A
    B_nu = B
    
    alpha = 2.0 / (A_nu + B_nu)

    b = np.zeros(P, dtype=complex)
    b[center_index] = 1.0

    a = np.zeros(P, dtype=complex)

    c_k = 1.0
    
    m_arr = np.array([p[0] for p in pairs], dtype=int)
    n_arr = np.array([p[1] for p in pairs], dtype=int)
    
    m = m_arr[:, None]
    n = n_arr[:, None]
    mp = m_arr[None, :]
    np_ = n_arr[None, :]
    
    Omega = np.exp(
        1j * np.pi * (mp - m) * (n + np_) / 2
        - np.pi * nu * (n - np_)**2 / 2
        - np.pi * (m - mp)**2 / (8 * nu)
    )

    for k in range(Kmax + 1):
        if k > 0:
            c_k *= (2 * k - 1) / (2 * k)

        a += c_k * b

        # Equivalent to applying [I - 2P/(A+B)]
        b = b - alpha * (Omega @ b)

    prefactor = 2.0*np.sqrt(1.0 / (A_nu + B_nu))
    
    fn = np.asarray(fn)/DF
    out = np.zeros_like(fn, dtype=complex)

    for coeff, m, n in zip(a, m_arr, n_arr):
        out += coeff * g_mn_x(fn, m, n, nu)
        # out += coeff * g_mn_hat(fn, m, n, nu)

    return prefactor * out

def frame_bounds(nu, Nt=100, Ns=100, L=20):
    ts = np.linspace(0, 1, Nt, endpoint=False)
    ss = np.linspace(0, 1, Ns, endpoint=False)

    A = np.inf
    B = -np.inf
    
    t_min = s_min = None
    t_max = s_max = None

    for t in ts:
        Z0 = np.array([zak_g(t, s, nu, L=L) for s in ss])
        Z1 = np.array([zak_g(t, s + 0.5, nu, L=L) for s in ss])

        F = np.abs(Z0)**2 + np.abs(Z1)**2

        j_min = np.argmin(F)
        j_max = np.argmax(F)

        if F[j_min] < A:
            A = F[j_min]
            t_min = t
            s_min = ss[j_min]

        if F[j_max] > B:
            B = F[j_max]
            t_max = t
            s_max = ss[j_max]

    return A, B, t_min, s_min, t_max, s_max

def g_nu(x, nu):
    return (2 * nu)**0.25 * np.exp(-np.pi * nu * x**2)

def g_mn_x(x, m, n, nu):
    return np.exp(1j * np.pi * m * x) * g_nu(x - n, nu)

def g_mn_hat(y, m, n, nu):
    sign = 1.0 if (m * n) % 2 == 0 else -1.0
    return sign * np.exp(2j * np.pi * y * n) * g_nu(y + m / 2, 1 / nu)
    
def zak_g(t, s, nu, L=20):
    z = 0.0j
    for k in range(-L, L + 1):
        z += g_nu(t + k, nu) * np.exp(2j * np.pi * k * s)
    return z

if __name__ == "__main__":
    main()
