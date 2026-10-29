"""Frequency extraction from time signals (path A).

Method (one function per step):
    1. remove the mean (equilibrium offset q_eq)
    2. Hann window: limits spectral leakage (Harris 1978)
    3. zero-padding x pad: finer frequency grid (does NOT improve the resolution 1/T)
    4. peak detection (prominence in dB), then parabolic interpolation in dB (Smith, SASP)

Accuracy on synthetic signals (T = 20 s, fs = 1 kHz): ~1e-6 Hz on f, ~1e-6 on the amplitude.
Resolution: two peaks closer than ~3/T merge (Hann main lobe = +-2 bins).
On a damped signal, the peak is at the DAMPED frequency f_d = f_n sqrt(1 - zeta^2).

Typical use:
    t, q, qd, theta = free_vibration(q_eq, p, qd0=hammer_velocity(q_eq, p, [0, -1]))
    f_fft = response_frequencies(t, q)        # compare with modal_analysis(q_eq, p)[0]
"""
import numpy as np
from scipy.signal import find_peaks


def amplitude_spectrum(x, fs, pad=8):
    """One-sided amplitude spectrum of a real signal (mean removed, Hann window, zero-padding).
    A pure sine of amplitude A gives a peak of height ~A (same unit as x).
    Returns freqs [Hz] and amp."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    N = len(x)
    w = np.hanning(N)
    X = np.fft.rfft(x * w, n=pad * N)
    freqs = np.fft.rfftfreq(pad * N, d=1.0 / fs)
    amp = 2.0 * np.abs(X) / w.sum()               # 2: one-sided spectrum; sum(w): window gain
    return freqs, amp


def refine_peak(freqs, amp, k):
    """Parabolic interpolation in dB through the 3 points around the discrete maximum k.
    Returns f_peak [Hz] and A_peak (linear)."""
    a, b, c = 20 * np.log10(amp[k - 1:k + 2])
    p = 0.5 * (a - c) / (a - 2 * b + c)           # vertex offset in bins, in [-1/2, 1/2]
    f_peak = freqs[k] + p * (freqs[1] - freqs[0])
    A_peak = 10 ** ((b - 0.25 * (a - c) * p) / 20)
    return f_peak, A_peak


def peak_frequencies(freqs, amp, n_peaks=2, fmin=0.5, prominence_db=20.0):
    """The n_peaks highest peaks above fmin, refined by parabolic interpolation.
    prominence_db rejects the side lobes of the window (Hann: -31 dB); lower it (e.g. 3 dB)
    to separate two close peaks. Returns f (ascending) and A."""
    db = 20 * np.log10(amp + 1e-300)
    idx, _ = find_peaks(db, prominence=prominence_db)
    idx = idx[freqs[idx] >= fmin]
    idx = idx[np.argsort(amp[idx])[::-1][:n_peaks]]
    idx = np.sort(idx)
    refined = [refine_peak(freqs, amp, k) for k in idx]
    f = np.array([r[0] for r in refined])
    A = np.array([r[1] for r in refined])
    return f, A


def response_frequencies(t, q, n_modes=2, pad=8):
    """Natural frequencies from a free response q (2, N): the spectra of q1 and q2 are each
    normalised by their maximum and summed, so that a mode with a node on one joint is still
    detected (Abdelraheim et al. 2026, p. 5). Returns f [Hz] (ascending)."""
    fs = 1.0 / (t[1] - t[0])
    freqs, a1 = amplitude_spectrum(q[0], fs, pad)
    _, a2 = amplitude_spectrum(q[1], fs, pad)
    combined = a1 / a1.max() + a2 / a2.max()
    f, _ = peak_frequencies(freqs, combined, n_peaks=n_modes)
    return f

def frf_from_impulse(t, x, impulse, pad=8):
    """Receptance estimated from the free response x(t) to an impulse of magnitude I [N s]
    applied at t = 0 (path A FRF, 'measured' FRF of experimental modal analysis):
        F(w) = I  (Dirac),   H(w) = X(w) / I,   X(w) = int x(t) e^{-iwt} dt ~ dt * FFT(x)
    No window and no mean removal: x must be the displacement about equilibrium and must have
    decayed at the end of the record (otherwise leakage). Zero-padding x pad refines the grid.
    x: (N,) or (k, N) (e.g. TCP x and y: one column of the receptance matrix, for the impulse
    direction). Returns freqs [Hz] and H [m/N] (complex, last axis = frequency)."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    dt = t[1] - t[0]
    N = x.shape[-1]
    X = np.fft.rfft(x, n=pad * N, axis=-1) * dt
    freqs = np.fft.rfftfreq(pad * N, d=dt)
    return freqs, X / float(impulse)
