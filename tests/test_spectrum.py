""" Unit tests for n1/spectrum.py
Tests 1-6 use synthetic signals whose frequencies are known exactly;
test 7 is the path A <-> path B cross-validation on the N1 model
"""

import numpy as np
import pytest

from n1.params import ArmParams
from n1.modal import modal_analysis
from n1.simulate import free_vibration, hammer_velocity
from n1.spectrum import amplitude_spectrum, peak_frequencies, response_frequencies


FS = 1000.0
T = np.arange(0.0, 20.0, 1.0 / FS)        # 20 s -> resolution 1/T = 0.05 Hz


def make_arm(**changes):
    """ Reference arm: set A (UR16e, Hubert et al. 2025a), gravity and 16 kg payload """
    m1, lc1, I_A1 = 4.83, 0.377, 0.794
    base = dict(l1=0.4784, l2=0.480,
                m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
                m2=3.65, lc2=0.352, Ic2=0.037,
                k1=1e4, k2=1e4,
                m_P=16.0, g=9.81)
    base.update(changes)
    return ArmParams(**base)


def test_T1_single_sine_off_bin():
    """ A sine whose frequency is NOT on a bin: frequency and amplitude recovered """
    x = 0.3 * np.sin(2 * np.pi * 7.3456 * T + 0.4)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert abs(f[0] - 7.3456) < 1e-5
    assert A[0] == pytest.approx(0.3, rel=1e-4)


def test_T2_zero_padding_helps():
    """ Zero-padding x8 makes the interpolated peak much more accurate than no padding """
    x = 0.3 * np.sin(2 * np.pi * 7.3456 * T + 0.4)
    f1, _ = peak_frequencies(*amplitude_spectrum(x, FS, pad=1), n_peaks=1)
    f8, _ = peak_frequencies(*amplitude_spectrum(x, FS, pad=8), n_peaks=1)
    assert abs(f8[0] - 7.3456) < abs(f1[0] - 7.3456) / 10


def test_T3_two_modes_different_amplitudes():
    """ Two modes, the second 10x weaker (20 dB): both found, in ascending order """
    x = 1e-3 * np.cos(2 * np.pi * 4.60231 * T) + 1e-4 * np.cos(2 * np.pi * 11.60567 * T)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=2)
    assert f == pytest.approx([4.60231, 11.60567], abs=1e-5)
    assert A == pytest.approx([1e-3, 1e-4], rel=1e-4)


def test_T4_equilibrium_offset():
    """ Small vibration around a large offset (q_eq = 90 deg): the mean is removed """
    x = 1.5708 + 1e-4 * np.sin(2 * np.pi * 7.3456 * T)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert abs(f[0] - 7.3456) < 1e-5
    assert A[0] == pytest.approx(1e-4, rel=1e-3)


def test_T5_damped_signal():
    """ zeta = 2 %: the peak is at the DAMPED frequency f_d = f_n sqrt(1 - zeta^2) """
    fn, zeta = 4.6, 0.02
    fd = fn * np.sqrt(1 - zeta ** 2)
    x = np.exp(-zeta * 2 * np.pi * fn * T) * np.cos(2 * np.pi * fd * T)
    f, _ = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert f[0] == pytest.approx(fd, rel=1e-5)


def test_T6_resolution_limit():
    """ Two equal peaks: separated if 6/T apart, NOT correctly if only 1/T apart
    (Hann main lobe = +-2 bins). Physical limit, set by the duration T """
    for delta, resolved in ((0.3, True), (0.05, False)):
        x = np.cos(2 * np.pi * 10.0 * T) + np.cos(2 * np.pi * (10.0 + delta) * T)
        f, _ = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=2, prominence_db=3.0)
        error = np.max(np.abs(f - [10.0, 10.0 + delta])) if len(f) == 2 else np.inf
        if resolved:
            assert error < 1e-3
        else:
            assert error > 1e-2


def test_T7_cross_validation_path_A_path_B():
    """ Hammer blow on the non-linear model (path A) -> FFT frequencies equal the
    linearised modal frequencies (path B). Tolerance 1e-5: 10x the estimator error of T1-T5 """
    p = make_arm()
    q_eq = np.radians([0.0, 90.0])
    f_modal, _ = modal_analysis(q_eq, p)
    t, q, _, _ = free_vibration(q_eq, p, qd0=hammer_velocity(q_eq, p, [0.0, -1.0]), t_end=5.0)
    f_fft = response_frequencies(t, q)
    assert f_fft == pytest.approx(f_modal, rel=1e-5)