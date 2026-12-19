"""Pure-NumPy IIR/FIR digital filters (Butterworth, Bessel-4, Kaiser Sinc FIR).

Exact bilinear-transform SOS filter design + stateful Direct Form II Transposed
filtering and C-vectorized overlap-save FIR filtering — zero SciPy dependency.
"""

from __future__ import annotations

import math
import numpy as np


# Exact 4th-order Bessel analog prototype poles (phase-normalized, matches scipy.signal.bessel(..., norm='phase'))
_BESSEL4_POLES = (
    complex(-2.103789397179627, 2.657418041856753),
    complex(-2.103789397179627, -2.657418041856753),
    complex(-2.896210602820373, 0.867234128934504),
    complex(-2.896210602820373, -0.867234128934504),
)


def _zpk_to_sos_sections(zeros: list[complex], poles: list[complex], gain: float) -> np.ndarray:
    """Convert conjugate-paired digital (z, p, k) to standard (n_sec, 6) SOS matrix."""
    # Group conjugate pairs (sorted by |Im(p)| descending for numerical stability)
    remaining_p = list(poles)
    p_pairs: list[tuple[complex, ...]] = []
    while remaining_p:
        p = remaining_p.pop(0)
        if abs(p.imag) > 1e-10:
            # Find conjugate partner
            best_i = min(range(len(remaining_p)), key=lambda i: abs(remaining_p[i] - p.conjugate()))
            p2 = remaining_p.pop(best_i)
            p_pairs.append((p, p2))
        else:
            p_pairs.append((p,))

    # Combine lone real poles into pairs
    reals = [pp[0] for pp in p_pairs if len(pp) == 1]
    complex_pairs = [pp for pp in p_pairs if len(pp) == 2]
    while len(reals) >= 2:
        complex_pairs.append((reals.pop(0), reals.pop(0)))
    if reals:
        complex_pairs.append((reals[0],))

    n_sec = len(complex_pairs)
    remaining_z = list(zeros)
    sos = np.zeros((n_sec, 6), dtype=np.float64)

    for idx, pp in enumerate(complex_pairs):
        if len(pp) == 2:
            a = np.real(np.poly([pp[0], pp[1]]))
            if len(remaining_z) >= 2:
                z1 = remaining_z.pop(0)
                z2 = remaining_z.pop(0)
                b = np.real(np.poly([z1, z2]))
            elif len(remaining_z) == 1:
                z1 = remaining_z.pop(0)
                b = np.array([1.0, -z1.real, 0.0], dtype=np.float64)
            else:
                b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            a = np.array([1.0, -pp[0].real, 0.0], dtype=np.float64)
            if remaining_z:
                z1 = remaining_z.pop(0)
                b = np.array([1.0, -z1.real, 0.0], dtype=np.float64)
            else:
                b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sos[idx, :3] = b
        sos[idx, 3:] = a

    sos[0, :3] *= gain
    return sos


def _analog_to_digital_sos(
    analog_zeros: list[complex],
    analog_poles: list[complex],
    analog_gain: float,
    fs: float = 2.0,
) -> np.ndarray:
    """Bilinear transform from s-domain (z, p, k) to z-domain SOS."""
    fs2 = 2.0 * fs
    z_dig = [(fs2 + z) / (fs2 - z) for z in analog_zeros]
    p_dig = [(fs2 + p) / (fs2 - p) for p in analog_poles]
    # Add zeros at Nyquist (-1) for degree difference
    degree = len(analog_poles) - len(analog_zeros)
    z_dig.extend([-1.0 + 0j] * degree)

    num_prod = np.prod([fs2 - z for z in analog_zeros]) if analog_zeros else 1.0
    den_prod = np.prod([fs2 - p for p in analog_poles]) if analog_poles else 1.0
    k_dig = float(np.real(analog_gain * num_prod / den_prod))
    return _zpk_to_sos_sections(z_dig, p_dig, k_dig)


def butter_sos(order: int, wn: float, btype: str = "lowpass") -> np.ndarray:
    """Design N-th order digital Butterworth filter in SOS form (wn in (0, 1))."""
    wn = max(1e-5, min(0.999, float(wn)))
    fs = 2.0
    warped = 2.0 * fs * math.tan(math.pi * wn / fs)

    # Unit Butterworth analog poles
    proto_p = [
        complex(
            -math.sin(math.pi * (2 * k + 1) / (2 * order)),
            math.cos(math.pi * (2 * k + 1) / (2 * order)),
        )
        for k in range(order)
    ]

    if btype == "lowpass":
        s_z: list[complex] = []
        s_p = [warped * p for p in proto_p]
        s_k = warped ** order
    elif btype == "highpass":
        s_z = [0.0 + 0j] * order
        s_p = [warped / p for p in proto_p]
        s_k = float(np.real(np.prod([-1.0 / p for p in proto_p])))
    else:
        raise ValueError(f"Unsupported btype: {btype}")

    return _analog_to_digital_sos(s_z, s_p, s_k, fs=fs)


def bessel4_lowpass_sos(wn: float) -> np.ndarray:
    """Design 4th-order phase-normalized Bessel low-pass filter in SOS form."""
    wn = max(1e-5, min(0.999, float(wn)))
    fs = 2.0
    warped = 2.0 * fs * math.tan(math.pi * wn / fs)
    # Normalize prototype gain at DC (s = 0)
    proto_dc = float(np.real(np.prod([-p for p in _BESSEL4_POLES])))
    s_p = [warped * p for p in _BESSEL4_POLES]
    s_k = proto_dc * (warped ** 4)
    return _analog_to_digital_sos([], s_p, s_k, fs=fs)


def firwin_lowpass(numtaps: int, cutoff: float, beta: float = 6.5) -> np.ndarray:
    """Design Kaiser-windowed sinc low-pass FIR filter (cutoff in (0, 1))."""
    cutoff = max(1e-4, min(0.999, float(cutoff)))
    m = np.arange(numtaps, dtype=np.float64) - 0.5 * (numtaps - 1)
    h = cutoff * np.sinc(cutoff * m) * np.kaiser(numtaps, beta)
    h /= np.sum(h)
    return h.astype(np.float32)


def fir_filter_stateful(taps: np.ndarray, x: np.ndarray, zi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stateful C-vectorized FIR filtering using np.convolve (zero boundary clicks)."""
    if x.size == 0:
        return x, zi
    buf = np.concatenate((zi, x))
    y = np.convolve(buf, taps, mode="valid").astype(np.float32, copy=False)
    new_zi = buf[-(taps.size - 1) :].copy()
    return y, new_zi


def sos_filter_stateful(sos: np.ndarray, x: np.ndarray, zi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stateful Direct Form II Transposed SOS IIR filter (matches scipy.signal.sosfilt)."""
    n = x.size
    if n == 0:
        return x.astype(np.float64, copy=False), zi

    cur = x.tolist()
    n_sec = sos.shape[0]
    new_zi = zi.copy()

    for s in range(n_sec):
        b0 = float(sos[s, 0])
        b1 = float(sos[s, 1])
        b2 = float(sos[s, 2])
        a1 = float(sos[s, 4])
        a2 = float(sos[s, 5])
        z0 = float(new_zi[s, 0])
        z1 = float(new_zi[s, 1])

        out = [0.0] * n
        for i, xi in enumerate(cur):
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            out[i] = yi

        new_zi[s, 0] = z0
        new_zi[s, 1] = z1
        cur = out

    return np.asarray(cur, dtype=np.float64), new_zi
