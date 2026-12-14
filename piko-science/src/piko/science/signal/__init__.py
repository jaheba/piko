"""Peak detection and filtering for sampled signals."""

from piko.science.signal import windows as windows
from piko.science.signal._analog import (
    findfreqs,
    freqs,
    freqs_zpk,
    group_delay,
)
from piko.science.signal._conv_direct import convolve2d, correlate2d
from piko.science.signal._convolution import (
    choose_conv_method,
    convolve,
    correlate,
    correlation_lags,
    fftconvolve,
    oaconvolve,
)
from piko.science.signal._czt import (
    CZT,
    ZoomFFT,
    czt,
    czt_points,
    zoom_fft,
)
from piko.science.signal._design import (
    buttap,
    butter,
    cheb1ap,
    cheb2ap,
    cheby1,
    cheby2,
    ellip,
    iirfilter,
)
from piko.science.signal._ellip import (
    ellipap,
)
from piko.science.signal._filter import detrend, savgol_coeffs, savgol_filter
from piko.science.signal._fir import (
    firwin,
    kaiser_atten,
    kaiser_beta,
    kaiserord,
)
from piko.science.signal._iir import (
    filtfilt,
    lfilter,
    lfilter_zi,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
)
from piko.science.signal._order import (
    buttord,
    cheb1ord,
    cheb2ord,
    ellipord,
    iirdesign,
)
from piko.science.signal._peaks import (
    find_peaks,
    peak_prominences,
    peak_widths,
)
from piko.science.signal._polyphase import (
    resample_poly,
    upfirdn,
)
from piko.science.signal._resample import (
    resample,
)
from piko.science.signal._resonant import (
    iircomb,
    iirnotch,
    iirpeak,
)
from piko.science.signal._response import (
    freqz,
    freqz_sos,
    freqz_zpk,
)
from piko.science.signal._sections import (
    sos2tf,
    sos2zpk,
    zpk2sos,
    zpk2tf,
)
from piko.science.signal._spectral import (
    coherence,
    csd,
    hilbert,
    periodogram,
    welch,
)
from piko.science.signal._stft import (
    check_COLA,
    check_NOLA,
    istft,
    spectrogram,
    stft,
)
from piko.science.signal._transfer import (
    BadCoefficients,
    normalize,
    tf2sos,
    tf2zpk,
)
from piko.science.signal._zpk import (
    bilinear_zpk,
    lp2bp_zpk,
    lp2bs_zpk,
    lp2hp_zpk,
    lp2lp_zpk,
)
from piko.science.signal.windows import get_window as get_window

__all__ = [
    "CZT",
    "BadCoefficients",
    "ZoomFFT",
    "bilinear_zpk",
    "buttap",
    "butter",
    "buttord",
    "cheb1ap",
    "cheb1ord",
    "cheb2ap",
    "cheb2ord",
    "cheby1",
    "cheby2",
    "check_COLA",
    "check_NOLA",
    "choose_conv_method",
    "coherence",
    "convolve",
    "convolve2d",
    "correlate",
    "correlate2d",
    "correlation_lags",
    "csd",
    "czt",
    "czt_points",
    "detrend",
    "ellip",
    "ellipap",
    "ellipord",
    "fftconvolve",
    "filtfilt",
    "find_peaks",
    "findfreqs",
    "firwin",
    "freqs",
    "freqs_zpk",
    "freqz",
    "freqz_sos",
    "freqz_zpk",
    "get_window",
    "group_delay",
    "hilbert",
    "iircomb",
    "iirdesign",
    "iirfilter",
    "iirnotch",
    "iirpeak",
    "istft",
    "kaiser_atten",
    "kaiser_beta",
    "kaiserord",
    "lfilter",
    "lfilter_zi",
    "lp2bp_zpk",
    "lp2bs_zpk",
    "lp2hp_zpk",
    "lp2lp_zpk",
    "normalize",
    "oaconvolve",
    "peak_prominences",
    "peak_widths",
    "periodogram",
    "resample",
    "resample_poly",
    "savgol_coeffs",
    "savgol_filter",
    "sos2tf",
    "sos2zpk",
    "sosfilt",
    "sosfilt_zi",
    "sosfiltfilt",
    "spectrogram",
    "stft",
    "tf2sos",
    "tf2zpk",
    "upfirdn",
    "welch",
    "windows",
    "zoom_fft",
    "zpk2sos",
    "zpk2tf",
]
