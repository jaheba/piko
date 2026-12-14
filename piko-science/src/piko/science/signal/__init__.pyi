from collections.abc import Callable
from typing import Literal, overload

from piko.np import _ArrayInput, _Like, ndarray
from piko.science.signal import windows as windows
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

type _Bound = float | ndarray | None
type _Condition = _Bound | tuple[_Bound, _Bound] | list[_Bound]
type _Prominence = tuple[ndarray, ndarray, ndarray]

def find_peaks(
    x: _Like,
    height: _Condition = ...,
    threshold: _Condition = ...,
    distance: float | None = ...,
    prominence: _Condition = ...,
    width: _Condition = ...,
    wlen: int | None = ...,
    rel_height: float = ...,
    plateau_size: _Condition = ...,
) -> tuple[ndarray, dict[str, ndarray]]: ...
def peak_prominences(
    x: _Like, peaks: _Like, wlen: int | None = ...
) -> _Prominence: ...
def peak_widths(
    x: _Like,
    peaks: _Like,
    rel_height: float = ...,
    prominence_data: _Prominence | None = ...,
    wlen: int | None = ...,
) -> tuple[ndarray, ndarray, ndarray, ndarray]: ...
def detrend(
    data: _Like,
    axis: int = ...,
    type: Literal["linear", "constant", "l", "c"] = ...,
    bp: _Like = ...,
    overwrite_data: bool = ...,
) -> ndarray: ...
def savgol_coeffs(
    window_length: int,
    polyorder: int,
    deriv: int = ...,
    delta: float = ...,
    pos: float | None = ...,
    use: Literal["conv", "dot"] = ...,
    *,
    xp: None = ...,
    device: None = ...,
) -> ndarray: ...
def savgol_filter(
    x: _Like,
    window_length: int,
    polyorder: int,
    deriv: int = ...,
    delta: float = ...,
    axis: int = ...,
    mode: Literal["interp", "wrap", "nearest", "constant", "mirror"] = ...,
    cval: float = ...,
) -> ndarray: ...

type _Mode = Literal["full", "valid", "same"]
type _Method = Literal["auto", "direct", "fft"]

def choose_conv_method(
    in1: _Like, in2: _Like, mode: _Mode = ..., measure: Literal[False] = ...
) -> Literal["direct", "fft"]: ...
def convolve(
    in1: _Like, in2: _Like, mode: _Mode = ..., method: _Method = ...
) -> ndarray: ...
def correlate(
    in1: _Like, in2: _Like, mode: _Mode = ..., method: _Method = ...
) -> ndarray: ...
def correlation_lags(
    in1_len: int, in2_len: int, mode: _Mode = ...
) -> ndarray: ...
def fftconvolve(
    in1: _Like,
    in2: _Like,
    mode: _Mode = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
) -> ndarray: ...
def oaconvolve(
    in1: _Like,
    in2: _Like,
    mode: _Mode = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
) -> ndarray: ...

type _Boundary = Literal["fill", "wrap", "symm"]

def convolve2d(
    in1: _Like,
    in2: _Like,
    mode: _Mode = ...,
    boundary: _Boundary = ...,
    fillvalue: complex = ...,
) -> ndarray: ...
def correlate2d(
    in1: _Like,
    in2: _Like,
    mode: _Mode = ...,
    boundary: _Boundary = ...,
    fillvalue: complex = ...,
) -> ndarray: ...

type _Spectrum = tuple[ndarray, ndarray]
type _Window = str | tuple | ndarray | list[float]
type _Trend = Literal["constant", "linear", False]

def hilbert(x: _Like, N: int | None = ..., axis: int = ...) -> ndarray: ...
def periodogram(
    x: _Like,
    fs: float = ...,
    window: _Window = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    return_onesided: bool = ...,
    scaling: str = ...,
    axis: int = ...,
) -> _Spectrum: ...
def welch(
    x: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    return_onesided: bool = ...,
    scaling: str = ...,
    axis: int = ...,
    average: str = ...,
) -> _Spectrum: ...
def csd(
    x: _Like,
    y: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    return_onesided: bool = ...,
    scaling: str = ...,
    axis: int = ...,
    average: str = ...,
) -> _Spectrum: ...
def coherence(
    x: _Like,
    y: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    axis: int = ...,
) -> _Spectrum: ...

type _Pad = Literal["even", "odd", "constant"] | None

def lfilter_zi(b: _Like, a: _Like) -> ndarray: ...
def sosfilt_zi(sos: _Like) -> ndarray: ...
@overload
def lfilter(
    b: _Like, a: _Like, x: _Like, axis: int = ..., zi: None = ...
) -> ndarray: ...
@overload
def lfilter(
    b: _Like, a: _Like, x: _Like, axis: int, zi: _ArrayInput
) -> tuple[ndarray, ndarray]: ...
@overload
def lfilter(
    b: _Like, a: _Like, x: _Like, axis: int = ..., *, zi: _ArrayInput
) -> tuple[ndarray, ndarray]: ...
@overload
def sosfilt(
    sos: _Like, x: _Like, axis: int = ..., zi: None = ...
) -> ndarray: ...
@overload
def sosfilt(
    sos: _Like, x: _Like, axis: int, zi: _ArrayInput
) -> tuple[ndarray, ndarray]: ...
@overload
def sosfilt(
    sos: _Like, x: _Like, axis: int = ..., *, zi: _ArrayInput
) -> tuple[ndarray, ndarray]: ...
def filtfilt(
    b: _Like,
    a: _Like,
    x: _Like,
    axis: int = ...,
    padtype: _Pad = ...,
    padlen: int | None = ...,
    method: Literal["pad"] = ...,
    irlen: None = ...,
) -> ndarray: ...
def sosfiltfilt(
    sos: _Like,
    x: _Like,
    axis: int = ...,
    padtype: _Pad = ...,
    padlen: int | None = ...,
) -> ndarray: ...

type _Coefficients = tuple[ndarray, ndarray]
type _Roots = tuple[ndarray, ndarray, float]
type _Band = Literal[
    "low",
    "lowpass",
    "high",
    "highpass",
    "band",
    "bandpass",
    "bandstop",
    "stop",
]

def buttap(N: int, *, xp: None = ..., device: None = ...) -> _Roots: ...
@overload
def butter(
    N: int,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def butter(
    N: int,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def butter(
    N: int,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def butter(
    N: int,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def butter(
    N: int,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
def freqz(
    b: _Like,
    a: _Like = ...,
    worN: _Like = ...,
    whole: bool = ...,
    plot: Callable[[ndarray, ndarray], object] | None = ...,
    fs: float = ...,
    include_nyquist: bool = ...,
) -> _Spectrum: ...
def freqz_zpk(
    z: _Like,
    p: _Like,
    k: complex,
    worN: _Like = ...,
    whole: bool = ...,
    fs: float = ...,
) -> _Spectrum: ...
def freqz_sos(
    sos: _Like, worN: _Like = ..., whole: bool = ..., fs: float = ...
) -> _Spectrum: ...

type _Padding = Literal[
    "constant", "edge", "reflect", "symmetric", "wrap", "line", "smooth"
]
type _ResamplePadding = (
    _Padding | Literal["mean", "maximum", "minimum", "median"]
)

def kaiser_atten(numtaps: int, width: float) -> float: ...
def kaiser_beta(a: float) -> float: ...
def kaiserord(ripple: float, width: float) -> tuple[int, float]: ...
def firwin(
    numtaps: int,
    cutoff: _Like,
    *,
    width: float | None = ...,
    window: str | tuple | float = ...,
    pass_zero: bool
    | Literal["lowpass", "highpass", "bandpass", "bandstop"] = ...,
    scale: bool = ...,
    fs: float | None = ...,
) -> ndarray: ...
def upfirdn(
    h: _Like,
    x: _Like,
    up: int = ...,
    down: int = ...,
    axis: int = ...,
    mode: _Padding = ...,
    cval: complex = ...,
) -> ndarray: ...
def resample_poly(
    x: _Like,
    up: int,
    down: int,
    axis: int = ...,
    window: _Window | float = ...,
    padtype: _ResamplePadding = ...,
    cval: complex | None = ...,
) -> ndarray: ...

type _FrequencyWindow = _Window | float | Callable[[ndarray], _Like] | None

@overload
def resample(
    x: _Like,
    num: int,
    t: None = ...,
    axis: int = ...,
    window: _FrequencyWindow = ...,
    domain: Literal["time", "freq"] = ...,
) -> ndarray: ...
@overload
def resample(
    x: _Like,
    num: int,
    t: _ArrayInput,
    axis: int = ...,
    window: _FrequencyWindow = ...,
    domain: Literal["time", "freq"] = ...,
) -> tuple[ndarray, ndarray]: ...
def check_COLA(
    window: _Window, nperseg: int, noverlap: int, tol: float = ...
) -> bool: ...
def check_NOLA(
    window: _Window, nperseg: int, noverlap: int, tol: float = ...
) -> bool: ...
def stft(
    x: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    return_onesided: bool = ...,
    boundary: str | None = ...,
    padded: bool = ...,
    axis: int = ...,
    scaling: str = ...,
) -> tuple[ndarray, ndarray, ndarray]: ...
def spectrogram(
    x: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    detrend: _Trend = ...,
    return_onesided: bool = ...,
    scaling: str = ...,
    axis: int = ...,
    mode: str = ...,
) -> tuple[ndarray, ndarray, ndarray]: ...
def istft(
    Zxx: _Like,
    fs: float = ...,
    window: _Window = ...,
    nperseg: int | None = ...,
    noverlap: int | None = ...,
    nfft: int | None = ...,
    input_onesided: bool = ...,
    boundary: bool = ...,
    time_axis: int = ...,
    freq_axis: int = ...,
    scaling: str = ...,
) -> _Spectrum: ...
def lp2lp_zpk(z: _Like, p: _Like, k: float, wo: float = ...) -> _Roots: ...
def lp2hp_zpk(z: _Like, p: _Like, k: float, wo: float = ...) -> _Roots: ...
def lp2bp_zpk(
    z: _Like, p: _Like, k: float, wo: float = ..., bw: float = ...
) -> _Roots: ...
def lp2bs_zpk(
    z: _Like, p: _Like, k: float, wo: float = ..., bw: float = ...
) -> _Roots: ...
def bilinear_zpk(z: _Like, p: _Like, k: float, fs: float) -> _Roots: ...
def zpk2tf(z: _Like, p: _Like, k: complex) -> _Coefficients: ...
def zpk2sos(
    z: _Like,
    p: _Like,
    k: float,
    pairing: Literal["nearest", "minimal", "keep_odd"] | None = ...,
    *,
    analog: bool = ...,
) -> ndarray: ...
def sos2tf(sos: _Like) -> _Coefficients: ...
def sos2zpk(sos: _Like) -> _Roots: ...
def cheb1ap(
    N: int, rp: float, *, xp: None = ..., device: None = ...
) -> _Roots: ...
def cheb2ap(
    N: int, rs: float, *, xp: None = ..., device: None = ...
) -> _Roots: ...
@overload
def cheby1(
    N: int,
    rp: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def cheby1(
    N: int,
    rp: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def cheby1(
    N: int,
    rp: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def cheby1(
    N: int,
    rp: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def cheby1(
    N: int,
    rp: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def cheby2(
    N: int,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def cheby2(
    N: int,
    rs: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def cheby2(
    N: int,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def cheby2(
    N: int,
    rs: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def cheby2(
    N: int,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def iirfilter(
    N: int,
    Wn: _Like,
    rp: float | None = ...,
    rs: float | None = ...,
    btype: _Band = ...,
    analog: bool = ...,
    ftype: str = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def iirfilter(
    N: int,
    Wn: _Like,
    rp: float | None,
    rs: float | None,
    btype: _Band,
    analog: bool,
    ftype: str,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def iirfilter(
    N: int,
    Wn: _Like,
    rp: float | None = ...,
    rs: float | None = ...,
    btype: _Band = ...,
    analog: bool = ...,
    ftype: str = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def iirfilter(
    N: int,
    Wn: _Like,
    rp: float | None,
    rs: float | None,
    btype: _Band,
    analog: bool,
    ftype: str,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def iirfilter(
    N: int,
    Wn: _Like,
    rp: float | None = ...,
    rs: float | None = ...,
    btype: _Band = ...,
    analog: bool = ...,
    ftype: str = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
def ellipap(
    N: int, rp: float, rs: float, *, xp: None = ..., device: None = ...
) -> _Roots: ...
@overload
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: _Like,
    btype: _Band,
    analog: bool,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def ellip(
    N: int,
    rp: float,
    rs: float,
    Wn: _Like,
    btype: _Band = ...,
    analog: bool = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
def buttord(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    fs: float | None = ...,
) -> tuple[int, float | ndarray]: ...
def cheb1ord(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    fs: float | None = ...,
) -> tuple[int, float | ndarray]: ...
def cheb2ord(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    fs: float | None = ...,
) -> tuple[int, float | ndarray]: ...
def ellipord(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    fs: float | None = ...,
) -> tuple[int, float | ndarray]: ...
@overload
def iirdesign(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    ftype: str = ...,
    output: Literal["ba"] = ...,
    fs: float | None = ...,
) -> _Coefficients: ...
@overload
def iirdesign(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool,
    ftype: str,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def iirdesign(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    ftype: str = ...,
    *,
    output: Literal["sos"],
    fs: float | None = ...,
) -> ndarray: ...
@overload
def iirdesign(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool,
    ftype: str,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
@overload
def iirdesign(
    wp: _Like,
    ws: _Like,
    gpass: float,
    gstop: float,
    analog: bool = ...,
    ftype: str = ...,
    *,
    output: Literal["zpk"],
    fs: float | None = ...,
) -> _Roots: ...
def iirnotch(
    w0: float, Q: float, fs: float = ..., *, xp: None = ..., device: None = ...
) -> _Coefficients: ...
def iirpeak(
    w0: float, Q: float, fs: float = ..., *, xp: None = ..., device: None = ...
) -> _Coefficients: ...
def iircomb(
    w0: float,
    Q: float,
    ftype: Literal["notch", "peak"] = ...,
    fs: float = ...,
    *,
    pass_zero: bool = ...,
    xp: None = ...,
    device: None = ...,
) -> _Coefficients: ...

class BadCoefficients(UserWarning): ...

def normalize(b: _Like, a: _Like) -> _Coefficients: ...
def tf2zpk(b: _Like, a: _Like) -> tuple[ndarray, ndarray, complex]: ...
def tf2sos(
    b: _Like,
    a: _Like,
    pairing: Literal["nearest", "minimal", "keep_odd"] | None = ...,
    *,
    analog: bool = ...,
) -> ndarray: ...
def findfreqs(
    num: _Like, den: _Like, N: int, kind: Literal["ba", "zp"] = ...
) -> ndarray: ...
def freqs(
    b: _Like,
    a: _Like,
    worN: _Like = ...,
    plot: Callable[[ndarray, ndarray], object] | None = ...,
) -> _Spectrum: ...
def freqs_zpk(
    z: _Like, p: _Like, k: complex, worN: _Like = ...
) -> _Spectrum: ...
def group_delay(
    system: tuple[_Like, _Like],
    w: _Like = ...,
    whole: bool = ...,
    fs: float = ...,
) -> _Spectrum: ...

class CZT:
    n: int
    m: int
    a: complex
    w: complex
    def __init__(
        self,
        n: int,
        m: int | None = ...,
        w: complex | None = ...,
        a: complex = ...,
    ) -> None: ...
    def __call__(self, x: _Like, *, axis: int = ...) -> ndarray: ...
    def points(self) -> ndarray: ...

class ZoomFFT(CZT):
    fs: float
    f1: float
    f2: float
    def __init__(
        self,
        n: int,
        fn: _Like,
        m: int | None = ...,
        *,
        fs: float = ...,
        endpoint: bool = ...,
    ) -> None: ...

def czt_points(
    m: int, w: complex | None = ..., a: complex = ...
) -> ndarray: ...
def czt(
    x: _Like,
    m: int | None = ...,
    w: complex | None = ...,
    a: complex = ...,
    *,
    axis: int = ...,
) -> ndarray: ...
def zoom_fft(
    x: _Like,
    fn: _Like,
    m: int | None = ...,
    *,
    fs: float = ...,
    endpoint: bool = ...,
    axis: int = ...,
) -> ndarray: ...
