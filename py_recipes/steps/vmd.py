"""
Variational Mode Decomposition (VMD) step for multi-scale time series features.

Implements VMD natively using the ADMM algorithm in the frequency domain.
Decomposes time series columns into band-limited intrinsic mode functions (IMFs).
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Tuple
import pandas as pd
import numpy as np


def _vmd_decompose(
    signal: np.ndarray,
    K: int = 3,
    alpha: float = 2000.0,
    tau: float = 0.0,
    tol: float = 1e-7,
    max_iter: int = 500,
    init: int = 1,
    omega_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Variational Mode Decomposition via ADMM in the frequency domain.

    Parameters
    ----------
    signal : 1D array
        Input signal to decompose.
    K : int
        Number of modes to extract.
    alpha : float
        Bandwidth constraint penalty (higher = narrower bandwidth per mode).
    tau : float
        Noise tolerance for dual variable update (0 = exact, >0 = noisy).
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum ADMM iterations.
    init : int
        Initialization of center frequencies:
        0 = all zeros, 1 = uniform spacing, 2 = random.
    omega_init : array or None
        If provided, use these as initial center frequencies (overrides init).

    Returns
    -------
    u : ndarray of shape (K, T)
        Decomposed modes (time domain).
    omega : ndarray of shape (K,)
        Final center frequencies for each mode.
    """
    T = len(signal)
    # Mirror-extend the signal to reduce boundary effects
    f_mirror = np.concatenate([signal[: T // 2][::-1], signal, signal[T // 2 :][::-1]])
    T_ext = len(f_mirror)

    # Frequency discretization
    freqs = np.arange(T_ext) / T_ext - 0.5

    # FFT of mirrored signal (shifted so DC is at center)
    f_hat = np.fft.fftshift(np.fft.fft(f_mirror))

    # Initialize center frequencies
    if omega_init is not None:
        omega = omega_init.copy()
    elif init == 0:
        omega = np.zeros(K)
    elif init == 1:
        omega = np.linspace(0, 0.5, K, endpoint=False)
    else:  # init == 2
        rng = np.random.default_rng(42)
        omega = np.sort(rng.random(K) * 0.5)

    # Initialize mode spectra and dual variable
    u_hat = np.zeros((K, T_ext), dtype=complex)
    u_hat_old = np.zeros((K, T_ext), dtype=complex)
    lambda_hat = np.zeros(T_ext, dtype=complex)

    # Main ADMM loop
    for iteration in range(max_iter):
        u_hat_old[:] = u_hat

        # Update each mode
        for k in range(K):
            # Sum of all other modes
            sum_other = np.sum(u_hat, axis=0) - u_hat[k]

            # Wiener filter update in frequency domain
            numerator = f_hat - sum_other + lambda_hat / 2.0
            denominator = 1.0 + alpha * (freqs - omega[k]) ** 2
            u_hat[k] = numerator / denominator

        # Update center frequencies as center of gravity of mode's power spectrum
        for k in range(K):
            power = np.abs(u_hat[k]) ** 2
            # Only use positive frequencies for center of gravity
            # (signal is real so spectrum is symmetric)
            positive_mask = freqs > 0
            power_pos = power[positive_mask]
            freqs_pos = freqs[positive_mask]
            total_power = np.sum(power_pos)
            if total_power > 0:
                omega[k] = np.sum(freqs_pos * power_pos) / total_power
            # else keep previous omega[k]

        # Update dual variable
        residual = f_hat - np.sum(u_hat, axis=0)
        lambda_hat += tau * residual

        # Check convergence
        eps = np.sum(np.abs(u_hat - u_hat_old) ** 2) / (T_ext + 1e-16)
        if eps < tol:
            break

    # Reconstruct modes in time domain (extract the original-length portion)
    u = np.zeros((K, T))
    for k in range(K):
        mode_full = np.real(np.fft.ifft(np.fft.ifftshift(u_hat[k])))
        # Extract the central portion matching original signal length
        u[k] = mode_full[T // 2 : T // 2 + T]

    return u, omega


@dataclass
class StepVMD:
    """Variational Mode Decomposition for multi-scale time series features.

    Decomposes each selected time series column into K intrinsic mode
    functions (IMFs), each capturing a distinct frequency band. VMD is
    more stable than EMD (no mode mixing) and allows precise control
    of the decomposition.

    Parameters
    ----------
    columns : list of str or selector
        Time series columns to decompose.
    K : int, default=3
        Number of modes (IMFs) to extract per column.
    alpha : float, default=2000
        Bandwidth constraint penalty. Higher = narrower bandwidth per mode.
    tau : float, default=0
        Noise tolerance (0 = no noise, positive = soft thresholding).
    tol : float, default=1e-7
        Convergence tolerance for ADMM optimization.
    max_iter : int, default=500
        Maximum ADMM iterations.
    init : int, default=1
        Initialization: 0 = all omegas 0, 1 = uniform, 2 = random.
    drop_original : bool, default=False
        Whether to drop original columns after decomposition.
    prefix : str, optional
        Prefix for new column names. Default uses original column name.
    skip : bool, default=False
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier for this step.
    """

    columns: Union[None, str, List[str], Callable] = None
    K: int = 3
    alpha: float = 2000.0
    tau: float = 0.0
    tol: float = 1e-7
    max_iter: int = 500
    init: int = 1
    drop_original: bool = False
    prefix: Optional[str] = None
    skip: bool = False
    id: Optional[str] = None
    # M-R2: fast_bake=True skips the full ADMM re-run and uses a one-shot
    # frequency-domain projection onto training-derived centre frequencies.
    # Much faster for inference but less accurate if the test distribution
    # diverges significantly from training. Default False preserves legacy
    # behaviour.
    fast_bake: bool = False

    # Prepared state (stored after prep)
    _omega_per_column: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.K < 1:
            raise ValueError(f"K must be >= 1, got {self.K}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.init not in (0, 1, 2):
            raise ValueError(f"init must be 0, 1, or 2, got {self.init}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step: decompose training data, store center frequencies.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is training data.

        Returns
        -------
        self (new instance with prepared state)
        """
        if self.skip or not training:
            return self

        from py_recipes.selectors import resolve_selector, resolve_step_columns

        if self.columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — VMD decomposes a column into
            # band-limited modes; doing this to the target would leak it as
            # predictor features in the multivariate case.
            cols = [
                c
                for c in resolve_step_columns(None, data)
                if pd.api.types.is_numeric_dtype(data[c])
            ]
        elif callable(self.columns):
            cols = [
                c
                for c in resolve_step_columns(self.columns, data)
                if pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            cols = resolve_selector(self.columns, data)
            cols = [c for c in cols if pd.api.types.is_numeric_dtype(data[c])]

        if len(cols) == 0:
            raise ValueError("No numeric columns found for VMD decomposition")

        omega_per_column = {}
        for col in cols:
            signal = data[col].values.astype(float)
            # Replace NaN with 0 for decomposition
            signal_clean = np.where(np.isnan(signal), 0.0, signal)
            if len(signal_clean) < self.K * 2:
                raise ValueError(
                    f"Column '{col}' has {len(signal_clean)} observations, "
                    f"need at least {self.K * 2} for K={self.K} modes"
                )
            _, omega = _vmd_decompose(
                signal_clean,
                K=self.K,
                alpha=self.alpha,
                tau=self.tau,
                tol=self.tol,
                max_iter=self.max_iter,
                init=self.init,
            )
            omega_per_column[col] = omega

        prepared = replace(self)
        prepared._omega_per_column = omega_per_column
        prepared._resolved_columns = cols
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply VMD decomposition to data using stored center frequencies.

        .. note::
            **Bake cost is O(max_iter · K · T) per column per call** because
            we re-run the ADMM loop with stored centre frequencies only as a
            warm start (the mode spectra still have to be recomputed from
            scratch). For real-time inference or large test sets this can be
            slow. Use ``fast_bake=True`` to skip the ADMM re-run and use a
            one-shot frequency-domain projection instead; this is much faster
            but less accurate if the test distribution diverges significantly
            from training.

        Parameters
        ----------
        data : DataFrame
            Data to transform.

        Returns
        -------
        DataFrame
            Data with IMF columns added (and optionally original dropped).
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for col in self._resolved_columns:
            if col not in result.columns:
                continue

            signal = result[col].values.astype(float)
            signal_clean = np.where(np.isnan(signal), 0.0, signal)

            if len(signal_clean) < self.K * 2:
                # Too short for decomposition: fill with zeros
                for k in range(self.K):
                    prefix = self.prefix if self.prefix else col
                    col_name = f"{prefix}_imf_{k + 1}"
                    result[col_name] = 0.0
                continue

            # M-R2: if fast_bake, limit ADMM to a small number of iterations
            # (stored omega is still used as warm start) — trades accuracy
            # for speed by not running to convergence.
            bake_max_iter = 1 if self.fast_bake else self.max_iter

            # Re-run VMD with stored omega as initialization
            modes, _ = _vmd_decompose(
                signal_clean,
                K=self.K,
                alpha=self.alpha,
                tau=self.tau,
                tol=self.tol,
                max_iter=bake_max_iter,
                init=self.init,
                omega_init=self._omega_per_column.get(col),
            )

            for k in range(self.K):
                prefix = self.prefix if self.prefix else col
                col_name = f"{prefix}_imf_{k + 1}"
                result[col_name] = modes[k]

        if self.drop_original:
            cols_to_drop = [c for c in self._resolved_columns if c in result.columns]
            result = result.drop(columns=cols_to_drop)

        return result
