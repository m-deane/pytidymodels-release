"""
Spectral and frequency domain feature extraction steps.

Provides FFT coefficients, power spectral density, wavelet features,
and spectral entropy for time series data.
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Union, Callable
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepSpectral:
    """
    Extract frequency domain features using FFT and spectral analysis.

    Creates features from the frequency domain representation of time series,
    which can capture periodic patterns, dominant frequencies, and signal
    complexity that may not be visible in the time domain.

    Parameters
    ----------
    columns : selector, optional
        Columns to extract spectral features from. If None, uses all numeric.
    fft_coefficients : int, default=10
        Number of FFT magnitude coefficients to include as features.
        These capture the strength of different frequency components.
    include_phase : bool, default=False
        Whether to include FFT phase coefficients (in addition to magnitude).
    welch_psd : bool, default=True
        Whether to compute Welch power spectral density features.
    welch_nperseg : int, optional
        Segment length for Welch PSD. If None, uses len(data) // 4.
    spectral_entropy : bool, default=True
        Whether to compute spectral entropy (measure of frequency distribution).
    dominant_frequencies : int, default=3
        Number of dominant frequencies to extract (by power).
    band_powers : List[tuple], optional
        Frequency bands to compute power for, as list of (low, high) tuples.
        E.g., [(0, 0.1), (0.1, 0.5)] for low and mid frequency bands.
    skip : bool, default=False
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_spectral
    >>>
    >>> # Basic spectral features
    >>> rec = recipe(data, "target ~ .").step_spectral(
    ...     columns=['sensor_1', 'sensor_2'],
    ...     fft_coefficients=20,
    ...     spectral_entropy=True
    ... )
    >>>
    >>> # With custom frequency bands
    >>> rec = recipe(data, "target ~ .").step_spectral(
    ...     columns=['vibration'],
    ...     band_powers=[(0, 0.1), (0.1, 0.3), (0.3, 0.5)]
    ... )

    Notes
    -----
    FFT features are computed on the entire column, so the same spectral
    features are assigned to all rows. This is appropriate for:
    - Single time series analysis
    - Windowed/segmented time series (apply after windowing)
    - Panel data with separate series per group (use with step_group())

    For rolling spectral features, consider using rolling windows first.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    fft_coefficients: int = 10
    include_phase: bool = False
    welch_psd: bool = True
    welch_nperseg: Optional[int] = None
    spectral_entropy: bool = True
    dominant_frequencies: int = 3
    band_powers: Optional[List[tuple]] = None
    skip: bool = False
    id: Optional[str] = None

    def __post_init__(self):
        if self.fft_coefficients < 0:
            raise ValueError(f"fft_coefficients must be >= 0, got {self.fft_coefficients}")
        if self.dominant_frequencies < 0:
            raise ValueError(f"dominant_frequencies must be >= 0, got {self.dominant_frequencies}")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSpectral":
        """
        Prepare spectral feature extraction.

        Parameters
        ----------
        data : pd.DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        PreparedStepSpectral
            Prepared step ready to extract spectral features
        """
        if self.skip:
            return PreparedStepSpectral(
                columns=[],
                fft_coefficients=self.fft_coefficients,
                include_phase=self.include_phase,
                welch_psd=self.welch_psd,
                welch_nperseg=self.welch_nperseg,
                spectral_entropy=self.spectral_entropy,
                dominant_frequencies=self.dominant_frequencies,
                band_powers=self.band_powers,
            )

        # Resolve columns
        cols = resolve_step_columns(self.columns, data)

        # Filter to columns that exist and are numeric
        cols = [c for c in cols if c in data.columns and pd.api.types.is_numeric_dtype(data[c])]

        return PreparedStepSpectral(
            columns=cols,
            fft_coefficients=self.fft_coefficients,
            include_phase=self.include_phase,
            welch_psd=self.welch_psd,
            welch_nperseg=self.welch_nperseg or max(16, len(data) // 4),
            spectral_entropy=self.spectral_entropy,
            dominant_frequencies=self.dominant_frequencies,
            band_powers=self.band_powers,
        )


@dataclass
class PreparedStepSpectral:
    """
    Prepared spectral feature extraction step.

    Attributes
    ----------
    columns : List[str]
        Columns to extract features from
    fft_coefficients : int
        Number of FFT coefficients
    include_phase : bool
        Whether to include phase
    welch_psd : bool
        Whether to compute Welch PSD
    welch_nperseg : int
        Segment length for Welch
    spectral_entropy : bool
        Whether to compute spectral entropy
    dominant_frequencies : int
        Number of dominant frequencies
    band_powers : List[tuple], optional
        Frequency bands for band power
    """

    columns: List[str]
    fft_coefficients: int
    include_phase: bool
    welch_psd: bool
    welch_nperseg: int
    spectral_entropy: bool
    dominant_frequencies: int
    band_powers: Optional[List[tuple]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract spectral features from data.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform

        Returns
        -------
        pd.DataFrame
            Data with spectral features added
        """
        if not self.columns:
            return data.copy()

        try:
            from scipy import signal
            from scipy.fft import fft, fftfreq
        except ImportError:
            raise ImportError(
                "scipy is required for step_spectral. " "Install with: pip install scipy"
            )

        result = data.copy()
        spectral_cols = {}

        for col in self.columns:
            if col not in data.columns:
                continue

            series = data[col].dropna().values
            n = len(series)

            if n < 4:
                continue

            # FFT computation
            fft_vals = fft(series)
            fft_magnitude = np.abs(fft_vals[: n // 2])
            fft_phase = np.angle(fft_vals[: n // 2])
            freqs = fftfreq(n, d=1.0)[: n // 2]

            # FFT magnitude coefficients
            for i in range(min(self.fft_coefficients, len(fft_magnitude))):
                spectral_cols[f"{col}_fft_mag_{i}"] = fft_magnitude[i]

            # FFT phase coefficients (optional)
            if self.include_phase:
                for i in range(min(self.fft_coefficients, len(fft_phase))):
                    spectral_cols[f"{col}_fft_phase_{i}"] = fft_phase[i]

            # Welch Power Spectral Density
            if self.welch_psd:
                nperseg = min(self.welch_nperseg, n)
                if nperseg >= 4:
                    try:
                        welch_freqs, psd = signal.welch(series, nperseg=nperseg)

                        # Dominant frequencies by power
                        if self.dominant_frequencies > 0 and len(psd) > 0:
                            top_indices = np.argsort(psd)[-self.dominant_frequencies :][::-1]
                            for i, idx in enumerate(top_indices):
                                if idx < len(welch_freqs):
                                    spectral_cols[f"{col}_dom_freq_{i}"] = welch_freqs[idx]
                                    spectral_cols[f"{col}_dom_power_{i}"] = psd[idx]

                        # Band powers
                        if self.band_powers:
                            for band_idx, (low, high) in enumerate(self.band_powers):
                                mask = (welch_freqs >= low) & (welch_freqs < high)
                                if mask.any():
                                    band_power = np.sum(psd[mask])
                                    spectral_cols[f"{col}_band_power_{band_idx}"] = band_power
                    except Exception as e:
                        warnings.warn(f"PSD computation failed for column '{col}': {e}")

            # Spectral entropy
            if self.spectral_entropy and len(fft_magnitude) > 0:
                # Normalize to probability distribution
                psd_norm = fft_magnitude / (fft_magnitude.sum() + 1e-10)
                # Compute entropy
                entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
                spectral_cols[f"{col}_spectral_entropy"] = entropy

                # Normalized spectral entropy (0-1 scale)
                max_entropy = np.log2(len(psd_norm))
                if max_entropy > 0:
                    spectral_cols[f"{col}_spectral_entropy_norm"] = entropy / max_entropy

        # Add spectral features as constant columns (same value for all rows)
        for col_name, value in spectral_cols.items():
            result[col_name] = value

        return result


@dataclass
class StepWavelet:
    """
    Extract wavelet transform features.

    Uses continuous or discrete wavelet transform to decompose signals
    into time-frequency components.

    Parameters
    ----------
    columns : selector, optional
        Columns to extract wavelet features from.
    wavelet : str, default='db4'
        Wavelet family to use (e.g., 'db4', 'haar', 'sym5', 'coif3').
    level : int, default=4
        Decomposition level.
    features : List[str], default=['energy', 'entropy']
        Features to extract from wavelet coefficients:
        - 'energy': Sum of squared coefficients
        - 'entropy': Shannon entropy of coefficients
        - 'mean': Mean of coefficients
        - 'std': Standard deviation of coefficients
    skip : bool, default=False
        Skip this step.
    id : str, optional
        Unique identifier.

    Examples
    --------
    >>> rec = recipe(data, "target ~ .").step_wavelet(
    ...     columns=['signal'],
    ...     wavelet='db4',
    ...     level=5,
    ...     features=['energy', 'entropy', 'std']
    ... )
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    wavelet: str = "db4"
    level: int = 4
    features: List[str] = field(default_factory=lambda: ["energy", "entropy"])
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepWavelet":
        """Prepare wavelet feature extraction."""
        if self.skip:
            return PreparedStepWavelet(
                columns=[], wavelet=self.wavelet, level=self.level, features=self.features
            )

        cols = resolve_step_columns(self.columns, data)
        cols = [c for c in cols if c in data.columns and pd.api.types.is_numeric_dtype(data[c])]

        return PreparedStepWavelet(
            columns=cols, wavelet=self.wavelet, level=self.level, features=self.features
        )


@dataclass
class PreparedStepWavelet:
    """Prepared wavelet feature extraction step."""

    columns: List[str]
    wavelet: str
    level: int
    features: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract wavelet features."""
        if not self.columns:
            return data.copy()

        try:
            import pywt
        except ImportError:
            raise ImportError(
                "PyWavelets is required for step_wavelet. " "Install with: pip install PyWavelets"
            )

        result = data.copy()
        wavelet_cols = {}

        for col in self.columns:
            if col not in data.columns:
                continue

            series = data[col].dropna().values
            if len(series) < 2**self.level:
                continue

            try:
                # Discrete wavelet decomposition
                coeffs = pywt.wavedec(series, self.wavelet, level=self.level)

                # Extract features from each level
                for level_idx, coeff in enumerate(coeffs):
                    level_name = (
                        f"a{self.level}" if level_idx == 0 else f"d{self.level - level_idx + 1}"
                    )

                    if "energy" in self.features:
                        energy = np.sum(coeff**2)
                        wavelet_cols[f"{col}_wavelet_{level_name}_energy"] = energy

                    if "entropy" in self.features:
                        coeff_norm = np.abs(coeff) / (np.sum(np.abs(coeff)) + 1e-10)
                        entropy = -np.sum(coeff_norm * np.log2(coeff_norm + 1e-10))
                        wavelet_cols[f"{col}_wavelet_{level_name}_entropy"] = entropy

                    if "mean" in self.features:
                        wavelet_cols[f"{col}_wavelet_{level_name}_mean"] = np.mean(coeff)

                    if "std" in self.features:
                        wavelet_cols[f"{col}_wavelet_{level_name}_std"] = np.std(coeff)

            except Exception as e:
                warnings.warn(f"Wavelet decomposition failed for column '{col}': {e}")
                continue

        for col_name, value in wavelet_cols.items():
            result[col_name] = value

        return result
