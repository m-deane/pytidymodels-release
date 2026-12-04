"""Intermittent-demand helpers: Syntetos-Boylan ADI / CV^2 classification."""

from typing import Dict

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def adi_cv2_classify(y, adi_cutoff: float = ADI_CUTOFF, cv2_cutoff: float = CV2_CUTOFF) -> Dict:
    """Classify a demand series (Syntetos-Boylan-Croston scheme).

    ADI = n_periods / n_nonzero_periods (average demand interval);
    CV^2 = (std / mean)^2 of the NON-ZERO demand sizes (population std).
    ADI < 1.32 & CV2 < 0.49 -> smooth; ADI < 1.32 & CV2 >= 0.49 -> erratic;
    ADI >= 1.32 & CV2 < 0.49 -> intermittent; otherwise lumpy.

    Returns dict with keys adi, cv2, zero_share, category. An all-zero series
    has no demand: adi=inf, cv2=nan, category="no_demand".
    """
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    if y.size == 0:
        raise ValueError("adi_cv2_classify needs at least one non-missing observation")
    nz = y[y != 0]
    zero_share = float(np.mean(y == 0))
    if nz.size == 0:
        return {
            "adi": float("inf"),
            "cv2": float("nan"),
            "zero_share": zero_share,
            "category": "no_demand",
        }
    adi = y.size / nz.size
    cv2 = float((nz.std() / nz.mean()) ** 2)
    if adi < adi_cutoff:
        cat = "smooth" if cv2 < cv2_cutoff else "erratic"
    else:
        cat = "intermittent" if cv2 < cv2_cutoff else "lumpy"
    return {"adi": float(adi), "cv2": cv2, "zero_share": zero_share, "category": cat}
