# Exceptions

All exceptions inherit from `TidySignalsError` for easy catching. Each exception carries structured attributes beyond the message string.

```python
from py_signals import (
    TidySignalsError,        # Base exception
    VintageIntegrityError,   # Look-ahead bias detected
    AlignmentError,          # Merge/alignment failure
    InsufficientDataError,   # Not enough data for analysis
    ConfigurationError,      # Invalid parameter/configuration
)
```

---

## TidySignalsError

::: py_signals.exceptions.TidySignalsError
    options:
      show_root_heading: true

---

## VintageIntegrityError

::: py_signals.exceptions.VintageIntegrityError
    options:
      show_root_heading: true
      members: true

---

## AlignmentError

::: py_signals.exceptions.AlignmentError
    options:
      show_root_heading: true
      members: true

---

## InsufficientDataError

::: py_signals.exceptions.InsufficientDataError
    options:
      show_root_heading: true
      members: true

---

## ConfigurationError

::: py_signals.exceptions.ConfigurationError
    options:
      show_root_heading: true
      members: true
