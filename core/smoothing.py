"""Exponential Moving Average (EMA) helper for temporal smoothing."""

from typing import Optional


class ExponentialMovingAverage:
    """Computes an exponential moving average over sequential values.

    Args:
        alpha: Smoothing factor between 0.0 and 1.0. Higher values react faster,
               while lower values produce smoother outputs.
    """

    def __init__(self, alpha: float = 0.4) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"Alpha must be in range (0.0, 1.0], got {alpha}")
        self.alpha: float = alpha
        self.current: Optional[float] = None

    def update(self, value: Optional[float]) -> Optional[float]:
        """Update the moving average with a new observation.

        If value is None (e.g., no face detected in frame), the EMA state
        is preserved without forcing a drop to 0, returning None to indicate
        no face detection at this moment.

        Args:
            value: Raw observation value or None if absent.

        Returns:
            Smoothed value or None if value is None.
        """
        if value is None:
            return None

        if self.current is None:
            self.current = float(value)
        else:
            self.current = self.alpha * float(value) + (1.0 - self.alpha) * self.current

        return self.current

    def reset(self) -> None:
        """Reset the internal accumulator state."""
        self.current = None
