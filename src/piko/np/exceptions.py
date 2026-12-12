"""Array operation exceptions."""


class AxisError(IndexError, ValueError):
    """An axis falls outside the dimensions of an array."""
