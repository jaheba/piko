"""Mapping-style result objects shared by scalar solvers."""


class OptimizeResult(dict):
    """Optimization outcome accessible through attributes and mapping keys."""

    def __getattr__(self, name):
        """Read a result field by attribute name."""
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        """Set a result field by attribute name."""
        self[name] = value

    def __delattr__(self, name):
        """Remove a result field by attribute name."""
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None


class RootResults(OptimizeResult):
    """Root estimate, convergence status and function evaluation counts."""

    def __init__(self, root, iterations, function_calls, flag, method):
        """Describe a completed root search."""
        super().__init__(
            root=root,
            iterations=iterations,
            function_calls=function_calls,
            converged=flag == 0,
            flag={
                0: "converged",
                -2: "convergence error",
                -3: "value error",
            }.get(flag, flag),
            method=method,
        )
