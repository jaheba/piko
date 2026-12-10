def error_message(error, operation):
    """Return the expected exception's message on CPython or Monty."""
    try:
        operation()
    except error as exc:
        return str(exc)
    raise AssertionError(f"expected {error.__name__}")
