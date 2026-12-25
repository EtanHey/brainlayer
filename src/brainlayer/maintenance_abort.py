"""The refusal every maintenance step raises.

Apart from ``maintenance`` because the supervisor's side raises it too, and importing
``maintenance`` there would load the whole command line.
"""

EXIT_FAILED = 70  # EX_SOFTWARE: a genuine failure (resume, burn drain, latency, quiesce); needs attention.


class MaintenanceAbort(RuntimeError):
    """A refused or failed run. Fail closed: only a site that declares EXIT_DEFERRED is a deferral."""

    def __init__(self, reason: str, *, code: int = EXIT_FAILED, detail: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code
        self.detail = detail
