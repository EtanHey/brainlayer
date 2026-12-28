"""Process identity fallback shared by maintenance and writer pid files."""

import subprocess


def ps_start_time(pid: int) -> str | None:
    # A busy Mac can take more than a second to start ps. Retry only a timeout.
    for timeout in (1, 2):
        try:
            result = subprocess.run(
                ["ps", "-o", "lstart=", "-p", str(pid)],
                capture_output=True,
                check=False,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            continue
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return " ".join(result.stdout.split()) or None
    return None
