"""Run the relabel CLI with a bounded parent rendezvous between committed turns."""

import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import relabel_project_names as repair


def main():
    with socket.socket(fileno=int(sys.argv.pop(1))) as control:
        control.settimeout(7)

        def pause(seconds):
            if seconds != 0.01:  # Preserve the CLI's busy backoff.
                return time.sleep(seconds)
            control.sendall(b"C")
            if control.recv(1) != b"G":
                raise RuntimeError("lost parent before next relabel turn")

        repair.sleep = pause
        return repair.main()


if __name__ == "__main__":
    sys.exit(main())
