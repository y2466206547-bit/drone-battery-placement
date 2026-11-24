"""Read-only USB status polling for interactive clients."""
from contextlib import contextmanager
import threading


@contextmanager
def keep_status_polling(gripper, interval_s=0.2):
    """Read-only keepalive while input() blocks; driver's I/O lock serializes RTU."""
    stopped = threading.Event()
    failures = []

    def poll():
        while not stopped.wait(interval_s):
            try:
                gripper.read_status()
            except Exception as exc:
                failures.append(exc)
                break

    def check_link():
        if failures:
            raise RuntimeError("USB status polling failed; no further motion sent") from failures[0]

    thread = threading.Thread(target=poll, name="robotiq-status-poll", daemon=True)
    thread.start()
    try:
        yield check_link
    finally:
        stopped.set()
        thread.join()  # Serial reads have a timeout; finish before closing the port.

