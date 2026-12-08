"""One side job at a time on the machine. A job that runs beside a build (an evaluation, the finishing step)
takes this lock around each layer it processes and releases it, with its GPU cache emptied, before it waits for
the next layer file.

The lock is one file in the system's temporary folder. It belongs to the machine and to no run, so every job
shares it whatever folders the jobs use, and nothing has to exist before the first job starts. The operating
system drops the lock if the job dies."""
import fcntl
import os
import tempfile

PATH = os.path.join(tempfile.gettempdir(), "ergoq-side.lock")
_F = None


def acquire():
    global _F
    if _F is None:
        _F = open(PATH, "a")
    fcntl.flock(_F, fcntl.LOCK_EX)


def release():
    if _F is not None:
        fcntl.flock(_F, fcntl.LOCK_UN)
