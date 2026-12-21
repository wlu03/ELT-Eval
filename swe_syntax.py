"""Reuse a Docker connection for SWE-ReX's per-command syntax check."""

import os
import socket
import subprocess
import threading
from contextlib import suppress

# No command is executed by the relay. Preserve whitespace in each record,
# keep it out of the shell program and start a separate parser for every check.
_RELAY = r"""
set -o pipefail
while IFS= read -r -d '' line; do
    if printf '%s' "$line" | command bash -n >/dev/null 2>&1; then
        printf '+'
    else
        printf '-'
    fi
done
"""


def _timeout():
    # Account for Docker attach latency on the shared pilot host.
    return 180 if os.getenv("ELT_EVAL_PROFILE") == "pilot1" else 15


def direct(argv, command):
    """Run a standalone check for exact diagnostics and transport fallback."""
    result = subprocess.run(
        [*argv, "bash", "-n"], input=command, capture_output=True, text=True, timeout=_timeout()
    )
    if result.returncode:
        return result.stdout, result.stderr
    return None


class SyntaxChecks:
    """One lazy relay per task container. No results or commands are cached."""

    def __init__(self, container, workdir):
        self.argv = ["docker", "exec", "--workdir", workdir, "-i", container]
        self.enabled = os.name == "posix"
        self.lock = threading.Lock()
        self.process = self.channel = None

    def _start(self):
        self.channel, remote = socket.socketpair()
        with remote:
            self.channel.settimeout(_timeout())
            self.process = subprocess.Popen(
                [*self.argv, "bash", "--noprofile", "--norc", "-c", _RELAY],
                stdin=remote,
                stdout=remote,
                stderr=subprocess.DEVNULL,
            )

    def check(self, command):
        with self.lock:
            if self.enabled and "\x00" not in command and len(command) <= 65536:
                try:
                    if self.process is None:
                        self._start()
                    self.channel.sendall(command.encode() + b"\0")
                    reply = self.channel.recv(1)
                    if reply == b"+":
                        return None
                    if reply != b"-":
                        self.close()
                except OSError:
                    self.close()
            return direct(self.argv, command)

    def close(self):
        self.enabled = False
        if self.channel is not None:
            with suppress(OSError):
                self.channel.shutdown(socket.SHUT_RDWR)
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
