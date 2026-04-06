import sys
import time
from dataclasses import dataclass


@dataclass
class ProgressState:
    total: int
    current: int = 0
    started_at: float = 0.0
    last_render_len: int = 0


class ProgressBar:
    def __init__(self, total, enabled=True, line_mode=False):
        self.enabled = bool(enabled)
        self.line_mode = bool(line_mode)
        self.state = ProgressState(total=max(0, int(total)), started_at=time.time())
        if self.enabled and self.state.total == 0:
            self.enabled = False

    def clear_line(self):
        if not self.enabled or self.line_mode:
            return
        sys.stderr.write("\r" + (" " * self.state.last_render_len) + "\r")
        sys.stderr.flush()
        self.state.last_render_len = 0

    def render(self, *, suffix=""):
        if not self.enabled:
            return

        msg = f"{self.state.current}/{self.state.total}"
        if suffix:
            msg += " | " + suffix

        if self.line_mode:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
            self.state.last_render_len = 0
            return

        pad = max(0, self.state.last_render_len - len(msg))
        sys.stderr.write("\r" + msg + (" " * pad))
        sys.stderr.flush()
        self.state.last_render_len = max(self.state.last_render_len, len(msg))

        if self.state.current >= self.state.total:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self.state.last_render_len = 0

    def update(self, step=1, *, suffix=""):
        if not self.enabled:
            return
        self.state.current = min(self.state.total, self.state.current + int(step))
        self.render(suffix=suffix)

    def close(self):
        if not self.enabled or self.line_mode:
            return
        self.state.current = self.state.total
        self.render()