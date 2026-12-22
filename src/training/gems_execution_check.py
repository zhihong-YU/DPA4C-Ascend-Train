"""Separate diagnostic evidence that compiled model calls execute FlagGems kernels."""

import json
import re
import os
from pathlib import Path


class GemsExecutionAudit:
    def __init__(self, out, backend):
        self.out = Path(out)
        self.enabled = (
            backend.startswith("flaggems") and os.environ.get("DPA4_GEMS_RECORD", "0") == "1"
        )
        self.rows = []

    def count(self):
        p = self.out / "gems-hit.log"
        return len(re.findall(r"GEMS (?:SIGMOID|TANH)_FORWARD", p.read_text())) if p.exists() else 0

    def begin(self):
        return self.count() if self.enabled else None

    def end(self, step, before):
        if not self.enabled:
            return
        after = self.count()
        delta = after - before
        self.rows.append(
            dict(
                step=step + 1,
                before=before,
                after=after,
                delta=delta,
                phase="first model call incl tracing" if step == 0 else "compiled model call",
            )
        )
        (self.out / "gems-execution.json").write_text(
            json.dumps(
                dict(
                    qualification="Diagnostic logging enabled; counts surround only actual model forward calls, after the first call compilation is already cached",
                    calls=self.rows,
                ),
                indent=2,
            )
            + "\n"
        )
        if step > 0:
            assert delta > 0, ("zero_actual_gems_hits_in_compiled_model_call", step + 1)
