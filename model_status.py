"""Model readiness: one place that answers "can this model run right now?".

The sidebar and the Overview screen both show this state, so the check lives
here instead of being written twice and drifting apart. Readiness only means the
files the services need are on disk; nothing is loaded or imported here.
"""

from dataclasses import dataclass

import config


@dataclass(frozen=True)
class ModelStatus:
    """One model as the UI needs it: a display name, a readiness flag, what is missing."""

    key: str
    name: str
    ready: bool
    missing: tuple[str, ...] = ()

    @property
    def state_text(self) -> str:
        """Short state for a status line: "Ready" or the files that are not there."""
        if self.ready:
            return "Ready"
        return "Missing " + ", ".join(self.missing)


def _status(key: str, name: str, paths) -> ModelStatus:
    missing = tuple(path.name for path in paths if not path.exists())
    return ModelStatus(key=key, name=name, ready=not missing, missing=missing)


def model_statuses() -> list[ModelStatus]:
    """Both models in display order, each with the files it needs."""
    return [
        _status("vitals", "Vital-signs risk", (config.VITALS_MODEL_PATH, config.VITALS_METADATA_PATH)),
        _status("stroke", "Stroke detection", (config.STROKE_MODEL_PATH,)),
    ]
