"""Model services: loading, validation, inference and explanation (no UI code here)."""


class ModelLoadError(RuntimeError):
    """Raised when a model file is missing, corrupt or not the expected model."""
