class ModelServiceError(Exception):
    """Base class for expected, client-facing failures of a model use case."""


class ModelNotFoundError(ModelServiceError):
    def __init__(self, model_name: str):
        super().__init__(f"Model '{model_name}' not found.")
        self.model_name = model_name


class ActionNotSupportedError(ModelServiceError):
    def __init__(self, action: str):
        super().__init__(f"Action '{action}' not supported.")
        self.action = action


class TrainingNotSupportedError(ModelServiceError):
    def __init__(self) -> None:
        super().__init__("Training not supported for this model.")


class AnalysisNotSupportedError(ModelServiceError):
    def __init__(self, model_name: str):
        super().__init__(f"Model '{model_name}' does not support analyses.")
        self.model_name = model_name


class AnalysisNotFoundError(ModelServiceError):
    """Unknown, expired, deleted or foreign analysis; deliberately indistinguishable to the client."""

    def __init__(self) -> None:
        super().__init__("Analysis not found or expired.")


class LayerNotFoundError(ModelServiceError):
    def __init__(self, layer_id: str):
        super().__init__("Layer not found in this analysis.")
        self.layer_id = layer_id


class ChannelNotFoundError(ModelServiceError):
    def __init__(self, channel: int):
        super().__init__("Channel not found in this layer.")
        self.channel = channel


class InsightNotSupportedError(ModelServiceError):
    def __init__(self, insight: str):
        super().__init__(f"This model does not provide the '{insight}' insight.")
        self.insight = insight


class InvalidInsightParameterError(ModelServiceError):
    """A query parameter (class, layer) is not valid for this analysis."""


class InvalidInputError(ModelServiceError):
    """The analysis input is not valid for the model."""


class AnalysisCapacityError(ModelServiceError):
    def __init__(self) -> None:
        super().__init__("Analysis is too large for the server's memory budget.")
