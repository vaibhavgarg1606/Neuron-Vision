class ClientError(Exception):
    """A request problem caused by the client, with the HTTP status to report."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status
