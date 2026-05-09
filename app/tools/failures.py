from app.schemas.tools import ToolFailure, ToolStatus


class ToolFailureError(Exception):
    def __init__(self, failure: ToolFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


def tool_failure(status: ToolStatus, error_code: str, message: str, retryable: bool, **details: object) -> ToolFailure:
    return ToolFailure(
        status=status,
        error_code=error_code,
        message=message,
        retryable=retryable,
        details={key: value for key, value in details.items() if value is not None},
    )
