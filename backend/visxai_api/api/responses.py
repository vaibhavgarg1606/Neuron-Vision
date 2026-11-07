from typing import Optional

from django.conf import settings
from rest_framework import status
from rest_framework.response import Response


def error_response(message: str, http_status: int, traceback_text: Optional[str] = None, with_traceback_key: bool = False) -> Response:
    """`{"error": ...}`; 500 responses also carry `traceback` (null unless DEBUG), as the API always has."""
    body = {"error": message}
    if with_traceback_key:
        body["traceback"] = traceback_text if settings.DEBUG else None
    return Response(body, status=http_status)


def server_error_response(error: Exception, traceback_text: str) -> Response:
    return error_response(str(error), status.HTTP_500_INTERNAL_SERVER_ERROR, traceback_text, with_traceback_key=True)
