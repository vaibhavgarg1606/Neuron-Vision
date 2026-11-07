import logging
from typing import Any, Optional

from django.http import HttpResponse
from django.urls import reverse
from django.utils.cache import patch_vary_headers
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from ..analysis.store import get_analysis_store
from ..registry import default_registry
from ..services.analysis_service import AnalysisService
from ..services.insights_service import InsightsService
from ..services.errors import (
    AnalysisCapacityError,
    AnalysisNotFoundError,
    AnalysisNotSupportedError,
    ChannelNotFoundError,
    InsightNotSupportedError,
    InvalidInputError,
    InvalidInsightParameterError,
    LayerNotFoundError,
    ModelNotFoundError,
)
from .errors import ClientError
from .ownership import get_owner_id, new_owner_id, set_owner_cookie
from .responses import error_response
from .uploads import is_multipart, read_uploaded_image

logger = logging.getLogger(__name__)

analysis_service = AnalysisService(default_registry, get_analysis_store())
insights_service = InsightsService(default_registry, get_analysis_store())

DEFAULT_PAGE_SIZE = 16
MAX_PAGE_SIZE = 64
PNG_CACHE_SECONDS = 300


class _AnalysisAPIView(APIView):
    """Base for `/api/v1/analyses/...`.

    No DRF authentication classes: the default SessionAuthentication would enforce CSRF as soon as an unrelated
    session cookie is present. Ownership is the `nv_owner` cookie (see ownership.py). Error bodies never include
    tracebacks, file paths or exception text from unexpected failures.
    """

    authentication_classes: list = []
    permission_classes: list = []
    throttle_classes: list = []

    _ERROR_STATUS = {
        ModelNotFoundError: status.HTTP_404_NOT_FOUND,
        AnalysisNotFoundError: status.HTTP_404_NOT_FOUND,
        LayerNotFoundError: status.HTTP_404_NOT_FOUND,
        ChannelNotFoundError: status.HTTP_404_NOT_FOUND,
        AnalysisNotSupportedError: status.HTTP_400_BAD_REQUEST,
        AnalysisCapacityError: status.HTTP_503_SERVICE_UNAVAILABLE,
        InsightNotSupportedError: status.HTTP_404_NOT_FOUND,
        InvalidInsightParameterError: status.HTTP_400_BAD_REQUEST,
        InvalidInputError: status.HTTP_400_BAD_REQUEST,
    }

    def handle_exception(self, exc: Exception) -> Response:
        if isinstance(exc, ClientError):
            return error_response(str(exc), exc.status)
        known = self._ERROR_STATUS.get(type(exc))
        if known is not None:
            return error_response(str(exc), known)
        try:
            return super().handle_exception(exc)  # DRF-native errors (parse errors, 405, ...)
        except Exception:
            logger.exception("Unhandled error in analysis API")
            return error_response("Internal server error.", status.HTTP_500_INTERNAL_SERVER_ERROR)

    @staticmethod
    def owner(request: Any) -> Optional[str]:
        return get_owner_id(request)

    @staticmethod
    def optional_int(request: Any, name: str) -> Optional[int]:
        raw = request.query_params.get(name)
        if raw is None:
            return None
        if not raw.isdigit():
            raise ClientError(f"'{name}' must be a non-negative integer.", status.HTTP_400_BAD_REQUEST)
        return int(raw)

    @staticmethod
    def private(response: Any) -> Any:
        patch_vary_headers(response, ["Cookie"])
        return response


class AnalysisCollectionView(_AnalysisAPIView):
    """POST /api/v1/analyses/ - multipart `model` + `image`; runs inference and stores the activations."""

    def post(self, request):
        data = request.data
        model_name = data.get("model") if isinstance(data, dict) else None
        if not isinstance(model_name, str) or not model_name.strip():
            if not is_multipart(request):
                return error_response("Expected multipart/form-data.", status.HTTP_415_UNSUPPORTED_MEDIA_TYPE)
            return error_response("Missing 'model' field.", status.HTTP_400_BAD_REQUEST)

        # Image models take a multipart upload; pixel models (MNIST) take their numeric JSON input unchanged.
        if analysis_service.input_kind(model_name.strip()) == "image":
            if not is_multipart(request):
                return error_response("Expected multipart/form-data.", status.HTTP_415_UNSUPPORTED_MEDIA_TYPE)
            payload = read_uploaded_image(request)
        else:
            if is_multipart(request):
                return error_response("Expected application/json.", status.HTTP_415_UNSUPPORTED_MEDIA_TYPE)
            payload = data.get("pixels")
            if payload is None:
                return error_response("Missing 'pixels' field.", status.HTTP_400_BAD_REQUEST)

        owner_id = self.owner(request)
        is_new_owner = owner_id is None
        if owner_id is None:
            owner_id = new_owner_id()

        summary = analysis_service.create(model_name.strip(), payload, owner_id)

        response = Response(summary, status=status.HTTP_201_CREATED)
        response["Location"] = reverse("analysis-detail", args=[summary["analysis_id"]])
        if is_new_owner:
            set_owner_cookie(response, owner_id)
        return response


class AnalysisDetailView(_AnalysisAPIView):
    """GET (summary) / DELETE (release memory now) /api/v1/analyses/{id}/."""

    def get(self, request, analysis_id):
        return self.private(Response(analysis_service.get_summary(analysis_id, self.owner(request))))

    def delete(self, request, analysis_id):
        analysis_service.delete(analysis_id, self.owner(request))
        return Response(status=status.HTTP_204_NO_CONTENT)


class AnalysisLayersView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/layers/ - layer metadata and activation statistics."""

    def get(self, request, analysis_id):
        return self.private(Response(analysis_service.get_layers(analysis_id, self.owner(request))))


class FeatureMapsView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/layers/{layer}/feature-maps/?offset=&limit= - one page of channel descriptors."""

    @staticmethod
    def _int_param(request: Any, name: str, default: int, minimum: int, maximum: Optional[int] = None) -> int:
        raw = request.query_params.get(name)
        if raw is None:
            return default
        if not raw.isdigit() or int(raw) < minimum or (maximum is not None and int(raw) > maximum):
            bound = f" between {minimum} and {maximum}" if maximum is not None else f" >= {minimum}"
            raise ClientError(f"'{name}' must be an integer{bound}.", status.HTTP_400_BAD_REQUEST)
        return int(raw)

    def get(self, request, analysis_id, layer_id):
        offset = self._int_param(request, "offset", 0, 0)
        limit = self._int_param(request, "limit", DEFAULT_PAGE_SIZE, 1, MAX_PAGE_SIZE)
        page = analysis_service.list_feature_maps(analysis_id, self.owner(request), layer_id, offset, limit)
        for item in page["feature_maps"]:
            item["image_url"] = reverse(
                "analysis-channel-image", args=[analysis_id, layer_id, item["channel"]]
            )
        return self.private(Response(page))


class ChannelImageView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/layers/{layer}/channels/{n}/image/ - one channel as a binary PNG."""

    def get(self, request, analysis_id, layer_id, channel):
        png = analysis_service.render_channel(analysis_id, self.owner(request), layer_id, channel)
        response = HttpResponse(png, content_type="image/png")
        response["Cache-Control"] = f"private, max-age={PNG_CACHE_SECONDS}"
        return self.private(response)


class ModelArchitectureView(_AnalysisAPIView):
    """GET /api/v1/models/{model}/architecture/ - layer sequence derived from the real PyTorch model (no weights)."""

    def get(self, request, model_name):
        response = Response(analysis_service.architecture(model_name))
        response["Cache-Control"] = "public, max-age=3600"
        return response


class InsightsOverviewView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/insights/ - supported insights and the layer-by-layer progression."""

    def get(self, request, analysis_id):
        return self.private(Response(insights_service.overview(analysis_id, self.owner(request))))


class LayerInsightsView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/layers/{layer}/insights/ - per-channel statistics, active channels, ranking."""

    def get(self, request, analysis_id, layer_id):
        return self.private(Response(insights_service.layer(analysis_id, self.owner(request), layer_id)))


class OcclusionInsightView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/insights/occlusion/?class_idx= - occlusion sensitivity map."""

    def get(self, request, analysis_id):
        class_idx = self.optional_int(request, "class_idx")
        return self.private(Response(insights_service.occlusion(analysis_id, self.owner(request), class_idx)))


class GradcamInsightView(_AnalysisAPIView):
    """GET /api/v1/analyses/{id}/insights/gradcam/?layer_id=&class_idx= - Grad-CAM map for a chosen class."""

    def get(self, request, analysis_id):
        class_idx = self.optional_int(request, "class_idx")
        layer_id = request.query_params.get("layer_id")
        return self.private(Response(insights_service.gradcam(analysis_id, self.owner(request), layer_id, class_idx)))
