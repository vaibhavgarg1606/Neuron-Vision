import logging
import traceback

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from ..registry import default_registry
from ..services.errors import ActionNotSupportedError, ModelNotFoundError, TrainingNotSupportedError
from ..services.model_service import ModelService
from .responses import error_response, server_error_response
from .uploads import UploadError, extract_payload

logger = logging.getLogger(__name__)

service = ModelService(default_registry)


class UnifiedModelView(APIView):
    """
    Unified endpoint for all model interactions.
    Route: /api/models/<model_name>/<action>/
    """

    def post(self, request, model_name, action):
        try:
            service.get_adapter(model_name)
        except ModelNotFoundError as e:
            return error_response(str(e), status.HTTP_404_NOT_FOUND)

        # JSON bodies pass through untouched; multipart uploads are validated and decoded here.
        try:
            data = extract_payload(request)
        except UploadError as e:
            return error_response(str(e), e.status)

        try:
            if action == 'predict':
                result = service.predict(model_name, data)
            elif action == 'features':
                layer_id = request.query_params.get('layer_id')
                result = service.get_features(model_name, data, layer_id)
            elif action == 'adversarial':
                epsilon = float(request.data.get('epsilon', 0.01))
                result = service.generate_adversarial(model_name, data, epsilon)
            elif action == 'gradcam':
                result = service.get_gradcam(model_name, data)
            elif action == 'train':
                result = service.train(model_name, data)
            else:
                raise ActionNotSupportedError(action)

            return Response(result, status=status.HTTP_200_OK)

        except TrainingNotSupportedError as e:
            return error_response(str(e), status.HTTP_400_BAD_REQUEST)
        except ActionNotSupportedError as e:
            return error_response(str(e), status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            error_trace = traceback.format_exc()
            logger.error("Error in %s for %s: %s\n%s", action, model_name, e, error_trace)
            return server_error_response(e, error_trace)

    def get(self, request, model_name, action):
        """Handle GET requests for features/metadata."""
        try:
            service.get_adapter(model_name)
        except ModelNotFoundError as e:
            return error_response(str(e), status.HTTP_404_NOT_FOUND)

        if action == 'features':
            layer_id = request.query_params.get('layer_id')
            result = service.get_features(model_name, {}, layer_id)  # Empty data, as before
            return Response(result, status=status.HTTP_200_OK)

        return error_response("GET not supported for this action.", status.HTTP_405_METHOD_NOT_ALLOWED)
