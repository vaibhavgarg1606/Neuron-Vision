from django.conf import settings
from django.urls import path
from .api.analysis_views import (
    AnalysisCollectionView,
    AnalysisDetailView,
    AnalysisLayersView,
    ChannelImageView,
    FeatureMapsView,
    GradcamInsightView,
    InsightsOverviewView,
    LayerInsightsView,
    ModelArchitectureView,
    OcclusionInsightView,
)

urlpatterns = [
    # Lazy analysis API
    path('v1/analyses/', AnalysisCollectionView.as_view(), name='analysis-collection'),
    path('v1/analyses/<str:analysis_id>/', AnalysisDetailView.as_view(), name='analysis-detail'),
    path('v1/analyses/<str:analysis_id>/layers/', AnalysisLayersView.as_view(), name='analysis-layers'),
    path('v1/analyses/<str:analysis_id>/layers/<str:layer_id>/feature-maps/',
         FeatureMapsView.as_view(), name='analysis-feature-maps'),
    path('v1/analyses/<str:analysis_id>/layers/<str:layer_id>/channels/<int:channel>/image/',
         ChannelImageView.as_view(), name='analysis-channel-image'),

    # Model architecture and deterministic insights
    path('v1/models/<str:model_name>/architecture/', ModelArchitectureView.as_view(), name='model-architecture'),
    path('v1/analyses/<str:analysis_id>/insights/', InsightsOverviewView.as_view(), name='insights-overview'),
    path('v1/analyses/<str:analysis_id>/insights/occlusion/', OcclusionInsightView.as_view(), name='insights-occlusion'),
    path('v1/analyses/<str:analysis_id>/insights/gradcam/', GradcamInsightView.as_view(), name='insights-gradcam'),
    path('v1/analyses/<str:analysis_id>/layers/<str:layer_id>/insights/', LayerInsightsView.as_view(), name='layer-insights'),
]

if settings.DEPLOYMENT_MODE == 'full':
    from .api.views import UnifiedModelView
    urlpatterns.append(path('models/<str:model_name>/<str:action>/', UnifiedModelView.as_view(), name='unified_model_view'))
