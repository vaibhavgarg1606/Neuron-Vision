"""Identifiers of the insights a model adapter can declare in `supported_insights`."""

ACTIVATIONS = "activations"  # per-channel statistics and active-channel analysis
PROGRESSION = "progression"  # layer-by-layer activation summary
OCCLUSION = "occlusion"      # occlusion sensitivity over the input
GRADCAM = "gradcam"          # Grad-CAM for a chosen class and layer

ALL = (ACTIVATIONS, PROGRESSION, OCCLUSION, GRADCAM)
