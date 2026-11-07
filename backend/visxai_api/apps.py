from django.apps import AppConfig

class VisxaiApiConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'visxai_api'

    def ready(self):
        from .registry import default_registry
        from .registry.bootstrap import register_default_models

        register_default_models(default_registry)
