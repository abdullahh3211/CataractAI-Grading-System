"""WSGI entry for optional ASGI-compatible hosting."""

from __future__ import annotations

import os

from django.core.wsgi import get_wsgi_application




os.environ.setdefault("DJANGO_SETTINGS_MODULE", "cataract_backend.settings")




application = get_wsgi_application()

