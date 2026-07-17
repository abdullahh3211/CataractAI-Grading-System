"""Django app exposing ORM-backed metadata helpers."""

from __future__ import annotations

from django.apps import AppConfig


class ClinicalDataConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "clinical_data"
    verbose_name = "Clinical datastore"
