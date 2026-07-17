"""Mirrors Postgres tables hydrated by FastAPI inference workers."""

from __future__ import annotations

import uuid

from django.db import models




class ClinicalUpload(models.Model):

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)







    user_id = models.UUIDField(db_index=True)







    storage_bucket = models.TextField()






    storage_path = models.TextField()







    content_type = models.CharField(max_length=128, blank=True, null=True)







    created_at = models.DateTimeField(auto_now_add=True)







    class Meta:







        db_table = "uploads"








class ClinicalPrediction(models.Model):




    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)







    user_id = models.UUIDField(db_index=True)







    upload = models.ForeignKey(ClinicalUpload, on_delete=models.SET_NULL, blank=True, null=True)






    label = models.CharField(max_length=255)







    confidence = models.FloatField()







    class_index = models.IntegerField(blank=True, null=True)






    gradcam_notes = models.TextField(blank=True, null=True)







    train_feature_stats = models.JSONField(blank=True, null=True)







    val_feature_stats = models.JSONField(blank=True, null=True)







    logits = models.JSONField(blank=True, null=True)







    created_at = models.DateTimeField(auto_now_add=True)







    class Meta:






        db_table = "predictions"








class ClinicalHeatmap(models.Model):




    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)







    prediction = models.ForeignKey(ClinicalPrediction, on_delete=models.CASCADE, related_name="heatmaps")






    user_id = models.UUIDField(db_index=True)







    bucket = models.TextField(blank=True, null=True)







    storage_path = models.TextField(blank=True, null=True)






    base64_digest = models.JSONField(blank=True, null=True)






    created_at = models.DateTimeField(auto_now_add=True)







    class Meta:










        db_table = "heatmaps"








class ClinicalModelLog(models.Model):




    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)






    prediction = models.ForeignKey(
        ClinicalPrediction,
        on_delete=models.CASCADE,




        blank=True,






        null=True,




        related_name="logs",





    )






    user_id = models.UUIDField(db_index=True)







    level = models.CharField(max_length=32, default="info")







    message = models.TextField()






    extras = models.JSONField(db_column="metadata", blank=True, null=True)







    created_at = models.DateTimeField(auto_now_add=True)







    class Meta:








        db_table = "model_logs"
