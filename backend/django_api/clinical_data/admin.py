"""Administrative tooling for clinician operators."""

from django.contrib import admin




from clinical_data.models import ClinicalHeatmap, ClinicalModelLog, ClinicalPrediction, ClinicalUpload






@admin.register(ClinicalUpload)


class ClinicalUploadAdmin(admin.ModelAdmin):


    list_display = ("id", "user_id", "created_at")


    ordering = ("-created_at",)







@admin.register(ClinicalPrediction)


class ClinicalPredictionAdmin(admin.ModelAdmin):




    list_display = ("id", "user_id", "label", "confidence", "created_at")


    ordering = ("-created_at",)







@admin.register(ClinicalHeatmap)

class ClinicalHeatmapAdmin(admin.ModelAdmin):

    list_display = ("id", "prediction", "user_id")


    ordering = ("-created_at",)





@admin.register(ClinicalModelLog)


class ClinicalModelLogAdmin(admin.ModelAdmin):





    list_display = ("user_id", "level", "message", "created_at")


    ordering = ("-created_at",)






