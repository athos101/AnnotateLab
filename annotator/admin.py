from django.contrib import admin
from .models import Project, ImageEntry, Tag, TagConfiguration


@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ['name', 'image_count', 'created_at']


@admin.register(ImageEntry)
class ImageEntryAdmin(admin.ModelAdmin):
    list_display = ['name', 'project', 'annotated', 'created_at']
    list_filter  = ['project', 'annotated']


@admin.register(Tag)
class TagAdmin(admin.ModelAdmin):
    list_display = ['name', 'color', 'project']


@admin.register(TagConfiguration)
class TagConfigurationAdmin(admin.ModelAdmin):
    list_display = ['name', 'project', 'created_at']
