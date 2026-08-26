import os
from pathlib import Path
from django.db import models


# Reserved single-class label denoting an inhibition halo. Every other label
# is treated as an antibiotic disk. See docs/adr/0001-annotation-tool-design.md.
HALO_LABEL = 'halo'

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


class Project(models.Model):
    name        = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    # Absolute path to the linked folder of images on disk. Images are read in
    # place (never copied); annotations are written as JSON sidecars beside them.
    source_dir  = models.CharField(max_length=1024, blank=True, default='')
    created_at  = models.DateTimeField(auto_now_add=True)
    updated_at  = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']

    def __str__(self):
        return self.name

    @property
    def image_count(self):
        return self.images.count()

    @property
    def annotated_count(self):
        return self.images.filter(annotated=True).count()


class ImageEntry(models.Model):
    project    = models.ForeignKey(Project, related_name='images', on_delete=models.CASCADE)
    name       = models.CharField(max_length=512)          # basename within source_dir
    metadata   = models.JSONField(default=dict, blank=True)
    annotated  = models.BooleanField(default=False)        # has a non-empty sidecar
    created_at = models.DateTimeField(auto_now_add=True)
    order      = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ['order', 'name']

    def __str__(self):
        return self.name

    @property
    def abs_path(self):
        """Absolute path of the image file on disk."""
        return os.path.join(self.project.source_dir, self.name)

    @property
    def sidecar_path(self):
        """Absolute path of the JSON sidecar (``<stem>.json`` beside the image)."""
        stem = Path(self.name).stem
        return os.path.join(self.project.source_dir, stem + '.json')


class Tag(models.Model):
    """Project-level label palette entry (name + display color)."""
    project = models.ForeignKey(Project, related_name='tags', on_delete=models.CASCADE)
    name    = models.CharField(max_length=100)
    color   = models.CharField(max_length=7, default='#00e5c3')

    class Meta:
        unique_together = ['project', 'name']

    def __str__(self):
        return self.name


class TagConfiguration(models.Model):
    """
    Saved label layout. Captures each region's label together with its
    position relative to the source image (fractions of width/height), so it
    can be re-applied to another image of the same physical plate layout by
    matching each saved point to the nearest region there — not by draw/
    detection order, which can vary between images.
    """
    project    = models.ForeignKey(Project, related_name='tag_configs', on_delete=models.CASCADE)
    name       = models.CharField(max_length=100)
    layout     = models.JSONField(default=list)   # [{"label":"AMP","rel_cx":0.24,"rel_cy":0.31}, ...]
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ['project', 'name']
        ordering = ['name']

    def __str__(self):
        return f'{self.name} ({len(self.layout)} regions)'

    @property
    def labels(self):
        return [p['label'] for p in self.layout]
