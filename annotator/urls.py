from django.urls import path
from . import views

urlpatterns = [
    # Projects
    path('',                                    views.index,          name='index'),
    path('project/create/',                     views.project_create, name='project_create'),
    path('project/<int:project_id>/delete/',    views.project_delete, name='project_delete'),
    path('project/<int:project_id>/edit/',      views.editor,         name='editor'),
    path('project/<int:project_id>/scan/',      views.scan_folder,    name='scan_folder'),
    path('folder/pick/',                        views.pick_folder,    name='pick_folder'),

    # Images
    path('image/<int:image_id>/file/',             views.image_file,       name='image_file'),
    path('image/<int:image_id>/data/',             views.image_data,       name='image_data'),
    path('image/<int:image_id>/annotations/save/', views.save_annotations, name='save_annotations'),

    path('image/<int:image_id>/disk-at/',          views.disk_at,          name='disk_at'),

    # Tags
    path('project/<int:project_id>/tags/create/', views.tag_create, name='tag_create'),
    path('tag/<int:tag_id>/delete/',              views.tag_delete, name='tag_delete'),

    # Pre-annotation (contour + fitEllipse)
    path('project/<int:project_id>/detect/', views.detect_view, name='detect'),

    # Label sets (ordered label templates)
    path('project/<int:project_id>/configs/',                       views.config_list,   name='config_list'),
    path('project/<int:project_id>/configs/create/',                views.config_create, name='config_create'),
    path('project/<int:project_id>/configs/<int:config_id>/apply/', views.config_apply,  name='config_apply'),
    path('config/<int:config_id>/delete/',                          views.config_delete, name='config_delete'),

    # Exports
    path('project/<int:project_id>/export.json', views.export_json,   name='export_json'),
    path('project/<int:project_id>/subset/',     views.export_subset, name='export_subset'),
    path('project/<int:project_id>/masks/',      views.export_masks,  name='export_masks'),
]
