from django.urls import path
from . import views

app_name = 'core'

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('algorithm/', views.algorithm, name='algorithm'),
    path('report/pdf/', views.download_report, name='download_report'),
    path('data/csv/', views.download_csv, name='download_csv'),
    path('data/upload/', views.upload_data, name='upload_data'),
]
