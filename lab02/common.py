"""Общие настройки: локальная папка с данными NLTK и SSL-сертификаты для загрузок."""
import os
import warnings

import certifi
import nltk

os.environ.setdefault('SSL_CERT_FILE', certifi.where())
nltk.data.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nltk_data'))
warnings.filterwarnings('ignore')
