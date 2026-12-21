"""Общие фикстуры тестов backend (ToDo-22).

autouse-сброс кэша настроек: параметры crag/hybrid/rewrite читаются из
config.yaml один раз и кэшируются в `load_settings()` (ToDo-22); тесты
подменяют CONFIG_PATH через monkeypatch — без сброса кэша настройки
предыдущего теста «протекали» бы в следующий.
"""
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pytest  # noqa: E402
import settings  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    """Сброс кэша настроек до и после каждого теста ( ToDo-22)."""
    settings.reset_settings_cache()
    yield
    settings.reset_settings_cache()
