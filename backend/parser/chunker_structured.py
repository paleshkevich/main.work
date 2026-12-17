"""Стратегия чанкования структурированных данных (.json, .yaml/.yml).

Правила (ToDo-03):
- Корневые скаляры (``survey``, ``version`` ...) — один чанк-шапка
  (для YAML — вместе с комментариями-`#` до первого ключа).
- Списки словарей (``priority_targets``, ``changelog``, ``editions``) —
  по элементам: элемент = чанк, `header` = имя списка.
- Вложенные словари — рекурсивно; листовой скаляр — чанк ``путь: значение``
  (сериализация `json.dumps(..., ensure_ascii=False)`), `header` = путь к
  родительскому узлу (``site.dome``).
- Ошибка парсинга YAML → деградация до txt-стратегии (файл не теряется),
  лог в stderr.
- Общие правила: чанк = {content, header, chunk_idx}; пустые чанки не
  возвращаются; `chunk_idx` сквозной с 0; лимит MAX_CHUNK_SIZE символов.

Функции чистые: без сети и файловой системы.
"""

import json
import sys
from typing import Any, List

from .chunker import MAX_CHUNK_SIZE, Chunk


def _dumps(value: Any) -> str:
    """Стабильная сериализация значения (юникод без экранирования)."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _hard_split(text: str, limit: int) -> List[str]:
    """Жёсткое деление слишком длинного текста на куски по строкам."""
    pieces: List[str] = []
    buf = ""
    for word in text.split("\n"):
        candidate = word if not buf else buf + "\n" + word
        if len(candidate) <= limit:
            buf = candidate
            continue
        if buf:
            pieces.append(buf)
            buf = ""
        while len(word) > limit:
            pieces.append(word[:limit])
            word = word[limit:]
        buf = word
    if buf:
        pieces.append(buf)
    return pieces


def _fit(content: str, header: str) -> List[str]:
    """Гарантировать, что content + header не превышают лимит.

    Обычно чанк уже укладывается; слишком длинный сериализованный текст
    делится на куски по строкам.
    """
    budget = MAX_CHUNK_SIZE - len(header) - 1
    if budget <= 0:
        budget = 1
    if len(content) <= budget:
        return [content]
    return _hard_split(content, budget)


def _emit(chunks: List[Chunk], header: str, content: str) -> None:
    """Добавить чанк(и), разбивая переполненный content; пустые не пишем."""
    if not content.strip():
        return
    for piece in _fit(content, header):
        full = (header + "\n" + piece).strip()
        if not full:
            continue
        chunks.append(
            {"content": full, "header": header, "chunk_idx": len(chunks)}
        )


def _root_scalars(data: dict) -> List[str]:
    """Строки ``ключ: значение`` для скаляров верхнего уровня."""
    lines: List[str] = []
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            continue
        lines.append(f"{key}: {_dumps(value)}")
    return lines


def _walk(data: Any, path: str, chunks: List[Chunk]) -> None:
    """Рекурсивный обход: словари — вглубь, списки словарей — по элементам."""
    if isinstance(data, dict):
        for key, value in data.items():
            _walk(value, f"{path}.{key}" if path else str(key), chunks)
        return

    if isinstance(data, list):
        if all(isinstance(item, dict) for item in data) and data:
            # Список словарей: элемент = чанк, header = имя списка.
            for item in data:
                _emit(chunks, path, _dumps(item))
            return
        # Список скаляров/смешанный — как листовой узел целиком.
        _emit(chunks, path, _dumps(data))
        return

    # Листовой скаляр: `путь: значение`, header = путь к родителю.
    parent = path.rsplit(".", 1)[0] if "." in path else path
    _emit(chunks, parent, f"{path}: {_dumps(data)}")


def _chunk_data(data: Any, prelude: List[str]) -> List[Chunk]:
    """Общее чанкование разобранной структуры + блок-шапка.

    Корневые скаляры попадают в чанк-шапку и повторно как листовые чанки
    не эмитируются; обход начинается с корневых dict/list-значений.
    """
    chunks: List[Chunk] = []
    scalars = _root_scalars(data) if isinstance(data, dict) else []
    _emit(chunks, "", "\n".join(prelude + scalars))
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                _walk(value, str(key), chunks)
    else:
        _walk(data, "", chunks)
    return chunks


def _leading_comments(text: str) -> List[str]:
    """Комментарии-`#` в начале файла (до первого ключа/непустой строки)."""
    comments: List[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r").strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line)
            continue
        break  # первый ключ (или содержимое) — дальше комментарии не берём
    return comments


def chunk_json(text: str) -> List[Chunk]:
    """Разбить JSON-документ на чанки по узлам структуры."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []

    if not isinstance(data, (dict, list)):
        # Скалярный корень — один чанк со значением.
        chunks: List[Chunk] = []
        _emit(chunks, "", _dumps(data))
        return chunks

    return _chunk_data(data, prelude=[])


def chunk_yaml(text: str) -> List[Chunk]:
    """Разбить YAML-документ на чанки; ошибка парсинга — txt-деградация."""
    prelude = _leading_comments(text)
    try:
        import yaml  # локальный импорт: деградация не зависит от pyyaml
    except ImportError:
        yaml = None  # type: ignore[assignment]

    if yaml is not None:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:  # type: ignore[attr-defined]
            print(f"chunker_yaml: ошибка парсинга YAML: {exc}", file=sys.stderr)
            data = None
    else:
        print(
            "chunker_yaml: pyyaml недоступен, деградация до txt-стратегии",
            file=sys.stderr,
        )
        data = None

    from .chunker_plain import chunk_txt

    if data is None:
        return chunk_txt(text)

    if not isinstance(data, (dict, list)):
        chunks: List[Chunk] = []
        _emit(chunks, "", "\n".join(prelude + [_dumps(data)]))
        return chunks

    return _chunk_data(data, prelude=prelude)
