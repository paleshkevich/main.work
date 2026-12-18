"""Сравнение двух результатов eval/run.py: дельты summary, построчные дельты, деградации.

python scripts/compare_eval.py eval_results/<старый>.json eval_results/<новый>.json [--top 5]

Читает только переданные JSON-файлы (обычно из eval_results/); каталог eval/ не
трогает. Python 3.10+, без сторонних зависимостей (stdlib json/argparse).
"""
import argparse
import json
import sys
from pathlib import Path

METRICS = (("correct", "%"), ("search", "%"), ("seconds", " с"), ("tokens", ""))


def load(path):
    """Прочитать результат run.py и убедиться, что в нём есть summary и rows."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        sys.exit(f"Не удалось прочитать {path}: {error}")
    if not isinstance(data, dict) or "summary" not in data or "rows" not in data:
        sys.exit(f"{path}: не похож на результат eval/run.py (нет разделов summary/rows)")
    return data


def show(value, suffix=""):
    """Значение или н/д (search отсутствует у baseline и вопросов без источников)."""
    return "н/д" if value is None else f"{value:g}{suffix}"


def delta(old, new, suffix=""):
    """Строка дельты: +4%, -0.5 с; н/д, если с одной из сторон значения нет."""
    if old is None or new is None:
        return "н/д"
    difference = new - old
    return f"0{suffix}" if difference == 0 else f"{difference:+g}{suffix}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="прошлый результат eval_results/*.json")
    parser.add_argument("new", help="свежий результат eval_results/*.json")
    parser.add_argument("--top", type=int, default=5, help="сколько деградаций выводить (по умолчанию 5)")
    args = parser.parse_args()

    old, new = load(args.old), load(args.new)
    print(f"Старый прогон: {old.get('name', '?')} ({old.get('date', '?')}), {Path(args.old).name}")
    print(f"Новый прогон:  {new.get('name', '?')} ({new.get('date', '?')}), {Path(args.new).name}")

    print("\nSummary (старое -> новое, дельта):")
    for key, suffix in METRICS:
        old_value, new_value = old["summary"].get(key), new["summary"].get(key)
        print(f"  {key:<8} {show(old_value, suffix):>9} -> {show(new_value, suffix):<9} дельта {delta(old_value, new_value, suffix)}")

    old_rows = {row["id"]: row for row in old["rows"]}
    new_rows = {row["id"]: row for row in new["rows"]}
    common = [row_id for row_id in old_rows if row_id in new_rows]
    only_one = sorted(set(old_rows) ^ set(new_rows))
    if only_one:
        print(f"\n! Вопросы только в одном из прогонов (не сравниваются): {', '.join(only_one)}")

    print(f"\nПострочные дельты, {len(common)} общих вопросов (id: ok, search, seconds):")
    regressions = []
    for row_id in common:
        was, now = old_rows[row_id], new_rows[row_id]
        ok_old, ok_new = was.get("ok"), now.get("ok")
        search_old, search_new = was.get("search"), now.get("search")
        seconds_old, seconds_new = was.get("seconds"), now.get("seconds")
        ok_text = "без изменений" if ok_old == ok_new else f"{ok_old} -> {ok_new}"
        print(f"  {row_id:<5} ok: {ok_text}; "
              f"search: {show(search_old)} -> {show(search_new)} ({delta(search_old, search_new)}); "
              f"seconds: {show(seconds_old)} -> {show(seconds_new)} ({delta(seconds_old, seconds_new, ' с')})")
        lost_answer = bool(ok_old) and not ok_new
        search_drop = search_old - search_new if search_old is not None and search_new is not None else 0.0
        if lost_answer or search_drop > 0.01:
            regressions.append((lost_answer, search_drop, row_id, was, now))

    if not regressions:
        print("\nДеградаций по вопросам нет.")
        return
    regressions.sort(key=lambda item: (not item[0], -item[1]))
    limit = max(args.top, 0)
    print(f"\nЧто стало хуже (топ {min(limit, len(regressions))}; сначала потерянные ответы, затем упавший поиск):")
    for lost_answer, search_drop, row_id, was, now in regressions[:limit]:
        parts = []
        if lost_answer:
            parts.append("ok true -> false")
        if search_drop > 0.01:
            parts.append(f"search упал на {search_drop:.2f}")
        slowdown = (now.get("seconds") or 0) - (was.get("seconds") or 0)
        if slowdown > 1:
            parts.append(f"медленнее на {slowdown:.1f} с")
        print(f"  {row_id}: {'; '.join(parts)}")


if __name__ == "__main__":
    main()
