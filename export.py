import sqlite3
import csv
import json
import shutil
import os
from datetime import datetime
from typing import List, Dict




def export_to_csv(db_path: str, export_dir: str = "exports") -> str:
    """
    Экспорт всех записей настроения в CSV-файл.
    :param db_path: путь к файлу базы данных
    :param export_dir: папка, куда сохранить результат
    :return: путь к созданному CSV-файлу
    """
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)


    filename = f"mood_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    export_path = os.path.join(export_dir, filename)


    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM mood_entries")
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]


    with open(export_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


    conn.close()
    print(f"[EXPORT] Данные успешно экспортированы в CSV: {export_path}")
    return export_path




def export_to_json(db_path: str, export_dir: str = "exports") -> str:
    """
    Экспорт записей настроения в JSON-файл.
    :param db_path: путь к файлу базы данных
    :param export_dir: папка, куда сохранить результат
    :return: путь к созданному JSON-файлу
    """
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)


    filename = f"mood_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    export_path = os.path.join(export_dir, filename)


    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM mood_entries")
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    data = [dict(zip(columns, row)) for row in rows]


    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


    conn.close()
    print(f"[EXPORT] Данные успешно экспортированы в JSON: {export_path}")
    return export_path




def backup_database(db_path: str, backup_dir: str = "backups") -> str:
    """
    Создание резервной копии базы данных.
    :param db_path: путь к файлу базы данных
    :param backup_dir: папка для сохранения копии
    :return: путь к созданному файлу резервной копии
    """
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)


    backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    backup_path = os.path.join(backup_dir, backup_name)
    shutil.copy2(db_path, backup_path)


    print(f"[BACKUP] Резервная копия создана: {backup_path}")
    return backup_path




def export_summary_report(db_path: str, export_dir: str = "exports") -> str:
    """
    Создание краткого отчёта по эмоциональной статистике.
    :param db_path: путь к базе данных
    :param export_dir: каталог для сохранения отчёта
    :return: путь к созданному файлу
    """
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)


    report_path = os.path.join(export_dir, f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")


    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()


    cursor.execute("""
        SELECT emotion, COUNT(*) AS count, ROUND(AVG(polarity), 3) AS avg_polarity
        FROM mood_entries
        WHERE polarity IS NOT NULL
        GROUP BY emotion
        ORDER BY count DESC
    """)
    results = cursor.fetchall()
    conn.close()


    with open(report_path, "w", encoding="utf-8") as f:
        f.write("MoodTracker — AI Summary Report\n")
        f.write("=" * 40 + "\n")
        f.write(f"Создано: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")


        if not results:
            f.write("Нет данных для анализа.\n")
        else:
            for emotion, count, avg_polarity in results:
                f.write(f"Эмоция: {emotion:<12} | Кол-во: {count:<3} | Средняя тональность: {avg_polarity:+.3f}\n")


    print(f"[REPORT] Отчёт создан: {report_path}")
    return report_path