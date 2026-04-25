import sqlite3
import json
from transformers import pipeline
import shutil
import csv
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import os

try:
    from textblob import TextBlob
    from textblob.exceptions import TranslatorError
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    print("TextBlob not available. Install with: pip install textblob")

try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("NLTK not available. Install with: pip install nltk")

class DatabaseManager:
    def __init__(self, db_path='mood_tracker.db'):
        self.db_path = db_path
        self.backup_dir = 'backups'
        # Флаги для фолбеков
        self.textblob_working = TEXTBLOB_AVAILABLE
        self.nltk_working = NLTK_AVAILABLE
        self.init_database()
        self.setup_ai_analysis()

    def setup_ai_analysis(self):
        """Настройка компонентов для AI-анализа"""
        try:
            # Используем модель, подходящую для русского языка
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="blanchefort/rubert-base-cased-sentiment"
            )
            self.ai_available = True
            print("✅ Russian AI-анализ активирован (RuBERT)")
        except Exception as e:
            self.ai_available = False
            print(f"⚠️ AI инициализация не удалась (используем фолбеки): {e}")

    def analyze_sentiment(self, text: str) -> float:
        """Улучшенный AI-анализ тональности текста"""
        if not text or len(text.strip()) < 2:
            return 0.0

        if hasattr(self, 'sentiment_analyzer') and self.ai_available:
            try:
                # Получаем все оценки (positive, negative, neutral)
                results = self.sentiment_analyzer(text[:512], top_k=None)

                sentiment_map = {res['label'].lower(): res['score'] for res in results}

                # Извлекаем веса (зависит от конкретной модели, названия меток могут быть разными)
                pos = sentiment_map.get('positive', sentiment_map.get('label_2', 0.0))
                neg = sentiment_map.get('negative', sentiment_map.get('label_0', 0.0))
                neu = sentiment_map.get('neutral', sentiment_map.get('label_1', 0.0))

                # Итоговая полярность: разница между позитивом и негативом
                # Если нейтральность очень высокая, приглушаем результат
                polarity = pos - neg

                if neu > 0.9:  # Если текст явно нейтральный
                    return 0.0

                return round(polarity, 3)

            except Exception as e:
                print(f"AI анализ не удался: {e}")
                return self._analyze_with_textblob(text)  # Фолбек на TextBlob

        return self._analyze_with_textblob(text)

    def _analyze_with_textblob(self, text: str) -> Optional[float]:
        """Анализ с использованием TextBlob"""
        if not TEXTBLOB_AVAILABLE or not hasattr(self, 'textblob_working') or not self.textblob_working:
            return None

        try:
            blob = TextBlob(text)
            # TextBlob возвращает полярность от -1 до 1
            return round(blob.sentiment.polarity, 3)
        except Exception as e:
            print(f"TextBlob analysis error: {e}")
            return None

    def _analyze_with_nltk(self, text: str) -> Optional[float]:
        """Анализ с использованием NLTK Vader"""
        if not NLTK_AVAILABLE or not hasattr(self, 'nltk_working') or not self.nltk_working:
            return None

        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            scores = sia.polarity_scores(text)
            # Vader возвращает compound score от -1 до 1
            return round(scores['compound'], 3)
        except Exception as e:
            print(f"NLTK analysis error: {e}")
            return None

    def batch_analyze_entries(self) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            # Проверяем, есть ли вообще записи без анализа
            cursor.execute(
                'SELECT id, description FROM mood_entries WHERE polarity IS NULL AND description IS NOT NULL')
            entries = cursor.fetchall()

            if not entries:
                return -1  # Возвращаем специальный код, если анализировать нечего

            updates = []
            for entry_id, description in entries:
                if description.strip():
                    polarity = self.analyze_sentiment(description)
                    updates.append((polarity, entry_id))

            if updates:
                cursor.executemany(
                    'UPDATE mood_entries SET polarity = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
                    updates
                )
                conn.commit()
            return len(updates)
        finally:
            conn.close()

    def get_sentiment_summary(self) -> dict:
        """Возвращает процентное распределение настроения и общее кол-во"""
        # Используем существующее соединение, если оно есть в классе
        cursor = self.conn.cursor()

        try:
            cursor.execute("""
                SELECT 
                    COALESCE(SUM(CASE WHEN polarity >  0.1 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN polarity < -0.1 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN polarity BETWEEN -0.1 AND 0.1 THEN 1 ELSE 0 END), 0),
                    COUNT(*)
                FROM mood_entries
                WHERE polarity IS NOT NULL
            """)

            result = cursor.fetchone()

            # Если записей нет или total (result[3]) равен 0
            if not result or result[3] == 0:
                return {"positive": 0, "negative": 0, "neutral": 0, "total": 0}

            pos, neg, neu, total = result

            # Возвращаем словарь с процентами для графиков
            return {
                "positive": round(pos / total * 100, 1),
                "negative": round(neg / total * 100, 1),
                "neutral": round(neu / total * 100, 1),
                "total": total
            }
        except Exception as e:
            print(f"[DB] Ошибка при получении сводки настроений: {e}")
            return {"positive": 0, "negative": 0, "neutral": 0, "total": 0}

    def get_sentiment_statistics(self):
        """Возвращает агрегированную статистику для UI"""
        # Открываем соединение локально, так как self.conn не определен в __init__[cite: 1]
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Исправлено: используем 'polarity' вместо 'sentiment_polarity'[cite: 1]
            cursor.execute(
                "SELECT COUNT(*), AVG(polarity) FROM mood_entries WHERE polarity IS NOT NULL")
            total, avg_polarity = cursor.fetchone()

            if not total or total == 0:
                return {
                    'total_analyzed': 0,
                    'average_polarity': 0,
                    'positive_percentage': 0,
                    'negative_percentage': 0,
                    'emotion_sentiment': {}
                }

            # Считаем количество позитивных и негативных записей[cite: 1]
            cursor.execute("SELECT COUNT(*) FROM mood_entries WHERE polarity > 0.1")
            pos = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM mood_entries WHERE polarity < -0.1")
            neg = cursor.fetchone()[0]

            return {
                'total_analyzed': total,
                'average_polarity': round(avg_polarity or 0, 2),
                'positive_percentage': round((pos / total) * 100),
                'negative_percentage': round((neg / total) * 100),
                'emotion_sentiment': self.get_sentiment_by_emotions()  # Вызов доп. метода[cite: 1]
            }
        finally:
            conn.close()

    def get_sentiment_by_emotions(self):
        """Возвращает средний показатель настроения, сгруппированный по эмоциям"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            # Группируем по названию эмоции и считаем среднюю полярность[cite: 1]
            cursor.execute(
                "SELECT emotion, AVG(polarity) FROM mood_entries WHERE polarity IS NOT NULL GROUP BY emotion")
            return {row[0]: round(row[1], 2) for row in cursor.fetchall()}
        finally:
            conn.close()

    def init_database(self):
        """Инициализация базы данных и создание всех таблиц"""
        # Создаем директорию для бэкапов
        if not os.path.exists(self.backup_dir):
            os.makedirs(self.backup_dir)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Таблица записей настроения
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS mood_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                emotion VARCHAR(50) NOT NULL,
                description TEXT,
                polarity REAL,
                location VARCHAR(100),
                activity VARCHAR(100),
                people_with VARCHAR(200),
                intensity INTEGER CHECK(intensity >= 1 AND intensity <= 10),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица тегов
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(50) NOT NULL UNIQUE,
                color VARCHAR(7),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица связи записей и тегов
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS entry_tags (
                entry_id INTEGER,
                tag_id INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (entry_id, tag_id),
                FOREIGN KEY (entry_id) REFERENCES mood_entries(id) ON DELETE CASCADE,
                FOREIGN KEY (tag_id) REFERENCES tags(id) ON DELETE CASCADE
            )
        ''')

        # Таблица настроек
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS app_settings (
                key VARCHAR(100) PRIMARY KEY,
                value TEXT,
                value_type VARCHAR(20),
                category VARCHAR(50) DEFAULT 'general',
                description TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица категорий эмоций
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS emotion_categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(50) NOT NULL UNIQUE,
                color VARCHAR(7) NOT NULL,
                polarity_range_min REAL DEFAULT -1.0,
                polarity_range_max REAL DEFAULT 1.0,
                is_active BOOLEAN DEFAULT 1
            )
        ''')

        # Таблица для уведомлений
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title VARCHAR(200) NOT NULL,
                message TEXT,
                notification_type VARCHAR(50),
                scheduled_time DATETIME,
                is_recurring BOOLEAN DEFAULT 0,
                recurrence_pattern VARCHAR(50),
                is_active BOOLEAN DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Таблица для истории бэкапов
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS backup_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                backup_file VARCHAR(500) NOT NULL,
                file_size INTEGER,
                entry_count INTEGER,
                backup_type VARCHAR(50),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Вставка начальных данных
        self._insert_initial_data(cursor)

        conn.commit()
        conn.close()

    def _insert_initial_data(self, cursor):
        """Вставка начальных данных в базу"""
        # Эмоции
        emotions = [
            ('радость', '#FFD700', 0.3, 1.0),
            ('грусть', '#4169E1', -1.0, -0.1),
            ('злость', '#FF4500', -1.0, -0.5),
            ('спокойствие', '#32CD32', 0.0, 0.5),
            ('тревога', '#FF8C00', -0.8, -0.2),
            ('усталость', '#696969', -0.6, 0.0),
            ('задумчивость', '#8A2BE2', -0.3, 0.3)
        ]

        cursor.executemany('''
            INSERT OR IGNORE INTO emotion_categories (name, color, polarity_range_min, polarity_range_max)
            VALUES (?, ?, ?, ?)
        ''', emotions)

        # Настройки
        settings = [
            ('current_theme', 'light', 'string', 'ui', 'Текущая тема оформления'),
            ('language', 'ru', 'string', 'ui', 'Язык интерфейса'),
            ('auto_backup', '1', 'boolean', 'backup', 'Автоматическое резервное копирование'),
            ('backup_interval', '7', 'integer', 'backup', 'Интервал резервного копирования (дни)'),
            ('default_emotion', 'спокойствие', 'string', 'entries', 'Эмоция по умолчанию'),
            ('sentiment_analysis', '1', 'boolean', 'ai', 'Включить AI-анализ тональности'),
            ('notifications_enabled', '1', 'boolean', 'notifications', 'Включить уведомления'),
            ('reminder_time', '20:00', 'string', 'notifications', 'Время напоминания'),
            ('auto_export', '0', 'boolean', 'export', 'Автоматический экспорт'),
            ('color_calendar', '1', 'boolean', 'ui', 'Цветовой календарь'),
            ('weekly_review', '1', 'boolean', 'notifications', 'Еженедельный обзор')
        ]

        cursor.executemany('''
            INSERT OR IGNORE INTO app_settings (key, value, value_type, category, description)
            VALUES (?, ?, ?, ?, ?)
        ''', settings)

        # Стандартные уведомления
        default_notifications = [
            ('Ежедневное напоминание', 'Не забудьте добавить запись о вашем настроении!', 'reminder',
             f"{datetime.now().strftime('%Y-%m-%d')} 20:00:00", 1, 'daily'),
            ('Недельный обзор', 'Просмотрите вашу статистику за неделю', 'weekly_review',
             f"{datetime.now().strftime('%Y-%m-%d')} 19:00:00", 1, 'weekly')
        ]

        cursor.executemany('''
            INSERT OR IGNORE INTO notifications (title, message, notification_type, scheduled_time, is_recurring, recurrence_pattern)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', default_notifications)

        # Базовые теги
        default_tags = [
            ('работа', '#3498db'),
            ('дом', '#e74c3c'),
            ('отдых', '#2ecc71'),
            ('спорт', '#9b59b6'),
            ('друзья', '#f1c40f'),
            ('семья', '#e67e22'),
            ('здоровье', '#1abc9c')
        ]

        cursor.executemany('''
            INSERT OR IGNORE INTO tags (name, color)
            VALUES (?, ?)
        ''', default_tags)

    def create_mood_entry(self, emotion: str, description: str, intensity: int,
                          location: str = None, activity: str = None,
                          people_with: str = None, polarity: float = None,
                          tags: List[str] = None) -> int:
        """Создание новой записи настроения с улучшенной обработкой тегов"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Автоматический анализ тональности если не указан
            if polarity is None and description:
                polarity = self.analyze_sentiment(description)

            # Вставляем запись
            cursor.execute('''
                INSERT INTO mood_entries 
                (emotion, description, intensity, location, activity, people_with, polarity)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (emotion, description, intensity, location, activity, people_with, polarity))

            entry_id = cursor.lastrowid

            # Обработка тегов
            if tags:
                self._process_tags_for_entry(cursor, entry_id, tags)

            conn.commit()
            return entry_id

        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def _process_tags_for_entry(self, cursor, entry_id: int, tags: List[str]):
        """Обработка тегов для записи"""
        for tag_name in tags:
            tag_name = tag_name.strip()
            if not tag_name:
                continue

            # Ищем существующий тег
            cursor.execute('SELECT id FROM tags WHERE LOWER(name) = LOWER(?)', (tag_name,))
            tag_row = cursor.fetchone()

            if tag_row:
                tag_id = tag_row[0]
            else:
                # Создаем новый тег с автоматическим цветом
                color = self._generate_tag_color(tag_name)
                cursor.execute('INSERT INTO tags (name, color) VALUES (?, ?)', (tag_name, color))
                tag_id = cursor.lastrowid

            # Связываем тег с записью
            cursor.execute('INSERT OR IGNORE INTO entry_tags (entry_id, tag_id) VALUES (?, ?)',
                           (entry_id, tag_id))

    def _generate_tag_color(self, tag_name: str) -> str:
        """Генерация цвета для тега на основе его названия"""
        color_map = {
            'работа': '#3498db',
            'дом': '#e74c3c',
            'отдых': '#2ecc71',
            'спорт': '#9b59b6',
            'друзья': '#f1c40f',
            'семья': '#e67e22',
            'здоровье': '#1abc9c',
            'учеба': '#34495e',
            'творчество': '#e84393'
        }

        tag_lower = tag_name.lower()
        return color_map.get(tag_lower, '#95a5a6')  # Серый по умолчанию

    def get_entries(self, start_date: str = None, end_date: str = None,
                    emotion: str = None, limit: int = 100,
                    tags: List[str] = None) -> List[Dict]:
        """Получение записей с фильтрами"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        query = '''
            SELECT DISTINCT me.id, me.timestamp, me.emotion, me.description, 
                   me.polarity, me.location, me.activity, me.people_with, me.intensity
            FROM mood_entries me
            WHERE 1=1
        '''
        params = []

        if start_date:
            query += ' AND DATE(me.timestamp) >= ?'
            params.append(start_date)

        if end_date:
            query += ' AND DATE(me.timestamp) <= ?'
            params.append(end_date)

        if emotion and emotion != 'Все эмоции':
            query += ' AND me.emotion = ?'
            params.append(emotion)

        if tags:
            placeholders = ','.join('?' * len(tags))
            query += f'''
                AND me.id IN (
                    SELECT entry_id FROM entry_tags et 
                    JOIN tags t ON et.tag_id = t.id 
                    WHERE t.name IN ({placeholders})
                )
            '''
            params.extend(tags)

        query += ' ORDER BY me.timestamp DESC LIMIT ?'
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()

        # Получаем теги для каждой записи
        entries = []
        for row in rows:
            entry = dict(row)

            # Получаем теги для этой записи
            cursor.execute('''
                SELECT t.name FROM tags t
                JOIN entry_tags et ON t.id = et.tag_id
                WHERE et.entry_id = ?
            ''', (entry['id'],))

            entry_tags = [tag_row[0] for tag_row in cursor.fetchall()]
            entry['tags'] = entry_tags

            entries.append(entry)

        conn.close()
        return entries

    def get_detailed_statistics(self, period: str = 'week') -> Dict[str, Any]:
        """Детальная статистика с дополнительными метриками"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Определение периода
        period_days = {
            'week': 7,
            'month': 30,
            '3months': 90,
            'year': 365
        }

        days = period_days.get(period, 7)
        date_filter = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        # Основные метрики
        cursor.execute('''
            SELECT 
                COUNT(*) as total_entries,
                AVG(intensity) as avg_intensity,
                COUNT(DISTINCT emotion) as unique_emotions,
                COUNT(DISTINCT DATE(timestamp)) as active_days,
                MAX(intensity) as max_intensity,
                MIN(intensity) as min_intensity
            FROM mood_entries 
            WHERE timestamp >= ?
        ''', (date_filter,))

        general_stats = cursor.fetchone()

        # Распределение по времени суток
        cursor.execute('''
            SELECT 
                CASE 
                    WHEN CAST(strftime('%H', timestamp) AS INTEGER) BETWEEN 5 AND 11 THEN 'утро'
                    WHEN CAST(strftime('%H', timestamp) AS INTEGER) BETWEEN 12 AND 17 THEN 'день'
                    WHEN CAST(strftime('%H', timestamp) AS INTEGER) BETWEEN 18 AND 23 THEN 'вечер'
                    ELSE 'ночь'
                END as time_of_day,
                COUNT(*) as count,
                AVG(intensity) as avg_intensity
            FROM mood_entries 
            WHERE timestamp >= ?
            GROUP BY time_of_day
            ORDER BY count DESC
        ''', (date_filter,))

        time_stats = cursor.fetchall()

        conn.close()

        return {
            'period': period,
            'total_entries': general_stats[0] if general_stats else 0,
            'avg_intensity': round(general_stats[1], 2) if general_stats and general_stats[1] else 0,
            'unique_emotions': general_stats[2] if general_stats else 0,
            'active_days': general_stats[3] if general_stats else 0,
            'max_intensity': general_stats[4] if general_stats else 0,
            'min_intensity': general_stats[5] if general_stats else 0,
            'time_distribution': time_stats
        }

    def get_emotion_distribution(self, period: str = 'all') -> Dict[str, int]:
        """Распределение эмоций за период с исправленным фильтром дат"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = 'SELECT emotion, COUNT(*) as count FROM mood_entries'
        params = []

        if period != 'all':
            # Используем date('now', '-X days') для надежности SQLite
            if period == 'week':
                query += " WHERE timestamp >= date('now', '-7 days')"
            elif period == 'month':
                query += " WHERE timestamp >= date('now', '-30 days')"

        query += ' GROUP BY emotion ORDER BY count DESC'

        cursor.execute(query, params)
        distribution = {row[0]: row[1] for row in cursor.fetchall()}
        conn.close()
        return distribution

    def search_entries(self, query: str) -> List[Dict]:
        """Поиск записей по тексту"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        search_pattern = f'%{query}%'
        cursor.execute('''
            SELECT id, timestamp, emotion, description, polarity, 
                   location, activity, people_with, intensity
            FROM mood_entries 
            WHERE description LIKE ? OR location LIKE ? OR activity LIKE ? OR people_with LIKE ?
            ORDER BY timestamp DESC
        ''', (search_pattern, search_pattern, search_pattern, search_pattern))

        rows = cursor.fetchall()
        entries = [dict(row) for row in rows]
        conn.close()

        return entries

    def export_to_csv(self, file_path: str, entries: List[Dict] = None) -> bool:
        """Экспорт данных в CSV"""
        try:
            if not entries:
                entries = self.get_entries(limit=10000)  # Большой лимит для экспорта

            with open(file_path, 'w', newline='', encoding='utf-8') as csvfile:
                if entries:
                    fieldnames = entries[0].keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(entries)
            return True
        except Exception as e:
            print(f"Export error: {e}")
            return False

    def get_settings(self) -> Dict[str, Any]:
        """Получение всех настроек"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('SELECT key, value, value_type FROM app_settings')
        settings = {}

        for key, value, value_type in cursor.fetchall():
            if value_type == 'integer':
                settings[key] = int(value)
            elif value_type == 'boolean':
                settings[key] = bool(int(value))
            else:
                settings[key] = value

        conn.close()
        return settings

    def update_setting(self, key: str, value: Any) -> bool:
        """Обновление настройки"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute('''
                UPDATE app_settings 
                SET value = ?, updated_at = CURRENT_TIMESTAMP
                WHERE key = ?
            ''', (str(value), key))

            conn.commit()
            return True
        except Exception as e:
            print(f"Update setting error: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()

    def create_backup(self) -> Dict[str, Any]:
        """Создание резервной копии базы данных"""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_file = os.path.join(self.backup_dir, f'mood_tracker_backup_{timestamp}.db')

            # Копируем файл базы данных
            shutil.copy2(self.db_path, backup_file)

            # Получаем статистику
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM mood_entries')
            entry_count = cursor.fetchone()[0]
            conn.close()

            # Сохраняем информацию о бэкапе
            file_size = os.path.getsize(backup_file)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO backup_history (backup_file, file_size, entry_count, backup_type)
                VALUES (?, ?, ?, ?)
            ''', (backup_file, file_size, entry_count, 'manual'))
            conn.commit()
            conn.close()

            # Автоматическая очистка старых бэкапов
            self.cleanup_old_backups()

            return {
                'success': True,
                'backup_file': backup_file,
                'file_size': file_size,
                'entry_count': entry_count,
                'timestamp': timestamp
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }

    def cleanup_old_backups(self, keep_count: int = 10):
        """Очистка старых бэкапов"""
        try:
            if not os.path.exists(self.backup_dir):
                return

            backups = []
            for file in os.listdir(self.backup_dir):
                if file.startswith('mood_tracker_backup_') and file.endswith('.db'):
                    file_path = os.path.join(self.backup_dir, file)
                    backups.append((file_path, os.path.getctime(file_path)))

            # Сортируем по дате создания (новые первыми)
            backups.sort(key=lambda x: x[1], reverse=True)

            # Удаляем старые бэкапы
            for backup_path, _ in backups[keep_count:]:
                os.remove(backup_path)

        except Exception as e:
            print(f"Backup cleanup error: {e}")

    def get_backup_history(self) -> List[Dict]:
        """Получение истории бэкапов"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM backup_history 
            ORDER BY created_at DESC
        ''')

        backups = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return backups

    def restore_backup(self, backup_file: str) -> bool:
        """Восстановление из резервной копии"""
        try:
            # Закрываем все соединения с БД
            if hasattr(self, 'conn'):
                self.conn.close()

            # Создаем резервную копию текущей БД
            temp_backup = f"temp_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
            shutil.copy2(self.db_path, temp_backup)

            # Заменяем текущую БД на бэкап
            shutil.copy2(backup_file, self.db_path)

            # Удаляем временную копию
            os.remove(temp_backup)

            return True
        except Exception as e:
            print(f"Restore error: {e}")
            return False

    def get_calendar_data(self, year: int, month: int) -> Dict[str, Any]:
        """Получение данных для цветового календаря"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        start_date = f"{year}-{month:02d}-01"
        if month == 12:
            end_date = f"{year + 1}-01-01"
        else:
            end_date = f"{year}-{month + 1:02d}-01"

        cursor.execute('''
            SELECT 
                DATE(timestamp) as date,
                emotion,
                AVG(intensity) as avg_intensity,
                COUNT(*) as entry_count
            FROM mood_entries 
            WHERE timestamp >= ? AND timestamp < ?
            GROUP BY DATE(timestamp), emotion
            ORDER BY date
        ''', (start_date, end_date))

        rows = cursor.fetchall()
        conn.close()

        # Формируем данные для календаря
        calendar_data = {}
        emotion_colors = {
            'радость': '#FFD700',
            'грусть': '#4169E1',
            'злость': '#FF4500',
            'спокойствие': '#32CD32',
            'тревога': '#FF8C00',
            'усталость': '#696969',
            'задумчивость': '#8A2BE2'
        }

        for date_str, emotion, avg_intensity, entry_count in rows:
            if date_str not in calendar_data:
                calendar_data[date_str] = {
                    'emotions': [],
                    'primary_emotion': emotion,
                    'color': emotion_colors.get(emotion, '#CCCCCC'),
                    'intensity': avg_intensity,
                    'entry_count': entry_count
                }
            else:
                calendar_data[date_str]['emotions'].append(emotion)
                # Обновляем основную эмоцию если интенсивность выше
                if avg_intensity > calendar_data[date_str]['intensity']:
                    calendar_data[date_str]['primary_emotion'] = emotion
                    calendar_data[date_str]['color'] = emotion_colors.get(emotion, '#CCCCCC')
                    calendar_data[date_str]['intensity'] = avg_intensity

        return calendar_data

    def get_notifications(self) -> List[Dict]:
        """Получение активных уведомлений"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM notifications 
            WHERE is_active = 1
            ORDER BY scheduled_time
        ''')

        notifications = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return notifications

    def create_notification(self, title: str, message: str, notification_type: str,
                            scheduled_time: str, is_recurring: bool = False,
                            recurrence_pattern: str = None) -> int:
        """Создание нового уведомления"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO notifications 
            (title, message, notification_type, scheduled_time, is_recurring, recurrence_pattern)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (title, message, notification_type, scheduled_time, is_recurring, recurrence_pattern))

        notification_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return notification_id

    def get_all_tags(self) -> List[Dict]:
        """Получение всех тегов"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM tags ORDER BY name')
        tags = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return tags

    def delete_entry(self, entry_id: int) -> bool:
        """Удаление записи"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute('DELETE FROM mood_entries WHERE id = ?', (entry_id,))
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            conn.rollback()
            print(f"Delete error: {e}")
            return False
        finally:
            conn.close()

    def seed_random_data(self, count: int = 30):
        import random

        emotions_pool = [
            ('радость', 'Прекрасный день, много продуктивной работы и общения.', 8, ['работа', 'друзья']),
            ('грусть', 'Чувствую себя немного одиноко сегодня.', 3, ['дом']),
            ('спокойствие', 'Медитация и чтение книги помогли расслабиться.', 6, ['отдых', 'здоровье']),
            ('злость', 'Пробки на дорогах и дедлайны выводят из себя.', 4, ['работа', 'спорт']),
            ('тревога', 'Беспокоюсь о завтрашней презентации.', 5, ['работа', 'учеба']),
            ('усталость', 'Нужен долгий сон, сил совсем не осталось.', 2, ['отдых']),
            ('задумчивость', 'Размышляю о планах на будущий год.', 7, ['творчество', 'дом'])
        ]

        locations = ['Дом', 'Офис', 'Парк', 'Кафе', 'Спортзал']
        activities = ['Работа', 'Прогулка', 'Чтение', 'Спорт', 'Сон']

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            for i in range(count):
                # Генерируем дату в прошлом (от сегодня назад)
                date_offset = datetime.now() - timedelta(days=random.randint(0, count),
                                                         hours=random.randint(0, 23))
                timestamp = date_offset.strftime('%Y-%m-%d %H:%M:%S')

                emotion_data = random.choice(emotions_pool)

                # Вставляем запись напрямую через SQL, чтобы контролировать timestamp
                cursor.execute('''
                    INSERT INTO mood_entries 
                    (timestamp, emotion, description, intensity, location, activity, polarity)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    timestamp,
                    emotion_data[0],
                    emotion_data[1],
                    random.randint(max(1, emotion_data[2] - 2), min(10, emotion_data[2] + 2)),
                    random.choice(locations),
                    random.choice(activities),
                    self.analyze_sentiment(emotion_data[1])
                ))

                entry_id = cursor.lastrowid
                self._process_tags_for_entry(cursor, entry_id, emotion_data[3])

            conn.commit()
            print(f"✅ База данных успешно наполнена: {count} записей добавлено.")
        except Exception as e:
            conn.rollback()
            print(f"❌ Ошибка при наполнении БД: {e}")
        finally:
            conn.close()