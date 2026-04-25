import sys
import os
from collections import defaultdict
from PySide6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                               QWidget, QPushButton, QLabel, QTextEdit, QComboBox,
                               QListWidget, QCalendarWidget, QTabWidget, QLineEdit,
                               QMessageBox, QSplitter, QFrame, QProgressBar, QSlider,
                               QFormLayout, QGroupBox, QDateEdit, QCheckBox, QInputDialog,
                               QScrollArea)
from PySide6.QtCore import Qt, QDate, QDateTime, QEvent, QThread, Signal
from PySide6.QtGui import QFont, QPalette, QColor, QTextCursor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from export import export_to_csv, export_to_json, backup_database, export_summary_report

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from database import DatabaseManager
    DATABASE_AVAILABLE = True
except ImportError as e:
    print(f"DatabaseManager not found: {e}")
    DATABASE_AVAILABLE = False


# ─── Фоновый поток для запросов к Groq ───────────────────────────────────────
class AIWorker(QThread):
    """Поток для запросов к Groq AI с фолбэком на YandexGPT"""
    response_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, api_key: str, messages: list, system_prompt: str,
                 yandex_api_key: str = '', yandex_folder_id: str = ''):
        super().__init__()
        self.api_key          = api_key
        self.messages         = messages
        self.system_prompt    = system_prompt
        self.yandex_api_key   = yandex_api_key
        self.yandex_folder_id = yandex_folder_id

    def run(self):
        # ── Попытка 1: Groq ──────────────────────────────────────────────────
        if self.api_key:
            try:
                import requests
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type":  "application/json"
                    },
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [
                            {"role": "system", "content": self.system_prompt}
                        ] + self.messages,
                        "max_tokens":  1024,
                        "temperature": 0.8
                    },
                    timeout=60
                )
                print(f"[Yandex] HTTP {resp.status_code}")
                print(f"[Yandex] Ответ: {resp.text}")
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                self.response_ready.emit(text)
                return  # успех — выходим
            except Exception as groq_err:
                print(f"[Groq] Ошибка: {groq_err} — переключаюсь на YandexGPT")

        # ── Попытка 2: Cohere Trial (фолбэк, бесплатно) ──────────────────────────
        cohere_key = os.environ.get('COHERE_API_KEY', '')
        if cohere_key:
            try:
                import requests

                chat_history = []
                for m in self.messages[:-1]:
                    chat_history.append({
                        "role": "USER" if m["role"] == "user" else "CHATBOT",
                        "message": m["content"]
                    })

                last_message = self.messages[-1]["content"] if self.messages else ""

                resp = requests.post(
                    "https://api.cohere.com/v1/chat",
                    headers={
                        "Authorization": f"Bearer {cohere_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": "command-r-plus",
                        "message": last_message,
                        "chat_history": chat_history,
                        "preamble": self.system_prompt,
                        "temperature": 0.8,
                        "max_tokens": 1024
                    },
                    timeout=60
                )
                resp.raise_for_status()
                text = resp.json()["text"]
                self.response_ready.emit(text)
                return
            except Exception as cohere_err:
                self.error_occurred.emit(f"Groq и Cohere недоступны: {cohere_err}")
                return

        self.error_occurred.emit(
            "Нет доступного AI. Проверьте GROQ_API_KEY или COHERE_API_KEY в .env"
        )

        self.error_occurred.emit("Нет доступного AI. Проверьте ключи в .env")
        # ── Оба недоступны ───────────────────────────────────────────────────
        self.error_occurred.emit(
            "Нет доступного AI. Проверьте GROQ_API_KEY или "
            "добавьте YANDEX_API_KEY + YANDEX_FOLDER_ID в .env"
        )


# ─── Виджет matplotlib ─────────────────────────────────────────────────────────
class MoodChart(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        if parent:
            self.setParent(parent)


# ─── Главное окно ──────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.db = None
        self.therapy_history = []
        self.therapy_user_context = ''
        self.ai_worker = None
        self._current_theme = 'light'
        self._current_language = 'ru'

        # БД
        try:
            from database import DatabaseManager
            self.db = DatabaseManager()
            print("База данных успешно подключена из database.py")
        except ImportError:
            print("ОШИБКА: Файл database.py не найден!")
        except Exception as e:
            print(f"Ошибка при инициализации БД: {e}")

        # Groq клиент
        self._init_groq_client()

        # UI
        self.init_ui()

        # Данные
        if self.db:
            try:
                self.load_initial_data()
                self.update_charts()
            except Exception as e:
                print(f"Ошибка при первичной загрузке данных: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # Groq
    # ──────────────────────────────────────────────────────────────────────────
    def _init_groq_client(self):
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
        if os.path.exists(env_path):
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if '=' in line and not line.startswith('#'):
                        k, v = line.split('=', 1)
                        os.environ[k.strip()] = v.strip()

        self.groq_api_key = os.environ.get('GROQ_API_KEY', '')
        self.yandex_api_key = os.environ.get('YANDEX_API_KEY', '')
        self.yandex_folder_id = os.environ.get('YANDEX_FOLDER_ID', '')

        self.ai_client_available = bool(self.groq_api_key or self.yandex_api_key)

        if self.groq_api_key:
            print(f"✅ Groq подключён ({self.groq_api_key[:8]}...)")
        self.cohere_api_key = os.environ.get('COHERE_API_KEY', '')
        if self.cohere_api_key:
            print(f"✅ Cohere фолбэк готов")

        self.ai_client_available = bool(
            self.groq_api_key or self.yandex_api_key or self.cohere_api_key
        )
        if not self.ai_client_available:
            print("⚠️ Нет ни одного AI-ключа в .env")

    # ──────────────────────────────────────────────────────────────────────────
    # init_ui
    # ──────────────────────────────────────────────────────────────────────────
    def init_ui(self):
        self.setWindowTitle('MoodTracker — Эмоциональный дневник')
        self.setGeometry(100, 100, 1400, 900)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        self.create_sidebar(main_layout)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        self.create_main_area(splitter)
        self.create_quick_input(splitter)

        splitter.setSizes([200, 800, 300])

    # ──────────────────────────────────────────────────────────────────────────
    # Sidebar
    # ──────────────────────────────────────────────────────────────────────────
    def create_sidebar(self, main_layout):
        sidebar = QFrame()
        sidebar.setFrameShape(QFrame.StyledPanel)
        sidebar.setMinimumWidth(180)
        sidebar.setMaximumWidth(220)
        sidebar_layout = QVBoxLayout(sidebar)

        logo = QLabel('🎯 MoodTracker')
        logo.setFont(QFont('Arial', 16, QFont.Bold))
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet('padding: 15px; color: #2c3e50;')
        sidebar_layout.addWidget(logo)
        sidebar_layout.addSpacing(10)

        self.nav_buttons_data = [
            ('📊 Дашборд',       self.show_dashboard),
            ('📅 Календарь',     self.show_calendar),
            ('📝 Все записи',    self.show_entries),
            ('📈 Статистика',    self.show_statistics),
            ('🤖 AI-анализ',     self.show_ai_analysis),
            ('🧠 Психотерапия',  self.show_therapy),
            ('⚙️ Настройки',    self.show_settings),
        ]

        self.nav_btn_widgets = []
        for text, slot in self.nav_buttons_data:
            btn = QPushButton(text)
            btn.setMinimumHeight(45)
            btn.setFont(QFont('Arial', 11))
            btn.setStyleSheet('''
                QPushButton {
                    text-align: left; padding: 10px 15px;
                    border: none; border-radius: 5px;
                    background-color: #f8f9fa;
                }
                QPushButton:hover { background-color: #e9ecef; }
            ''')
            btn.clicked.connect(slot)
            sidebar_layout.addWidget(btn)
            self.nav_btn_widgets.append(btn)

        sidebar_layout.addStretch()

        stats_group = QGroupBox("Сегодня")
        stats_layout = QVBoxLayout(stats_group)
        self.today_stats = QLabel("Записей: 0")
        self.today_stats.setFont(QFont('Arial', 10))
        stats_layout.addWidget(self.today_stats)
        sidebar_layout.addWidget(stats_group)

        main_layout.addWidget(sidebar)

    # ──────────────────────────────────────────────────────────────────────────
    # Main area + tabs
    # ──────────────────────────────────────────────────────────────────────────
    def create_main_area(self, splitter):
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)

        self.tabs = QTabWidget()

        self.dashboard_tab = self.create_dashboard_tab()
        self.tabs.addTab(self.dashboard_tab, "📊 Дашборд")

        self.calendar_tab = self.create_calendar_tab()
        self.tabs.addTab(self.calendar_tab, "📅 Календарь")

        self.entries_tab = self.create_entries_tab()
        self.tabs.addTab(self.entries_tab, "📝 Записи")

        self.stats_tab = self.create_stats_tab()
        self.tabs.addTab(self.stats_tab, "📈 Статистика")

        self.ai_tab = self.create_ai_analysis_tab()
        self.tabs.addTab(self.ai_tab, "🤖 AI-анализ")

        self.therapy_tab = self.create_therapy_tab()
        self.tabs.addTab(self.therapy_tab, "🧠 Психотерапия")

        self.settings_tab = self.create_settings_tab()
        self.tabs.addTab(self.settings_tab, "⚙️ Настройки")

        main_layout.addWidget(self.tabs)
        splitter.addWidget(main_widget)

    # ──────────────────────────────────────────────────────────────────────────
    # Dashboard tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_dashboard_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        welcome = QLabel('Добро пожаловать в MoodTracker!')
        welcome.setFont(QFont('Arial', 20, QFont.Bold))
        welcome.setAlignment(Qt.AlignCenter)
        welcome.setStyleSheet('color: #2c3e50; padding: 20px;')
        layout.addWidget(welcome)

        stats_frame = QFrame()
        stats_frame.setFrameShape(QFrame.StyledPanel)
        stats_layout = QHBoxLayout(stats_frame)

        self.stats_widgets = {}
        stats_data = [
            ('today_count', 'Сегодня',          '0 записей'),
            ('week_count',  'За неделю',         '0 записей'),
            ('avg_mood',    'Среднее настроение','0/10'),
            ('top_emotion', 'Частая эмоция',     'Недостаточно данных'),
        ]
        for key, title, default_value in stats_data:
            sw = QWidget()
            sl = QVBoxLayout(sw)
            st = QLabel(title)
            st.setFont(QFont('Arial', 11))
            sv = QLabel(default_value)
            sv.setFont(QFont('Arial', 16, QFont.Bold))
            sv.setStyleSheet('color: #3498db;')
            sl.addWidget(st)
            sl.addWidget(sv)
            stats_layout.addWidget(sw)
            self.stats_widgets[key] = sv

        layout.addWidget(stats_frame)

        charts_layout = QHBoxLayout()

        weekly_group = QGroupBox("Настроение за неделю")
        weekly_layout = QVBoxLayout(weekly_group)
        self.weekly_chart = MoodChart(width=6, height=4)
        weekly_layout.addWidget(self.weekly_chart)
        charts_layout.addWidget(weekly_group)

        # Дашборд: горизонтальная гистограмма топ-5 эмоций за 7 дней
        emotion_group = QGroupBox("Топ эмоций за неделю")
        emotion_layout = QVBoxLayout(emotion_group)
        self.emotion_chart = MoodChart(width=5, height=4)
        emotion_layout.addWidget(self.emotion_chart)
        charts_layout.addWidget(emotion_group)

        layout.addLayout(charts_layout)

        recent_group = QGroupBox("Последние записи")
        recent_layout = QVBoxLayout(recent_group)
        self.recent_entries = QListWidget()
        recent_layout.addWidget(self.recent_entries)
        layout.addWidget(recent_group)

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Calendar tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_calendar_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        calendar_group = QGroupBox("Календарь настроения")
        calendar_layout = QVBoxLayout(calendar_group)
        self.calendar = QCalendarWidget()
        self.calendar.setGridVisible(True)
        self.calendar.clicked.connect(self.on_date_selected)
        calendar_layout.addWidget(self.calendar)
        layout.addWidget(calendar_group)

        entries_group = QGroupBox("Записи выбранной даты")
        entries_layout = QVBoxLayout(entries_group)
        self.date_entries = QListWidget()
        entries_layout.addWidget(self.date_entries)
        layout.addWidget(entries_group)

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Entries tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_entries_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        filter_group = QGroupBox("Фильтры и поиск")
        filter_layout = QHBoxLayout(filter_group)

        filter_layout.addWidget(QLabel('Эмоция:'))
        self.filter_emotion = QComboBox()
        self.filter_emotion.addItems(['Все эмоции', 'радость', 'грусть', 'злость',
                                      'спокойствие', 'тревога', 'усталость', 'задумчивость'])
        filter_layout.addWidget(self.filter_emotion)

        filter_layout.addWidget(QLabel('Дата с:'))
        self.date_from = QDateEdit()
        self.date_from.setDate(QDate.currentDate().addDays(-30))
        filter_layout.addWidget(self.date_from)

        filter_layout.addWidget(QLabel('по:'))
        self.date_to = QDateEdit()
        self.date_to.setDate(QDate.currentDate())
        filter_layout.addWidget(self.date_to)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('Поиск по описанию, месту, деятельности...')
        filter_layout.addWidget(self.search_input)

        search_btn = QPushButton('Поиск')
        search_btn.clicked.connect(self.search_entries)
        filter_layout.addWidget(search_btn)

        layout.addWidget(filter_group)

        entries_group = QGroupBox("Записи настроения")
        entries_layout = QVBoxLayout(entries_group)
        self.entries_list = QListWidget()
        self.entries_list.itemDoubleClicked.connect(self.view_entry_details)
        entries_layout.addWidget(self.entries_list)

        btn_layout = QHBoxLayout()
        export_btn = QPushButton('Экспорт в CSV')
        export_btn.clicked.connect(self.export_entries)
        btn_layout.addWidget(export_btn)

        delete_btn = QPushButton('Удалить выбранное')
        delete_btn.clicked.connect(self.delete_entry)
        btn_layout.addWidget(delete_btn)

        btn_layout.addStretch()
        entries_layout.addLayout(btn_layout)
        layout.addWidget(entries_group)

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Statistics tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_stats_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        period_layout = QHBoxLayout()
        period_layout.addWidget(QLabel('Период:'))
        self.period_combo = QComboBox()
        self.period_combo.addItems(['Неделя', 'Месяц', '3 месяца', 'Год'])
        self.period_combo.currentTextChanged.connect(self.update_statistics)
        period_layout.addWidget(self.period_combo)
        period_layout.addStretch()
        layout.addLayout(period_layout)

        # Тренд — реальные данные из БД
        trend_group = QGroupBox("Тренд настроения (по дням)")
        trend_layout = QVBoxLayout(trend_group)
        self.trend_chart = MoodChart(width=7, height=4)
        trend_layout.addWidget(self.trend_chart)
        layout.addWidget(trend_group)

        charts_layout = QHBoxLayout()

        # Распределение эмоций — круговая за выбранный период
        dist_group = QGroupBox("Распределение эмоций за период")
        dist_layout = QVBoxLayout(dist_group)
        self.distribution_chart = MoodChart(width=5, height=4)
        dist_layout.addWidget(self.distribution_chart)
        charts_layout.addWidget(dist_group)

        # Интенсивность по эмоциям — столбчатая реальная
        intensity_group = QGroupBox("Средняя интенсивность по эмоциям")
        intensity_layout = QVBoxLayout(intensity_group)
        self.intensity_chart = MoodChart(width=5, height=4)
        intensity_layout.addWidget(self.intensity_chart)
        charts_layout.addWidget(intensity_group)

        layout.addLayout(charts_layout)

        export_layout = QHBoxLayout()
        self.btn_export_data = QPushButton("📤 Экспорт данных")
        self.btn_backup     = QPushButton("💾 Резервная копия")
        self.btn_summary    = QPushButton("📈 Экспорт отчёта")

        btn_style = """
            QPushButton {
                background-color: #4CAF50; color: white;
                border-radius: 10px; font-weight: bold; padding: 6px;
                min-height: 40px;
            }
            QPushButton:hover { background-color: #45A049; }
        """
        for btn in (self.btn_export_data, self.btn_backup, self.btn_summary):
            btn.setStyleSheet(btn_style)
            export_layout.addWidget(btn)

        self.btn_export_data.clicked.connect(self.handle_export_data)
        self.btn_backup.clicked.connect(self.handle_backup)
        self.btn_summary.clicked.connect(self.handle_summary_export)

        layout.addLayout(export_layout)
        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # AI Analysis tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_ai_analysis_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        title = QLabel('🤖 AI-анализ тональности')
        title.setFont(QFont('Arial', 16, QFont.Bold))
        layout.addWidget(title)

        try:
            if (DATABASE_AVAILABLE and self.db and
                    hasattr(self.db, 'analyze_sentiment') and
                    callable(getattr(self.db, 'analyze_sentiment'))):
                ai_status = QLabel("✅ AI-анализ доступен")
                ai_status.setStyleSheet("color: #27ae60;")
                self.ai_available = True
            else:
                raise AttributeError("AI functions not available")
        except Exception as e:
            ai_status = QLabel("❌ AI-анализ недоступен")
            ai_status.setStyleSheet("color: #e74c3c;")
            self.ai_available = False

        layout.addWidget(ai_status)

        stats_group = QGroupBox("Статистика анализа")
        stats_layout = QHBoxLayout(stats_group)

        self.sentiment_stats = {}
        for key, title_text, default in [
            ('analyzed_count', 'Проанализировано', '0 записей'),
            ('avg_polarity',   'Средняя тональность', '0.0'),
            ('positive_pct',   'Позитивных', '0%'),
            ('negative_pct',   'Негативных', '0%'),
        ]:
            sw = QWidget()
            sl = QVBoxLayout(sw)
            sl.addWidget(QLabel(title_text))
            sv = QLabel(default)
            sv.setFont(QFont('Arial', 12, QFont.Bold))
            sl.addWidget(sv)
            stats_layout.addWidget(sw)
            self.sentiment_stats[key] = sv

        layout.addWidget(stats_group)

        ctrl = QHBoxLayout()
        analyze_btn = QPushButton('🔄 Проанализировать все записи')
        analyze_btn.clicked.connect(self.run_batch_analysis)
        ctrl.addWidget(analyze_btn)

        test_btn = QPushButton('🧪 Тестовый анализ')
        test_btn.clicked.connect(self.test_sentiment_analysis)
        ctrl.addWidget(test_btn)
        ctrl.addStretch()
        layout.addLayout(ctrl)

        sg = QGroupBox("Визуализация тональности")
        sl2 = QVBoxLayout(sg)
        self.sentiment_chart = MoodChart(width=8, height=4)
        sl2.addWidget(self.sentiment_chart)
        layout.addWidget(sg)

        dg = QGroupBox("Тональность по эмоциям")
        dl = QVBoxLayout(dg)
        self.emotion_sentiment_list = QListWidget()
        dl.addWidget(self.emotion_sentiment_list)
        layout.addWidget(dg)

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Therapy tab — Groq
    # ──────────────────────────────────────────────────────────────────────────
    def create_therapy_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        title = QLabel('🧠 Психотерапевт AI (Groq / Llama-3.3)')
        title.setFont(QFont('Arial', 16, QFont.Bold))
        layout.addWidget(title)

        if self.ai_client_available:
            status_text  = "✅ Groq (Llama-3.3) подключён и готов к работе"
            status_color = "color: #27ae60;"
        else:
            status_text  = ("❌ Ключ не найден. Создайте файл  .env  рядом с main.py "
                            "и добавьте строку:  GROQ_API_KEY=ваш_ключ")
            status_color = "color: #e74c3c;"

        status = QLabel(status_text)
        status.setStyleSheet(status_color)
        status.setWordWrap(True)
        layout.addWidget(status)

        # Кнопки управления
        ctrl_group = QGroupBox("Управление сессией")
        ctrl_layout = QHBoxLayout(ctrl_group)

        load_btn = QPushButton("📊 Загрузить данные дневника")
        load_btn.clicked.connect(self.load_therapy_context)
        ctrl_layout.addWidget(load_btn)

        clear_btn = QPushButton("🗑️ Очистить диалог")
        clear_btn.clicked.connect(self.clear_therapy_chat)
        ctrl_layout.addWidget(clear_btn)

        self.context_status = QLabel("Данные не загружены")
        self.context_status.setStyleSheet("color: #7f8c8d;")
        ctrl_layout.addWidget(self.context_status)
        ctrl_layout.addStretch()

        layout.addWidget(ctrl_group)

        # Чат
        chat_group = QGroupBox("Диалог")
        chat_layout = QVBoxLayout(chat_group)

        self.therapy_chat = QTextEdit()
        self.therapy_chat.setReadOnly(True)
        self.therapy_chat.setMinimumHeight(370)
        self.therapy_chat.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a2e;
                color: #e0e0e0;
                border-radius: 8px;
                padding: 14px;
                font-size: 13px;
            }
        """)
        self.therapy_chat.setPlaceholderText(
            "Здесь появится ваш диалог с AI-психотерапевтом.\n\n"
            "1. Нажмите «Загрузить данные дневника» — AI изучит ваши записи.\n"
            "2. Задайте любой вопрос или поделитесь тем, что вас беспокоит."
        )
        chat_layout.addWidget(self.therapy_chat)
        layout.addWidget(chat_group)

        # Ввод
        input_layout = QHBoxLayout()

        self.therapy_input = QTextEdit()
        self.therapy_input.setMaximumHeight(80)
        self.therapy_input.setPlaceholderText(
            "Напишите сообщение... (Enter — отправить, Shift+Enter — перенос строки)"
        )
        self.therapy_input.installEventFilter(self)
        input_layout.addWidget(self.therapy_input)

        self.therapy_send_btn = QPushButton('➤ Отправить')
        self.therapy_send_btn.setMinimumHeight(80)
        self.therapy_send_btn.setMinimumWidth(120)
        self.therapy_send_btn.setStyleSheet("""
            QPushButton {
                background-color: #5865f2; color: white;
                border-radius: 8px; font-size: 14px; font-weight: bold;
            }
            QPushButton:hover    { background-color: #4752c4; }
            QPushButton:disabled { background-color: #555; color: #999; }
        """)
        self.therapy_send_btn.clicked.connect(self.send_therapy_message)
        input_layout.addWidget(self.therapy_send_btn)

        layout.addLayout(input_layout)

        # Инструкция по ключу
        hint = QLabel(
            "ℹ️  Как получить бесплатный ключ Groq: "
            "зайдите на  console.groq.com  → Sign Up → API Keys → Create Key. "
            "Вставьте ключ в файл  .env  как  GROQ_API_KEY=sk-xxxxxxxx"
        )
        hint.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Settings tab
    # ──────────────────────────────────────────────────────────────────────────
    def create_settings_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Внешний вид
        appearance_group = QGroupBox("Внешний вид")
        appearance_layout = QFormLayout(appearance_group)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(['Светлая', 'Темная'])
        self.theme_combo.currentTextChanged.connect(self.apply_theme)
        appearance_layout.addRow('Тема:', self.theme_combo)

        self.language_combo = QComboBox()
        self.language_combo.addItems(['Русский', 'English'])
        self.language_combo.currentTextChanged.connect(self.apply_language)
        appearance_layout.addRow('Язык:', self.language_combo)

        layout.addWidget(appearance_group)

        # Резервное копирование
        backup_group = QGroupBox("Резервное копирование")
        backup_layout = QFormLayout(backup_group)
        self.auto_backup = QCheckBox("Включить автоматическое резервное копирование")
        self.auto_backup.setChecked(True)
        backup_layout.addRow(self.auto_backup)
        layout.addWidget(backup_group)

        # AI
        ai_group = QGroupBox("AI-анализ тональности")
        ai_layout = QFormLayout(ai_group)
        self.sentiment_analysis = QCheckBox("Включить AI-анализ при сохранении записи")
        self.sentiment_analysis.setChecked(True)
        ai_layout.addRow(self.sentiment_analysis)
        layout.addWidget(ai_group)

        # Groq ключ
        ds_group = QGroupBox("Groq API (Психотерапевт)")
        ds_layout = QFormLayout(ds_group)

        self.groq_key_input = QLineEdit()
        self.groq_key_input.setEchoMode(QLineEdit.Password)
        self.groq_key_input.setPlaceholderText("gsk_xxxxxxxxxxxxxxxx")
        if self.groq_api_key:
            self.groq_key_input.setText(self.groq_api_key)
        ds_layout.addRow("API Key:", self.groq_key_input)

        save_key_btn = QPushButton("💾 Сохранить ключ в .env")
        save_key_btn.clicked.connect(self.save_groq_key)
        ds_layout.addRow(save_key_btn)

        hint = QLabel("console.groq.com → Sign Up → API Keys → Create Key (бесплатно)")
        hint.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        ds_layout.addRow(hint)

        layout.addWidget(ds_group)

        # Кнопки
        btn_layout = QHBoxLayout()

        save_btn = QPushButton('💾 Сохранить настройки')
        save_btn.setMinimumHeight(40)
        save_btn.setStyleSheet('''
            QPushButton { background-color: #27ae60; color: white;
                          border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #219a52; }
        ''')
        save_btn.clicked.connect(self.save_settings)
        btn_layout.addWidget(save_btn)

        reset_btn = QPushButton('🔄 Сбросить к умолчаниям')
        reset_btn.setMinimumHeight(40)
        reset_btn.setStyleSheet('''
            QPushButton { background-color: #e74c3c; color: white;
                          border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #c0392b; }
        ''')
        reset_btn.clicked.connect(self.reset_settings)
        btn_layout.addWidget(reset_btn)

        layout.addLayout(btn_layout)
        layout.addStretch()

        # Загружаем текущие настройки
        if self.db:
            try:
                self.load_settings_data()
            except Exception as e:
                print(f"Ошибка загрузки настроек: {e}")

        return widget

    # ──────────────────────────────────────────────────────────────────────────
    # Quick input panel
    # ──────────────────────────────────────────────────────────────────────────
    def create_quick_input(self, splitter):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        title = QLabel('➕ Новая запись')
        layout.addWidget(title)

        input_form = QFormLayout()

        self.quick_emotion = QComboBox()
        emotions = ['радость', 'грусть', 'злость', 'спокойствие',
                    'тревога', 'усталость', 'задумчивость']
        self.quick_emotion.addItems(emotions)
        input_form.addRow('Эмоция:', self.quick_emotion)

        intensity_layout = QHBoxLayout()
        self.quick_intensity = QSlider(Qt.Horizontal)
        self.quick_intensity.setMinimum(1)
        self.quick_intensity.setMaximum(10)
        self.quick_intensity.setValue(5)
        self.intensity_label = QLabel('5')
        intensity_layout.addWidget(self.quick_intensity)
        intensity_layout.addWidget(self.intensity_label)
        self.quick_intensity.valueChanged.connect(lambda v: self.intensity_label.setText(str(v)))
        input_form.addRow('Интенсивность:', intensity_layout)

        self.quick_description = QTextEdit()
        self.quick_description.setMaximumHeight(120)
        self.quick_description.setPlaceholderText(
            'Опишите ваше состояние, мысли, что повлияло на настроение...')
        input_form.addRow('Описание:', self.quick_description)

        self.quick_location = QLineEdit()
        self.quick_location.setPlaceholderText('Где вы находитесь?')
        input_form.addRow('Место:', self.quick_location)

        self.quick_activity = QLineEdit()
        self.quick_activity.setPlaceholderText('Чем занимаетесь?')
        input_form.addRow('Деятельность:', self.quick_activity)

        self.quick_people = QLineEdit()
        self.quick_people.setPlaceholderText('С кем вы?')
        input_form.addRow('Люди рядом:', self.quick_people)

        layout.addLayout(input_form)

        self.save_entry_btn = QPushButton('💾 Сохранить запись')
        self.save_entry_btn.setMinimumHeight(50)
        self.save_entry_btn.setStyleSheet('''
            QPushButton {
                background-color: #27ae60; color: white; border: none;
                padding: 12px; font-size: 14px; font-weight: bold; border-radius: 8px;
            }
            QPushButton:hover   { background-color: #219a52; }
            QPushButton:pressed { background-color: #1e8749; }
        ''')
        self.save_entry_btn.clicked.connect(self.save_quick_entry)
        layout.addWidget(self.save_entry_btn)

        layout.addStretch()
        splitter.addWidget(widget)

    # ──────────────────────────────────────────────────────────────────────────
    # Event filter — Enter в поле therapy_input
    # ──────────────────────────────────────────────────────────────────────────
    def eventFilter(self, obj, event):
        if hasattr(self, 'therapy_input') and obj is self.therapy_input:
            if event.type() == QEvent.KeyPress:
                if (event.key() == Qt.Key_Return and
                        not (event.modifiers() & Qt.ShiftModifier)):
                    self.send_therapy_message()
                    return True
        return super().eventFilter(obj, event)

    # ──────────────────────────────────────────────────────────────────────────
    # Тема
    # ──────────────────────────────────────────────────────────────────────────
    def apply_theme(self, theme_text: str = None):
        if theme_text is None:
            theme_text = self.theme_combo.currentText() if hasattr(self, 'theme_combo') else 'Светлая'

        self._current_theme = 'dark' if theme_text == 'Темная' else 'light'

        if self._current_theme == 'dark':
            self.setStyleSheet('''
                QMainWindow, QWidget   { background-color: #2b2b2b; color: #f0f0f0; }
                QGroupBox              { border: 1px solid #555; border-radius: 5px;
                                         margin-top: 8px; color: #f0f0f0; }
                QGroupBox::title       { subcontrol-origin: margin; left: 8px; }
                QTabWidget::pane       { border: 1px solid #555; }
                QTabBar::tab           { background: #3c3c3c; color: #f0f0f0;
                                         padding: 8px 16px; border-radius: 4px; }
                QTabBar::tab:selected  { background: #4a9eff; color: white; }
                QPushButton            { background-color: #3c3c3c; color: #f0f0f0;
                                         border: 1px solid #666; border-radius: 4px; padding: 6px; }
                QPushButton:hover      { background-color: #4a4a4a; }
                QListWidget, QTextEdit, QLineEdit, QComboBox, QDateEdit {
                    background-color: #3c3c3c; color: #f0f0f0;
                    border: 1px solid #666; border-radius: 4px; }
                QCalendarWidget QAbstractItemView { background-color: #3c3c3c; color: #f0f0f0; }
                QSlider::groove:horizontal { background: #555; height: 4px; border-radius: 2px; }
                QSlider::handle:horizontal { background: #4a9eff; width: 14px; height: 14px;
                                              border-radius: 7px; margin: -5px 0; }
            ''')
        else:
            self.setStyleSheet('')

        if self.db:
            try:
                self.db.update_setting('current_theme', self._current_theme)
            except Exception:
                pass

    # ──────────────────────────────────────────────────────────────────────────
    # Язык
    # ──────────────────────────────────────────────────────────────────────────
    def apply_language(self, lang_text: str = None):
        if lang_text is None:
            lang_text = self.language_combo.currentText() if hasattr(self, 'language_combo') else 'Русский'

        is_en = (lang_text == 'English')
        self._current_language = 'en' if is_en else 'ru'

        # Переименование вкладок
        tab_labels = [
            ('📊', 'Dashboard'    if is_en else 'Дашборд'),
            ('📅', 'Calendar'     if is_en else 'Календарь'),
            ('📝', 'Entries'      if is_en else 'Записи'),
            ('📈', 'Statistics'   if is_en else 'Статистика'),
            ('🤖', 'AI Analysis'  if is_en else 'AI-анализ'),
            ('🧠', 'Therapy'      if is_en else 'Психотерапия'),
            ('⚙️', 'Settings'    if is_en else 'Настройки'),
        ]
        for i, (icon, name) in enumerate(tab_labels):
            if i < self.tabs.count():
                self.tabs.setTabText(i, f'{icon} {name}')

        # Кнопки сайдбара
        sidebar_labels_ru = ['📊 Дашборд', '📅 Календарь', '📝 Все записи',
                              '📈 Статистика', '🤖 AI-анализ', '🧠 Психотерапия', '⚙️ Настройки']
        sidebar_labels_en = ['📊 Dashboard', '📅 Calendar', '📝 All Entries',
                              '📈 Statistics', '🤖 AI Analysis', '🧠 Therapy', '⚙️ Settings']
        labels = sidebar_labels_en if is_en else sidebar_labels_ru
        for btn, label in zip(self.nav_btn_widgets, labels):
            btn.setText(label)

        # Кнопка сохранения записи
        if hasattr(self, 'save_entry_btn'):
            self.save_entry_btn.setText(
                '💾 Save entry' if is_en else '💾 Сохранить запись')

        if self.db:
            try:
                self.db.update_setting('language', self._current_language)
            except Exception:
                pass

    # ──────────────────────────────────────────────────────────────────────────
    # Save Groq key to .env
    # ──────────────────────────────────────────────────────────────────────────
    def save_groq_key(self):
        key = self.groq_key_input.text().strip()
        if not key:
            QMessageBox.warning(self, 'Ошибка', 'Введите API-ключ')
            return

        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
        lines = []
        key_written = False

        if os.path.exists(env_path):
            with open(env_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            new_lines = []
            for line in lines:
                if line.startswith('GROQ_API_KEY='):
                    new_lines.append(f'GROQ_API_KEY={key}\n')
                    key_written = True
                else:
                    new_lines.append(line)
            lines = new_lines

        if not key_written:
            lines.append(f'GROQ_API_KEY={key}\n')

        with open(env_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)

        os.environ['GROQ_API_KEY'] = key
        self.groq_api_key = key
        self.ai_client_available = True

        QMessageBox.information(self, 'Успех',
                                f'Ключ сохранён в {env_path}\nПсихотерапевт AI теперь доступен.')

    # ──────────────────────────────────────────────────────────────────────────
    # Settings save / load / reset
    # ──────────────────────────────────────────────────────────────────────────
    def save_settings(self):
        if self.db:
            try:
                theme    = 'dark' if self.theme_combo.currentText() == 'Темная' else 'light'
                language = 'en'   if self.language_combo.currentText() == 'English' else 'ru'
                self.db.update_setting('current_theme',      theme)
                self.db.update_setting('language',           language)
                self.db.update_setting('auto_backup',        1 if self.auto_backup.isChecked() else 0)
                self.db.update_setting('sentiment_analysis', 1 if self.sentiment_analysis.isChecked() else 0)
                QMessageBox.information(self, 'Успех', 'Настройки сохранены!')
            except Exception as e:
                QMessageBox.critical(self, 'Ошибка', f'Не удалось сохранить настройки: {e}')
        else:
            QMessageBox.warning(self, 'Ошибка', 'База данных недоступна')

    def load_settings_data(self):
        if not self.db:
            return
        try:
            settings = self.db.get_settings()
            theme = settings.get('current_theme', 'light')
            self.theme_combo.setCurrentText('Темная' if theme == 'dark' else 'Светлая')

            lang = settings.get('language', 'ru')
            self.language_combo.setCurrentText('English' if lang == 'en' else 'Русский')

            self.auto_backup.setChecked(bool(settings.get('auto_backup', True)))
            self.sentiment_analysis.setChecked(bool(settings.get('sentiment_analysis', True)))

            # Применяем сохранённые тему и язык
            self.apply_theme(self.theme_combo.currentText())
            self.apply_language(self.language_combo.currentText())
        except Exception as e:
            print(f"Error loading settings: {e}")

    def reset_settings(self):
        reply = QMessageBox.question(self, 'Подтверждение',
            'Сбросить все настройки к значениям по умолчанию?',
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.theme_combo.setCurrentText('Светлая')
            self.language_combo.setCurrentText('Русский')
            self.auto_backup.setChecked(True)
            self.sentiment_analysis.setChecked(True)
            if self.db:
                for key, val in [('current_theme','light'), ('language','ru'),
                                  ('auto_backup',1), ('sentiment_analysis',1)]:
                    self.db.update_setting(key, val)
            self.apply_theme('Светлая')
            self.apply_language('Русский')
            QMessageBox.information(self, 'Успех', 'Настройки сброшены!')

    # ──────────────────────────────────────────────────────────────────────────
    # Charts — Dashboard
    # ──────────────────────────────────────────────────────────────────────────
    def update_weekly_chart(self):
        self.weekly_chart.fig.clear()
        ax = self.weekly_chart.fig.add_subplot(111)

        days   = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
        scores = [0] * 7

        if self.db:
            try:
                for i in range(7):
                    date = QDate.currentDate().addDays(-6 + i).toString('yyyy-MM-dd')
                    entries = self.db.get_entries(start_date=date, end_date=date)
                    if entries:
                        scores[i] = sum(e['intensity'] for e in entries) / len(entries)
            except Exception as e:
                print(f"Weekly chart error: {e}")

        colors = ['#e74c3c' if x < 4 else '#f39c12' if x < 7 else '#27ae60' for x in scores]
        bars = ax.bar(days, scores, color=colors, alpha=0.8)
        ax.set_ylim(0, 10)
        ax.set_ylabel('Настроение (1-10)')
        ax.set_title('Настроение за неделю')
        ax.grid(True, alpha=0.3)
        for bar, val in zip(bars, scores):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        str(round(val, 1)), ha='center', va='bottom', fontsize=9)

        self.weekly_chart.fig.tight_layout()
        self.weekly_chart.draw()

    def update_emotion_chart(self):
        """Дашборд: горизонтальная гистограмма топ-5 эмоций за 7 дней"""
        self.emotion_chart.fig.clear()
        ax = self.emotion_chart.fig.add_subplot(111)

        if self.db:
            try:
                distribution = self.db.get_emotion_distribution('week')
                if distribution:
                    top = dict(sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:5])
                    colors = ['#FFD700', '#4169E1', '#FF4500', '#32CD32', '#FF8C00']
                    bars = ax.barh(list(top.keys()), list(top.values()),
                                   color=colors[:len(top)], alpha=0.85)
                    ax.set_xlabel('Кол-во записей')
                    ax.set_title('Топ эмоций за 7 дней')
                    for bar, val in zip(bars, top.values()):
                        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                                str(val), va='center', fontsize=9)
                    ax.grid(True, alpha=0.3, axis='x')
                else:
                    ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center',
                            transform=ax.transAxes)
            except Exception as e:
                print(f"Emotion chart error: {e}")
        else:
            ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=ax.transAxes)

        self.emotion_chart.fig.tight_layout()
        self.emotion_chart.draw()

    # ──────────────────────────────────────────────────────────────────────────
    # Charts — Statistics tab (все три — реальные данные)
    # ──────────────────────────────────────────────────────────────────────────
    def update_charts(self):
        """Полное обновление графиков вкладки Статистика"""
        if not self.db:
            return

        period_map  = {'Неделя': 'week', 'Месяц': 'month', '3 месяца': '3months', 'Год': 'year'}
        period_text = self.period_combo.currentText() if hasattr(self, 'period_combo') else 'Неделя'
        period      = period_map.get(period_text, 'week')

        # — ТРЕНД —
        try:
            entries = self.db.get_entries(limit=500)
            self.trend_chart.fig.clear()
            ax = self.trend_chart.fig.add_subplot(111)

            if not entries:
                ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=ax.transAxes)
            else:
                daily = defaultdict(list)
                for e in entries:
                    daily[e['timestamp'][:10]].append(e['intensity'])

                # Сколько дней показывать
                n_days = {'week': 7, 'month': 30, '3months': 90, 'year': 365}.get(period, 14)
                from datetime import date as dt_date, timedelta
                today = dt_date.today()
                day_list = [(today - timedelta(days=n_days - 1 - i)).isoformat()
                            for i in range(n_days)]
                avg_vals = [
                    (sum(daily[d]) / len(daily[d])) if daily.get(d) else None
                    for d in day_list
                ]

                # Убираем None для plot (соединяем только существующие точки)
                x_real = [i for i, v in enumerate(avg_vals) if v is not None]
                y_real = [v for v in avg_vals if v is not None]

                if x_real:
                    ax.plot(x_real, y_real, marker='o', color='#3498db',
                            linewidth=2, markersize=5)
                    ax.fill_between(x_real, y_real, alpha=0.15, color='#3498db')

                # Метки по оси X — каждые N дней
                step = max(1, n_days // 10)
                tick_idx   = list(range(0, len(day_list), step))
                tick_labels = [day_list[i][5:] for i in tick_idx]  # MM-DD
                ax.set_xticks(tick_idx)
                ax.set_xticklabels(tick_labels, rotation=45, fontsize=8)
                ax.set_ylim(0, 10)
                ax.set_ylabel('Интенсивность')
                ax.set_title(f'Тренд настроения ({period_text.lower()})')
                ax.grid(True, alpha=0.3)

            self.trend_chart.fig.tight_layout()
            self.trend_chart.draw()
        except Exception as e:
            print(f"Trend chart error: {e}")

        # — РАСПРЕДЕЛЕНИЕ (круговая) —
        try:
            distribution = self.db.get_emotion_distribution(period)
            self.distribution_chart.fig.clear()
            ax2 = self.distribution_chart.fig.add_subplot(111)

            if not distribution:
                ax2.text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=ax2.transAxes)
            else:
                palette = ['#FFD700','#4169E1','#FF4500','#32CD32','#FF8C00','#696969','#8A2BE2']
                ax2.pie(
                    list(distribution.values()),
                    labels=list(distribution.keys()),
                    autopct='%1.1f%%',
                    colors=palette[:len(distribution)],
                    startangle=140
                )
                ax2.set_title(f'Эмоции за {period_text.lower()}')

            self.distribution_chart.fig.tight_layout()
            self.distribution_chart.draw()
        except Exception as e:
            print(f"Distribution chart error: {e}")

        # — ИНТЕНСИВНОСТЬ ПО ЭМОЦИЯМ (столбчатая) —
        try:
            all_entries = self.db.get_entries(limit=1000)
            self.intensity_chart.fig.clear()
            ax3 = self.intensity_chart.fig.add_subplot(111)

            if not all_entries:
                ax3.text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=ax3.transAxes)
            else:
                emotion_int = defaultdict(list)
                for e in all_entries:
                    emotion_int[e['emotion']].append(e['intensity'])
                emotions    = list(emotion_int.keys())
                avg_int     = [sum(emotion_int[em]) / len(emotion_int[em]) for em in emotions]
                palette     = ['#FFD700','#4169E1','#FF4500','#32CD32','#FF8C00','#696969','#8A2BE2']
                bars = ax3.bar(emotions, avg_int, color=palette[:len(emotions)], alpha=0.85)
                ax3.set_ylim(0, 10)
                ax3.set_ylabel('Средняя интенсивность')
                ax3.set_title('Интенсивность по эмоциям')
                ax3.tick_params(axis='x', rotation=30)
                for bar, val in zip(bars, avg_int):
                    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                             f'{val:.1f}', ha='center', va='bottom', fontsize=9)
                ax3.grid(True, alpha=0.3, axis='y')

            self.intensity_chart.fig.tight_layout()
            self.intensity_chart.draw()
        except Exception as e:
            print(f"Intensity chart error: {e}")

    def update_statistics(self):
        """Вызывается при смене периода"""
        self.update_charts()

    def update_trend_chart(self, stats):
        self.update_charts()

    def update_distribution_chart(self, stats):
        pass  # handled by update_charts

    def update_intensity_chart(self, stats):
        pass  # handled by update_charts

    # ──────────────────────────────────────────────────────────────────────────
    # AI sentiment
    # ──────────────────────────────────────────────────────────────────────────
    def run_batch_analysis(self):
        if self.db and hasattr(self.db, 'batch_analyze_entries'):
            try:
                count = self.db.batch_analyze_entries()
                if count > 0:
                    QMessageBox.information(self, 'Анализ завершён',
                                            f'✅ Проанализировано новых записей: {count}')
                else:
                    QMessageBox.information(self, 'AI-анализ',
                                            '📝 Все записи уже имеют AI-оценку.')
                self.update_sentiment_statistics()
                self.update_charts()
            except Exception as e:
                self.show_error_message(f"Ошибка анализа: {e}")
        else:
            QMessageBox.warning(self, 'Ошибка', 'AI-анализ недоступен')

    def update_sentiment_statistics(self):
        if self.db and hasattr(self.db, 'get_sentiment_statistics'):
            try:
                stats = self.db.get_sentiment_statistics()
                self.sentiment_stats['analyzed_count'].setText(f"{stats['total_analyzed']} записей")
                self.sentiment_stats['avg_polarity'].setText(f"{stats['average_polarity']}")
                self.sentiment_stats['positive_pct'].setText(f"{stats['positive_percentage']}%")
                self.sentiment_stats['negative_pct'].setText(f"{stats['negative_percentage']}%")
                self.update_sentiment_chart(stats)
                self.update_emotion_sentiment_list(stats)
            except Exception as e:
                print(f"Ошибка обновления AI-статистики: {e}")

    def test_sentiment_analysis(self):
        text, ok = QInputDialog.getText(self, 'Тестовый анализ',
                                        'Введите текст для анализа тональности:')
        if ok and text and self.db and hasattr(self.db, 'analyze_sentiment'):
            try:
                polarity  = self.db.analyze_sentiment(text)
                sentiment = ("😊 Позитивный" if polarity > 0.1
                             else "😢 Негативный" if polarity < -0.1
                             else "😐 Нейтральный")
                QMessageBox.information(self, 'Результат',
                    f'Текст: "{text}"\n\nТональность: {polarity:.3f}\nОценка: {sentiment}')
            except Exception as e:
                self.show_error_message(f"Ошибка анализа: {e}")

    def update_sentiment_chart(self, stats=None):
        if not stats and self.db and hasattr(self.db, 'get_sentiment_statistics'):
            stats = self.db.get_sentiment_statistics()
        if not stats:
            return

        self.sentiment_chart.fig.clear()
        ax = self.sentiment_chart.fig.add_subplot(111)
        sizes  = [stats.get('positive_percentage', 0),
                  stats.get('negative_percentage', 0),
                  max(0, 100 - stats.get('positive_percentage', 0)
                            - stats.get('negative_percentage', 0))]
        if stats.get('total_analyzed', 0) > 0:
            ax.pie(sizes, labels=['Позитив', 'Негатив', 'Нейтрально'],
                   autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c', '#95a5a6'], startangle=140)
            ax.set_title("Распределение тональности")
        else:
            ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center', transform=ax.transAxes)

        self.sentiment_chart.fig.tight_layout()
        self.sentiment_chart.draw()

    def update_emotion_sentiment_list(self, stats):
        self.emotion_sentiment_list.clear()
        if 'emotion_sentiment' in stats and stats['emotion_sentiment']:
            for emotion, avg in stats['emotion_sentiment'].items():
                icon = "😊" if avg > 0.1 else "😢" if avg < -0.1 else "😐"
                self.emotion_sentiment_list.addItem(f"{icon} {emotion.capitalize()}: {avg:+.2f}")
        else:
            self.emotion_sentiment_list.addItem("Нет данных для отображения")

    # ──────────────────────────────────────────────────────────────────────────
    # Therapy — Groq
    # ──────────────────────────────────────────────────────────────────────────
    def load_therapy_context(self):
        if not self.db:
            QMessageBox.warning(self, 'Ошибка', 'База данных недоступна')
            return
        try:
            entries      = self.db.get_entries(limit=30)
            stats        = self.db.get_detailed_statistics('month')
            distribution = self.db.get_emotion_distribution('month')

            lines = ["Данные эмоционального дневника пользователя (последние 30 записей):"]
            lines.append(f"Записей за месяц: {stats.get('total_entries', 0)}")
            lines.append(f"Средняя интенсивность: {stats.get('avg_intensity', 0):.1f}/10")

            if distribution:
                top3 = sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:3]
                lines.append("Топ эмоций: " + ", ".join(f"{e}({c})" for e, c in top3))

            lines.append("\nПоследние записи:")
            for e in entries[:10]:
                line = f"- {e['timestamp'][:10]} | {e['emotion']} | интенсивность {e['intensity']}/10"
                if e.get('description'):
                    line += f" | «{e['description'][:80]}»"
                lines.append(line)

            self.therapy_user_context = "\n".join(lines)
            self.context_status.setText(f"✅ Загружено {len(entries)} записей")
            self.context_status.setStyleSheet("color: #27ae60;")

            self._append_chat_message(
                "Система",
                f"📊 Данные дневника загружены ({len(entries)} записей). "
                "AI-психотерапевт теперь знает о вашем состоянии. Задайте вопрос.",
                is_system=True
            )
        except Exception as e:
            QMessageBox.warning(self, 'Ошибка', f'Не удалось загрузить данные: {e}')

    def send_therapy_message(self):
        if not self.ai_client_available:
            QMessageBox.warning(self, 'Ошибка',
                'Добавьте GROQ_API_KEY в .env или сохраните ключ в Настройках.')
            return

        user_text = self.therapy_input.toPlainText().strip()
        if not user_text:
            return

        self.therapy_input.clear()
        self.therapy_send_btn.setEnabled(False)
        self._append_chat_message("Вы", user_text)

        context = self.therapy_user_context
        system_prompt = (
            "Ты — внимательный и эмпатичный AI-психотерапевт. "
            "Ты помогаешь пользователю осознавать эмоции, справляться со стрессом, "
            "используешь техники КПТ и майндфулнесс. Отвечай на русском языке, "
            "тепло и без осуждения. Задавай уточняющие вопросы. "
            "Не ставь диагнозы. При признаках кризиса рекомендуй обратиться к специалисту.\n\n"
        )
        if context:
            system_prompt += f"Контекст из дневника пользователя:\n{context}\n\n"
        system_prompt += "Поддерживай позитивный, конструктивный диалог."

        self.therapy_history.append({"role": "user", "content": user_text})

        self.ai_worker = AIWorker(
            api_key=self.groq_api_key,
            messages=list(self.therapy_history),
            system_prompt=system_prompt,
            yandex_api_key=self.yandex_api_key,
            yandex_folder_id=self.yandex_folder_id
        )
        self.ai_worker.response_ready.connect(self._on_ai_response)
        self.ai_worker.error_occurred.connect(self._on_ai_error)
        self.ai_worker.start()

    def _on_ai_response(self, text: str):
        self.therapy_history.append({"role": "assistant", "content": text})
        self._append_chat_message("Психотерапевт AI", text)
        self.therapy_send_btn.setEnabled(True)

    def _on_ai_error(self, error: str):
        self._append_chat_message("Система", f"❌ Ошибка запроса: {error}", is_system=True)
        if self.therapy_history and self.therapy_history[-1]["role"] == "user":
            self.therapy_history.pop()
        self.therapy_send_btn.setEnabled(True)

    def _append_chat_message(self, sender: str, text: str, is_system: bool = False):
        time_str = QDateTime.currentDateTime().toString("HH:mm")
        if is_system:
            color, header = "#7f8c8d", f"[{time_str}] ℹ️ "
        elif sender == "Вы":
            color, header = "#4a9eff", f"[{time_str}] 👤 Вы:"
        else:
            color, header = "#a6e3a1", f"[{time_str}] 🧠 Психотерапевт:"

        # Экранируем HTML-символы в тексте пользователя
        safe_text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        self.therapy_chat.append(
            f'<p><span style="color:{color};font-weight:bold">{header}</span><br>'
            f'<span style="color:#e0e0e0">{safe_text}</span></p>'
        )
        sb = self.therapy_chat.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_therapy_chat(self):
        self.therapy_chat.clear()
        self.therapy_history = []
        self.therapy_user_context = ''
        self.context_status.setText("Данные не загружены")
        self.context_status.setStyleSheet("color: #7f8c8d;")

    # ──────────────────────────────────────────────────────────────────────────
    # Dashboard update
    # ──────────────────────────────────────────────────────────────────────────
    def update_dashboard(self):
        if not self.db:
            return
        try:
            today       = QDate.currentDate().toString('yyyy-MM-dd')
            today_ent   = self.db.get_entries(start_date=today, end_date=today)
            week_ent    = self.db.get_entries(limit=50)
            self.stats_widgets['today_count'].setText(f"{len(today_ent)} записей")
            self.stats_widgets['week_count'].setText(f"{len(week_ent)} записей")

            if week_ent:
                avg = sum(e['intensity'] for e in week_ent) / len(week_ent)
                self.stats_widgets['avg_mood'].setText(f"{avg:.1f}/10")

            dist = self.db.get_emotion_distribution('week')
            if dist:
                top = max(dist, key=dist.get)
                self.stats_widgets['top_emotion'].setText(top)

            self.today_stats.setText(f"Записей: {len(today_ent)}")
            self.update_weekly_chart()
            self.update_emotion_chart()
        except Exception as e:
            print(f"Dashboard update error: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # Data loading
    # ──────────────────────────────────────────────────────────────────────────
    def load_initial_data(self):
        try:
            self.load_recent_entries()
            self.update_dashboard()
        except Exception as e:
            print(f"Ошибка при первичной загрузке: {e}")

    def load_recent_entries(self):
        if not self.db:
            self.recent_entries.addItem("База данных не доступна")
            self.entries_list.addItem("Установите базу данных для работы")
            return
        try:
            entries = self.db.get_entries(limit=10)
            self.recent_entries.clear()
            self.entries_list.clear()
            for e in entries:
                ts   = e['timestamp'][:16]
                desc = (e.get('description') or '')[:60]
                text = f"{ts} | {e['emotion']} | 💪{e['intensity']}/10\n{desc}..."
                self.recent_entries.addItem(text)
                self.entries_list.addItem(text)
        except Exception as e:
            print(f"Error loading entries: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # Quick entry save
    # ──────────────────────────────────────────────────────────────────────────
    def save_quick_entry(self):
        if not self.db:
            return

        emotion     = self.quick_emotion.currentText()
        description = self.quick_description.toPlainText().strip()
        intensity   = self.quick_intensity.value()
        location    = self.quick_location.text().strip() or None
        activity    = self.quick_activity.text().strip() or None
        people      = self.quick_people.text().strip() or None

        if not description:
            QMessageBox.warning(self, 'Внимание',
                                'Пожалуйста, добавьте описание вашего состояния!')
            return

        try:
            entry_id = self.db.create_mood_entry(
                emotion=emotion,
                description=description,
                intensity=intensity,
                location=location,
                activity=activity,
                people_with=people
            )

            self.quick_description.clear()
            self.quick_location.clear()
            self.quick_activity.clear()
            self.quick_people.clear()
            self.quick_intensity.setValue(5)

            self.load_recent_entries()
            self.update_dashboard()
            self.update_charts()

            try:
                self.update_sentiment_statistics()
            except Exception:
                pass

            QMessageBox.information(self, 'Успех', f'Запись #{entry_id} сохранена!')
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Ошибка БД: {e}')

    # ──────────────────────────────────────────────────────────────────────────
    # Navigation
    # ──────────────────────────────────────────────────────────────────────────
    def show_dashboard(self):   self.tabs.setCurrentIndex(0)
    def show_calendar(self):    self.tabs.setCurrentIndex(1)
    def show_entries(self):     self.tabs.setCurrentIndex(2)
    def show_statistics(self):  self.tabs.setCurrentIndex(3)
    def show_ai_analysis(self): self.tabs.setCurrentIndex(4)
    def show_therapy(self):     self.tabs.setCurrentIndex(5)
    def show_settings(self):    self.tabs.setCurrentIndex(6)

    # ──────────────────────────────────────────────────────────────────────────
    # Calendar
    # ──────────────────────────────────────────────────────────────────────────
    def on_date_selected(self, date):
        self.date_entries.clear()
        selected = date.toString('yyyy-MM-dd')
        if not self.db:
            self.date_entries.addItem("База данных не доступна")
            return
        try:
            entries = self.db.get_entries(start_date=selected, end_date=selected)
            if entries:
                for e in entries:
                    self.date_entries.addItem(
                        f"{e['timestamp'][11:16]} | {e['emotion']} | 💪{e['intensity']}/10")
            else:
                self.date_entries.addItem(f"Нет записей за {date.toString('dd.MM.yyyy')}")
        except Exception as e:
            self.show_error_message(f"Ошибка загрузки записей: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # Entries
    # ──────────────────────────────────────────────────────────────────────────
    def search_entries(self):
        query   = self.search_input.text().strip()
        emotion = self.filter_emotion.currentText()
        if not self.db:
            return
        try:
            if query:
                entries = self.db.search_entries(query)
            else:
                entries = self.db.get_entries(
                    start_date=self.date_from.date().toString('yyyy-MM-dd'),
                    end_date=self.date_to.date().toString('yyyy-MM-dd'),
                    emotion=emotion if emotion != 'Все эмоции' else None,
                    limit=100
                )
            self.entries_list.clear()
            for e in entries:
                ts   = e['timestamp'][:16]
                desc = (e.get('description') or '')[:60]
                self.entries_list.addItem(
                    f"{ts} | {e['emotion']} | 💪{e['intensity']}/10\n{desc}...")
        except Exception as e:
            self.show_error_message(f"Ошибка поиска: {e}")

    def export_entries(self):
        from datetime import datetime
        file_name = f"exports/mood_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        os.makedirs('exports', exist_ok=True)
        if not self.db:
            QMessageBox.warning(self, 'Ошибка', 'База данных не доступна')
            return
        try:
            if self.db.export_to_csv(file_name):
                QMessageBox.information(self, 'Успех', f'Экспортировано в: {file_name}')
            else:
                QMessageBox.warning(self, 'Ошибка', 'Не удалось экспортировать данные')
        except Exception as e:
            self.show_error_message(f"Ошибка экспорта: {e}")

    def delete_entry(self):
        current_item = self.entries_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, 'Внимание', 'Выберите запись для удаления')
            return
        if self.db:
            reply = QMessageBox.question(self, 'Подтверждение',
                                         'Вы уверены, что хотите удалить эту запись?',
                                         QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                try:
                    # Извлекаем ID из текста элемента (формат: "2024-01-01 12:00 | радость | ...")
                    # Ищем запись по совпадению текста
                    text = current_item.text()
                    entries = self.db.get_entries(limit=200)
                    for e in entries:
                        ts = e['timestamp'][:16]
                        desc = (e.get('description') or '')[:60]
                        if ts in text and e['emotion'] in text:
                            self.db.delete_entry(e['id'])
                            break
                    self.load_recent_entries()
                    self.update_dashboard()
                    QMessageBox.information(self, 'Успех', 'Запись удалена')
                except Exception as ex:
                    QMessageBox.critical(self, 'Ошибка', f'Не удалось удалить: {ex}')

    def view_entry_details(self, item):
        QMessageBox.information(self, 'Детали записи', item.text())

    # ──────────────────────────────────────────────────────────────────────────
    # Export helpers
    # ──────────────────────────────────────────────────────────────────────────
    def handle_export_data(self):
        try:
            csv_path  = export_to_csv(self.db.db_path)
            json_path = export_to_json(self.db.db_path)
            QMessageBox.information(self, "Экспорт завершён",
                f"✅ CSV: {csv_path}\n✅ JSON: {json_path}")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка экспорта", f"❌ {e}")

    def handle_backup(self):
        try:
            path = backup_database(self.db.db_path)
            QMessageBox.information(self, "Резервная копия создана",
                f"💾 Файл сохранён:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"❌ {e}")

    def handle_summary_export(self):
        try:
            path = export_summary_report(self.db.db_path)
            QMessageBox.information(self, "Отчёт создан", f"📈 Сохранён:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"❌ {e}")

    def show_error_message(self, message):
        QMessageBox.critical(self, 'Ошибка', message)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
