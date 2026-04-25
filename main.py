import sys
import os
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTranslator, QLocale


def main():
    # Создание необходимых папок
    for folder in ['data', 'backups', 'exports']:
        if not os.path.exists(folder):
            os.makedirs(folder)

    app = QApplication(sys.argv)
    app.setApplicationName("MoodTracker")
    app.setApplicationVersion("1.0.0")

    # Настройка перевода
    translator = QTranslator()
    locale = QLocale.system().name()

    # Пробуем загрузить перевод
    translation_file = f"translations/moodtracker_{locale}.qm"
    if os.path.exists(translation_file) and translator.load(translation_file):
        app.installTranslator(translator)

    try:
        from ui_main import MainWindow
        window = MainWindow()
    except ImportError as e:
        print(f"Error importing MainWindow: {e}")
        print("Creating basic window instead...")

        # Создаем базовое окно если импорт не удался
        from PySide6.QtWidgets import QMainWindow, QLabel, QVBoxLayout, QWidget
        from PySide6.QtCore import Qt

        class BasicMainWindow(QMainWindow):
            def __init__(self):
                super().__init__()
                self.setWindowTitle("MoodTracker - Basic Version")
                self.setGeometry(100, 100, 400, 300)

                central_widget = QWidget()
                layout = QVBoxLayout(central_widget)

                label = QLabel("MoodTracker is running!\n\n"
                               "To use full features, make sure:\n"
                               "1. ui_main.py exists\n"
                               "2. database.py exists\n"
                               "3. All dependencies are installed")
                label.setAlignment(Qt.AlignCenter)
                layout.addWidget(label)

                self.setCentralWidget(central_widget)

        window = BasicMainWindow()

    # Показываем окно
    window.show()
    print("MoodTracker started successfully!")

    # Запуск приложения
    sys.exit(app.exec())


if __name__ == '__main__':
    main()