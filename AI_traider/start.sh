#!/bin/bash
echo ""
echo "╔══════════════════════════════════════════╗"
echo "║        AI Trading Simulator              ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Создаём виртуальное окружение если его нет
if [ ! -d ".venv" ]; then
    echo "[1/3] Создание виртуального окружения..."
    python3 -m venv .venv
fi

echo "[2/3] Активация и установка зависимостей..."
source .venv/bin/activate
pip install -r requirements.txt -q

echo "[3/3] Запуск сервера..."
echo ""
echo " Откройте браузер: http://localhost:8000"
echo " Для остановки: Ctrl+C"
echo ""
python main.py
