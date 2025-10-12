#!/bin/bash
set -e

echo "=== 🧱 Avalonia .deb Builder ==="

# Проверка dotnet
if ! command -v dotnet &>/dev/null; then
    echo "❌ Ошибка: .NET SDK не установлен."
    exit 1
fi

# Проверка dpkg-deb
if ! command -v dpkg-deb &>/dev/null; then
    echo "❌ Ошибка: dpkg-deb не установлен."
    exit 1
fi

# === Ввод параметров ===
read -p "📂 Укажи путь к проекту (.csproj или папке с публикацией): " SOURCE_PATH
if [ ! -e "$SOURCE_PATH" ]; then
    echo "❌ Указанный путь не найден!"
    exit 1
fi

read -p "📦 Имя пакета (без пробелов, например medvisionai): " APP_NAME
read -p "🆗 Отображаемое имя (например MedVisionAI): " DISPLAY_NAME
read -p "🔢 Версия (например 1.0): " VERSION
read -p "✉️  Maintainer (например Denis Ivanov <bocmen.den@gmail.com>): " MAINTAINER
read -p "💬 Короткое описание: " DESCRIPTION

# Выбор категории
echo "Выберите категорию приложения:"
echo "1) Utility"
echo "2) Development"
echo "3) Graphics"
echo "4) Network"
echo "5) Office"
echo "6) Other"
read -p "Введите номер (по умолчанию 1): " CAT_CHOICE
case "$CAT_CHOICE" in
    1) CATEGORY="Utility";;
    2) CATEGORY="Development";;
    3) CATEGORY="Graphics";;
    4) CATEGORY="Network";;
    5) CATEGORY="Office";;
    6) CATEGORY="Other";;
    *) CATEGORY="Utility";;
esac

# Путь к иконке (необязательный)
read -p "📌 Путь к иконке (png или ico, оставь пустым если нет): " ICON_PATH
if [ -n "$ICON_PATH" ] && [ ! -f "$ICON_PATH" ]; then
    echo "❌ Файл иконки не найден, пропускаем"
    ICON_PATH=""
fi

# === Архитектуры ===
ARCHS=("linux-x64" "linux-arm64" "linux-arm")
echo "Будет собрано для: ${ARCHS[*]}"

# === Сборка и упаковка ===
for ARCH in "${ARCHS[@]}"; do
    echo ""
    echo "=== 🚀 Сборка для $ARCH ==="

    # Определим выходной путь
    OUTDIR="publish_${ARCH}"
    rm -rf "$OUTDIR"

    echo "➡️  Собираю проект через dotnet publish"
    dotnet publish "$SOURCE_PATH" -c Release -r "$ARCH" --self-contained true -o "$OUTDIR"
    
    # Получаем имя проекта из последней части пути (basename папки)
    PROJECT_NAME=$(basename "$SOURCE_PATH")
    echo "🔹 Определяем имя проекта/бинаря по имени папки публикации: $PROJECT_NAME"

    # Пытаемся найти исполняемый файл или .dll с именем проекта
    EXEC_PATH=$(find "$OUTDIR" -maxdepth 1 -type f -printf "%f\n" | tee /dev/stderr | grep -E "^${PROJECT_NAME}(\.dll)?$" | head -n1)

    if [ -z "$EXEC_PATH" ]; then
        echo "❌ Не найден исполняемый файл или .dll для проекта: $PROJECT_NAME"
        exit 1
    else
        echo "✅ Найден файл для запуска: $EXEC_PATH"
     fi
    
    

    # === Структура deb ===
    PKG_DIR="${APP_NAME}_${VERSION}_${ARCH}"
    rm -rf "$PKG_DIR"
    mkdir -p "$PKG_DIR/DEBIAN"
    mkdir -p "$PKG_DIR/opt/$APP_NAME"
    mkdir -p "$PKG_DIR/usr/local/bin"
    mkdir -p "$PKG_DIR/usr/share/applications"
    if [ -n "$ICON_PATH" ]; then
        mkdir -p "$PKG_DIR/usr/share/icons/hicolor/128x128/apps"
    fi

    cp -r "$OUTDIR"/* "$PKG_DIR/opt/$APP_NAME/"
    PKG_BIN="$PKG_DIR/usr/local/bin/$APP_NAME"
    # Скрипт запуска
    echo "#!/bin/bash
/opt/$APP_NAME/$EXEC_PATH \"\$@\"" >"$PKG_BIN"
    chmod +x "$PKG_BIN"

    # control
    cat >"$PKG_DIR/DEBIAN/control" <<EOF
Package: $APP_NAME
Version: $VERSION
Section: $CATEGORY
Priority: optional
Architecture: amd64
Maintainer: $MAINTAINER
Description: $DESCRIPTION

EOF

    # .desktop
    cat >"$PKG_DIR/usr/share/applications/$APP_NAME.desktop" <<EOF
[Desktop Entry]
Name=$DISPLAY_NAME
Comment=$DESCRIPTION
Exec=$APP_NAME
Icon=$APP_NAME
Terminal=false
Type=Application
Categories=$CATEGORY;

EOF

    # Копирование иконки
    if [ -n "$ICON_PATH" ]; then
        cp "$ICON_PATH" "$PKG_DIR/usr/share/icons/hicolor/128x128/apps/$APP_NAME.png" || true
    fi

    # === Сборка .deb ===
    echo "📦 Сборка пакета..."
    dpkg-deb --build "$PKG_DIR"
    echo "✅ Готово: ${PKG_DIR}.deb"
done

echo ""
echo "🎉 Все пакеты собраны успешно!"
echo "Файлы:"
ls -1 *.deb
