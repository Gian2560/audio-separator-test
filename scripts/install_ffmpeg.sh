#!/bin/bash

# Definir directorio local dentro del proyecto
INSTALL_DIR="$(pwd)/bin"

echo "🚀 Iniciando instalación portable de FFmpeg en: $INSTALL_DIR"

# 1. Crear directorio bin si no existe
mkdir -p "$INSTALL_DIR"

# 2. Descargar FFmpeg estático (Versión Linux 64-bit)
echo "⬇️ Descargando FFmpeg (esto puede tardar un poco)..."
wget -q --show-progress https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -O ffmpeg.tar.xz

# 3. Descomprimir
echo "📦 Descomprimiendo..."
tar -xf ffmpeg.tar.xz

# 4. Mover binarios y limpiar
# Encuentra la carpeta descomprimida (el nombre cambia según versión) y mueve los ficheros
find . -name "ffmpeg-*-static" -type d -exec mv {}/ffmpeg "$INSTALL_DIR" \;
find . -name "ffmpeg-*-static" -type d -exec mv {}/ffprobe "$INSTALL_DIR" \;

# Borrar basura
rm ffmpeg.tar.xz
rm -rf ffmpeg-*-static

echo "✅ ¡Instalación completada!"
echo "⚠️  IMPORTANTE: Para usarlo, ejecuta este comando antes de entrenar:"
echo "    export PATH=\"$INSTALL_DIR:\$PATH\""