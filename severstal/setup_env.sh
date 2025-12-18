#!/bin/bash
# Script para configurar el entorno virtual y dependencias

echo "🐍 Configurando entorno virtual para Severstal..."
echo ""

# Ir al directorio del proyecto
cd "$(dirname "$0")"

# Verificar si ya existe el entorno virtual
if [ -d "venv" ]; then
    echo "⚠️  El entorno virtual ya existe."
    read -p "¿Deseas recrearlo? (s/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Ss]$ ]]; then
        echo "🗑️  Eliminando entorno virtual existente..."
        rm -rf venv
    else
        echo "✅ Usando entorno virtual existente."
        source venv/bin/activate
        echo ""
        echo "✅ Entorno activado: $(which python3)"
        exit 0
    fi
fi

# Crear entorno virtual
echo "📦 Creando entorno virtual..."
python3 -m venv venv

if [ $? -ne 0 ]; then
    echo "❌ Error al crear entorno virtual."
    echo "   Instala python3-venv: sudo apt install python3-venv"
    exit 1
fi

# Activar entorno virtual
echo "✅ Entorno virtual creado."
echo "🔧 Activando entorno..."
source venv/bin/activate

# Actualizar pip
echo "📦 Actualizando pip..."
pip install --upgrade pip -q

# Instalar dependencias
echo "📦 Instalando dependencias..."
echo "   (Esto puede tomar 5-10 minutos)"
echo ""

pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ ¡Instalación completada!"
    echo ""
    echo "📋 Próximos pasos:"
    echo "   1. Activar el entorno: source venv/bin/activate"
    echo "   2. Verificar setup: python3 verify_setup.py"
    echo "   3. Entrenar modelo: python train/train.py --fold 0 --epochs 5"
    echo ""
    echo "💡 Para desactivar el entorno: deactivate"
else
    echo ""
    echo "❌ Error durante la instalación."
    echo "   Revisa los errores arriba."
    exit 1
fi
