# 🚀 Guía Rápida de Uso - Severstal Steel Defect Detection

## 📋 Índice
1. [Instalación de Dependencias](#1-instalación-de-dependencias)
2. [Verificación del Setup](#2-verificación-del-setup)
3. [Análisis Exploratorio (EDA)](#3-análisis-exploratorio-eda)
4. [Entrenamiento del Modelo](#4-entrenamiento-del-modelo)
5. [Generación de Predicciones](#5-generación-de-predicciones)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Instalación de Dependencias

### Opción A: Instalación Automática (Recomendado)

```bash
cd /home/srchaoz/IAmodel-materials/severstal
pip install -r requirements.txt
```

### Opción B: Instalación Manual

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations
pip install opencv-python
pip install pandas numpy scikit-learn
pip install matplotlib seaborn
pip install tqdm jupyter
```

**Tiempo estimado**: 5-10 minutos

---

## 2. Verificación del Setup

### Verificar que todo esté instalado correctamente:

```bash
python3 test_structure.py
```

**Salida esperada**:
```
✅ Estructura del proyecto verificada
✅ Dataset encontrado
✅ Dependencias instaladas
```

### Verificar PyTorch y GPU:

```bash
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

**Nota**: Si no tienes GPU (CUDA: False), el entrenamiento será más lento pero funcionará.

---

## 3. Análisis Exploratorio (EDA)

### Opción A: Jupyter Notebook (Recomendado para exploración visual)

```bash
jupyter notebook notebooks/eda.ipynb
```

Esto abrirá un navegador con el notebook interactivo donde podrás:
- 📊 Ver estadísticas del dataset
- 🖼️ Visualizar imágenes con máscaras de defectos
- 📈 Analizar distribución de clases
- 🔍 Explorar ejemplos de cada tipo de defecto

### Opción B: Script Python (para análisis rápido)

```bash
python3 -c "
import sys
sys.path.insert(0, '/home/srchaoz/IAmodel-materials/severstal')
from datasets.steel_dataset import SteelDataset
from config.config import TRAIN_CSV, TRAIN_IMAGES_DIR
import pandas as pd

# Cargar datos
df = pd.read_csv(TRAIN_CSV)
print('📊 Estadísticas del Dataset:')
print(f'Total de registros: {len(df)}')
print(f'Imágenes únicas: {df[\"ImageId\"].nunique()}')
print(f'\\nDistribución por clase:')
print(df['ClassId'].value_counts().sort_index())
"
```

---

## 4. Entrenamiento del Modelo

### 🎯 Opción 1: Entrenamiento Rápido (1 Fold)

**Para probar que todo funciona** (recomendado para empezar):

```bash
cd /home/srchaoz/IAmodel-materials/severstal
python train/train.py --fold 0 --epochs 5
```

**Parámetros**:
- `--fold 0`: Entrena solo el fold 0 (de 5 folds totales)
- `--epochs 5`: Solo 5 epochs para prueba rápida

**Tiempo estimado**:
- Con GPU: ~30-45 minutos
- Sin GPU (CPU): ~3-4 horas

**Salida esperada**:
```
Epoch 1/5
Train Loss: 0.4521 | Val Loss: 0.4312 | Dice: 0.3245
Epoch 2/5
Train Loss: 0.3124 | Val Loss: 0.3089 | Dice: 0.5123
...
✅ Modelo guardado en: checkpoints/unet_efficientnet-b3_fold0_best.pth
```

### 🏆 Opción 2: Entrenamiento Completo (1 Fold, 50 Epochs)

**Para obtener buenos resultados**:

```bash
python train/train.py --fold 0
```

**Tiempo estimado**:
- Con GPU: ~4-6 horas
- Sin GPU: ~30-40 horas ⚠️

### 🚀 Opción 3: Entrenamiento con Todos los Folds (K-Fold CV)

**Para máximo rendimiento** (ensemble de 5 modelos):

```bash
# Entrenar cada fold por separado
for fold in {0..4}; do
    python train/train.py --fold $fold
done
```

**O usar el script automatizado**:

```bash
./run_pipeline.sh 0 train-all
```

**Tiempo estimado**:
- Con GPU: ~20-30 horas
- Sin GPU: ~150-200 horas ⚠️

### 📊 Opción 4: Entrenamiento Interactivo (Jupyter Notebook)

```bash
jupyter notebook notebooks/training.ipynb
```

**Ventajas**:
- ✅ Visualización en tiempo real de métricas
- ✅ Puedes pausar y reanudar
- ✅ Gráficos interactivos de curvas de aprendizaje

---

## 5. Generación de Predicciones

### Una vez entrenado el modelo, genera el archivo de submission:

### Opción A: Con Test Time Augmentation (TTA) - Mejor calidad

```bash
python inference/predict.py --fold 0
```

**Tiempo estimado**: 
- Con GPU: ~15-20 minutos
- Sin GPU: ~1-2 horas

### Opción B: Sin TTA - Más rápido

```bash
python inference/predict.py --fold 0 --no-tta
```

**Tiempo estimado**:
- Con GPU: ~5-10 minutos
- Sin GPU: ~30-45 minutos

### Opción C: Ensemble de Múltiples Folds

```bash
python inference/predict.py --fold 0 --fold 1 --fold 2 --fold 3 --fold 4
```

**Resultado**:
- Archivo generado: `submission/submission.csv`
- Listo para subir a Kaggle

### Verificar el submission:

```bash
head -20 submission/submission.csv
wc -l submission/submission.csv
```

**Formato esperado**:
```
ImageId_ClassId,EncodedPixels
0002cc93b_1,1 1 5 1 9 1
0002cc93b_2,
0002cc93b_3,264661 5 265371 7
...
```

---

## 6. Troubleshooting

### ❌ Error: "CUDA out of memory"

**Solución**: Reducir batch size en `config/config.py`:

```python
TRAINING_CONFIG = {
    'batch_size': 4,  # Reducir de 8 a 4
    ...
}
```

### ❌ Error: "No module named 'segmentation_models_pytorch'"

**Solución**:
```bash
pip install segmentation-models-pytorch
```

### ❌ Error: "FileNotFoundError: train.csv"

**Solución**: Verificar que el dataset esté en `data/raw/`:
```bash
ls -la data/raw/
```

### ⚠️ Entrenamiento muy lento (sin GPU)

**Opciones**:

1. **Reducir resolución de imagen** en `config/config.py`:
```python
TRAINING_CONFIG = {
    'img_size': (128, 800),  # Mitad de resolución
    ...
}
```

2. **Usar menos epochs para prueba**:
```bash
python train/train.py --fold 0 --epochs 3
```

3. **Entrenar en Google Colab** (GPU gratis):
   - Subir el proyecto a Google Drive
   - Abrir `notebooks/training.ipynb` en Colab
   - Cambiar runtime a GPU

### ❌ Error: "KeyError: 'ImageId'"

**Solución**: Verificar formato del CSV:
```bash
head -5 data/raw/train.csv
```

---

## 🎯 Flujo de Trabajo Recomendado

### Para Principiantes (Primera Vez):

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Verificar setup
python3 test_structure.py

# 3. Explorar datos
jupyter notebook notebooks/eda.ipynb

# 4. Entrenamiento rápido de prueba (5 epochs)
python train/train.py --fold 0 --epochs 5

# 5. Generar predicciones de prueba
python inference/predict.py --fold 0 --no-tta

# 6. Verificar submission
head submission/submission.csv
```

### Para Producción (Mejores Resultados):

```bash
# 1. Entrenamiento completo de 1 fold
python train/train.py --fold 0

# 2. Generar predicciones con TTA
python inference/predict.py --fold 0

# 3. (Opcional) Entrenar más folds para ensemble
for fold in {1..4}; do
    python train/train.py --fold $fold
done

# 4. Ensemble de todos los folds
python inference/predict.py --fold 0 --fold 1 --fold 2 --fold 3 --fold 4
```

---

## 📊 Monitoreo del Entrenamiento

### Ver progreso en tiempo real:

El script de entrenamiento muestra:
```
Epoch 10/50 [████████░░] 80%
Train Loss: 0.2456 | Val Loss: 0.2512 | Dice: 0.6234
Best Dice: 0.6234 | LR: 1e-4
```

### Checkpoints guardados:

```bash
ls -lh checkpoints/
```

Verás:
- `unet_efficientnet-b3_fold0_best.pth` - Mejor modelo (mayor Dice)
- `unet_efficientnet-b3_fold0_last.pth` - Último epoch

---

## 🎓 Próximos Pasos

1. ✅ **Analizar resultados**: Revisar métricas en `notebooks/training.ipynb`
2. ✅ **Visualizar predicciones**: Usar `notebooks/inference.ipynb`
3. ✅ **Ajustar thresholds**: Modificar `CLASS_THRESHOLDS` en `config/config.py`
4. ✅ **Experimentar**: Probar diferentes backbones, augmentations, etc.
5. ✅ **Subir a Kaggle**: Cargar `submission/submission.csv`

---

## 💡 Consejos

- 🚀 **Empieza con pocos epochs** (3-5) para verificar que todo funciona
- 📊 **Usa notebooks** para visualización interactiva
- 💾 **Guarda checkpoints** regularmente (ya está configurado)
- 🔍 **Monitorea overfitting** con las curvas de validación
- 🎯 **Ajusta thresholds** después del entrenamiento para mejorar resultados

---

**¿Necesitas ayuda?** Revisa la documentación completa en `README_COMPLETO.md`
