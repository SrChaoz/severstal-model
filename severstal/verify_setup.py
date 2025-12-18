#!/usr/bin/env python3
"""
Script de verificación rápida del setup
Verifica que todas las dependencias estén instaladas y el dataset esté listo
"""

import sys
from pathlib import Path

def check_imports():
    """Verificar que todas las librerías necesarias estén instaladas"""
    print("🔍 Verificando dependencias...\n")
    
    required_packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'segmentation_models_pytorch': 'Segmentation Models PyTorch',
        'albumentations': 'Albumentations',
        'cv2': 'OpenCV',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'tqdm': 'TQDM',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - NO INSTALADO")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Faltan {len(missing)} paquetes. Instalar con:")
        print(f"pip install {' '.join(missing)}")
        return False
    
    print("\n✅ Todas las dependencias instaladas correctamente\n")
    return True

def check_pytorch():
    """Verificar configuración de PyTorch"""
    import torch
    
    print("🔧 Configuración de PyTorch:\n")
    print(f"   Versión: {torch.__version__}")
    print(f"   CUDA disponible: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("   ⚠️  No hay GPU disponible - entrenamiento será lento")
    
    print()
    return True

def check_dataset():
    """Verificar que el dataset esté en el lugar correcto"""
    print("📁 Verificando dataset...\n")
    
    project_root = Path(__file__).parent
    data_dir = project_root / 'data' / 'raw'
    
    required_files = {
        'train.csv': data_dir / 'train.csv',
        'sample_submission.csv': data_dir / 'sample_submission.csv',
        'train_images/': data_dir / 'train_images',
        'test_images/': data_dir / 'test_images',
    }
    
    all_ok = True
    for name, path in required_files.items():
        if path.exists():
            if path.is_dir():
                count = len(list(path.glob('*.jpg')))
                print(f"✅ {name} ({count} imágenes)")
            else:
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"✅ {name} ({size_mb:.1f} MB)")
        else:
            print(f"❌ {name} - NO ENCONTRADO")
            all_ok = False
    
    if not all_ok:
        print("\n⚠️  Dataset incompleto. Verificar que los archivos estén en:")
        print(f"   {data_dir}")
        return False
    
    print("\n✅ Dataset completo y listo\n")
    return True

def check_project_structure():
    """Verificar estructura del proyecto"""
    print("📂 Verificando estructura del proyecto...\n")
    
    project_root = Path(__file__).parent
    required_dirs = [
        'config',
        'models',
        'datasets',
        'utils',
        'train',
        'inference',
        'notebooks',
        'data/raw',
        'checkpoints',
        'submission',
    ]
    
    all_ok = True
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"✅ {dir_name}/")
        else:
            print(f"❌ {dir_name}/ - NO ENCONTRADO")
            all_ok = False
    
    if not all_ok:
        print("\n⚠️  Estructura del proyecto incompleta")
        return False
    
    print("\n✅ Estructura del proyecto correcta\n")
    return True

def test_model_loading():
    """Probar que el modelo se puede cargar"""
    print("🧪 Probando carga del modelo...\n")
    
    try:
        import torch
        import segmentation_models_pytorch as smp
        
        model = smp.Unet(
            encoder_name='efficientnet-b3',
            encoder_weights='imagenet',
            in_channels=3,
            classes=4,
        )
        
        # Probar forward pass
        dummy_input = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ Modelo cargado correctamente")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        print()
        return True
        
    except Exception as e:
        print(f"❌ Error al cargar modelo: {e}")
        return False

def main():
    print("="*60)
    print("🚀 VERIFICACIÓN DEL SETUP - Severstal Steel Defect Detection")
    print("="*60)
    print()
    
    checks = [
        ("Dependencias", check_imports),
        ("PyTorch", check_pytorch),
        ("Dataset", check_dataset),
        ("Estructura del Proyecto", check_project_structure),
        ("Carga del Modelo", test_model_loading),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append(result)
        except Exception as e:
            print(f"❌ Error en {name}: {e}\n")
            results.append(False)
    
    print("="*60)
    print("📊 RESUMEN")
    print("="*60)
    print()
    
    passed = sum(1 for r in results if r)
    total = len(results)
    
    for (name, _), result in zip(checks, results):
        status = "✅" if result else "❌"
        print(f"{status} {name}")
    
    print()
    print(f"Resultado: {passed}/{total} verificaciones pasadas")
    print()
    
    if all(results):
        print("🎉 ¡TODO LISTO! Puedes empezar a entrenar el modelo.")
        print()
        print("Próximos pasos:")
        print("  1. Explorar datos: jupyter notebook notebooks/eda.ipynb")
        print("  2. Entrenar modelo: python train/train.py --fold 0 --epochs 5")
        print("  3. Ver guía completa: cat GUIA_RAPIDA.md")
        return 0
    else:
        print("⚠️  Hay problemas que resolver antes de continuar.")
        print("   Revisa los errores arriba y sigue las instrucciones.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
