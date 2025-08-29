#!/usr/bin/env python3
"""
Datathon 2025 - Adım 1: Geliştirme Ortamı Kurulumu
===================================================

Bu script, Datathon 2025 için gerekli tüm Python kütüphanelerini kurar ve kontrol eder.
"""

import subprocess
import sys
import importlib.util

def install_package(package):
    """Paketi yükler"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} başarıyla yüklendi!")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ {package} yüklenirken hata oluştu!")
        return False

def check_package_installed(package_name):
    """Paketin yüklü olup olmadığını kontrol eder"""
    spec = importlib.util.find_spec(package_name)
    if spec is not None:
        print(f"✅ {package_name}: Yüklü")
        return True
    else:
        print(f"❌ {package_name}: Yüklü değil!")
        return False

def main():
    """Ana kurulum fonksiyonu"""
    print("🚀 Datathon 2025 - Geliştirme Ortamı Kurulumu Başlıyor...\n")
    
    # Gerekli paketler
    required_packages = [
        'pandas',
        'numpy', 
        'scikit-learn',
        'matplotlib',
        'seaborn',
        'plotly',
        'jupyter',
        'xgboost',
        'lightgbm',
        'catboost'
    ]
    
    # Önce mevcut paketleri kontrol et
    print("📋 Mevcut Paket Kontrolü:")
    print("=" * 50)
    
    missing_packages = []
    for package in required_packages:
        # sklearn modülü için özel kontrol
        check_name = 'sklearn' if package == 'scikit-learn' else package
        if not check_package_installed(check_name):
            missing_packages.append(package)
    
    # Eksik paketleri yükle
    if missing_packages:
        print(f"\n🔧 {len(missing_packages)} paket yüklenecek:")
        print("=" * 50)
        
        for package in missing_packages:
            print(f"📥 {package} yükleniyor...")
            if install_package(package):
                # Yükleme sonrası kontrol
                check_name = 'sklearn' if package == 'scikit-learn' else package
                check_package_installed(check_name)
            print()
    else:
        print("\n✅ Tüm gerekli paketler zaten yüklü!")
    
    # Son kontrol
    print("\n🏁 Final Kontrol:")
    print("=" * 50)
    
    all_ready = True
    for package in required_packages:
        check_name = 'sklearn' if package == 'scikit-learn' else package
        if not check_package_installed(check_name):
            all_ready = False
    
    if all_ready:
        print("\n🎉 Tüm paketler başarıyla yüklendi ve hazır!")
        print("🚀 Datathon 2025'e hazırsınız!")
    else:
        print("\n⚠️  Bazı paketlerde sorun var. Lütfen manuel kontrol edin.")
    
    # Test importları
    print("\n🧪 Import Testi:")
    print("=" * 50)
    
    test_imports = [
        ("import pandas as pd", "pandas"),
        ("import numpy as np", "numpy"),
        ("from sklearn.model_selection import train_test_split", "scikit-learn"),
        ("import matplotlib.pyplot as plt", "matplotlib"),
        ("import seaborn as sns", "seaborn"),
        ("import plotly.express as px", "plotly"),
        ("import xgboost as xgb", "xgboost"),
        ("import lightgbm as lgb", "lightgbm"),
        ("import catboost as cb", "catboost")
    ]
    
    for import_statement, package_name in test_imports:
        try:
            exec(import_statement)
            print(f"✅ {package_name} import başarılı")
        except ImportError as e:
            print(f"❌ {package_name} import hatası: {e}")
    
    print("\n" + "=" * 60)
    print("🎯 Ortam kurulumu tamamlandı!")
    print("📝 Sonraki adım: Veri yükleme ve ilk bakış")
    print("=" * 60)

if __name__ == "__main__":
    main()
