#!/usr/bin/env python3
"""
Datathon 2025 - Virtual Environment Kurulumu ve Paket Yükleme
============================================================

Bu script virtual environment oluşturur ve gerekli paketleri yükler.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Komut çalıştırır ve sonucu döndürür"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} başarılı!")
            if result.stdout:
                print(f"📋 Çıktı: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ {description} başarısız!")
            if result.stderr:
                print(f"⚠️  Hata: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"❌ {description} sırasında hata: {e}")
        return False

def main():
    print("🚀 Datathon 2025 - Virtual Environment Kurulumu\n")
    
    # Virtual environment oluştur
    if not run_command("python3 -m venv datathon_venv", "Virtual environment oluşturma"):
        return
    
    print("\n" + "="*60)
    print("🎯 Virtual environment başarıyla oluşturuldu!")
    print("📝 Aktivasyon komutu:")
    print("   source datathon_venv/bin/activate")
    print("\n📦 Gerekli paketler:")
    
    packages = [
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
    
    for pkg in packages:
        print(f"   - {pkg}")
    
    print("\n🔧 Manuel yükleme komutları:")
    print("   source datathon_venv/bin/activate")
    print("   pip install " + " ".join(packages))
    print("="*60)

if __name__ == "__main__":
    main()
