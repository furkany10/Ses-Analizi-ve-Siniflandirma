import os
import glob
import streamlit as st
import pandas as pd
import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

# --- 1. SİNYAL İŞLEME VE ÖZNİTELİK ÇIKARIMI ---

def compute_features(audio_path):
    """Ses dosyasından ZCR, Enerji ve Otokorelasyon ile F0 çıkarır."""
    try:
        y, sr = librosa.load(audio_path, sr=None)
    except Exception as e:
        return None, None
        
    # Pencereleme: 25 ms'lik çerçeveler 
    frame_length = int(sr * 0.025)
    hop_length = int(frame_length / 2)
    
    # ZCR ve Kısa Süreli Enerji (RMS)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]
    rmse = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    
    # Sesli (Voiced) Bölge Tespiti (Enerjisi ortalamanın %50'sinden yüksek olan çerçeveler)
    energy_threshold = np.mean(rmse) * 0.5
    voiced_indices = np.where(rmse > energy_threshold)[0]
    
    if len(voiced_indices) == 0:
        return 0, 0
        
    # Otokorelasyon ile F0 Tespiti 
    # Sadece anlamlı frekans aralığını taramak için sınırlandırma (50 Hz - 400 Hz)
    r = librosa.autocorrelate(y, max_size=int(sr/50))
    r[:int(sr/400)] = 0 
    
    peak_idx = np.argmax(r)
    f0_mean = sr / peak_idx if peak_idx > 0 else 0
    
    zcr_mean = np.mean(zcr[voiced_indices])
    
    return f0_mean, zcr_mean

def rule_based_classifier(f0):
    """Kural tabanlı algoritma ile E/K/Ç sınıflandırması yapar."""
    if f0 > 240:
        return "Çocuk"
    elif f0 > 165:
        return "Kadın"
    elif f0 > 85:
        return "Erkek"
    else:
        return "Bilinmiyor"

# --- 2. VERİ SETİ YÖNETİMİ VE ANALİZİ ---

def process_dataset(dataset_path="Dataset/"):
    """Dataset klasöründeki TÜM Excel dosyalarını bulur, okur ve sesleri işler."""
    
    # Dataset klasörü altındaki tüm .xlsx dosyalarını bul
    excel_files = glob.glob(os.path.join(dataset_path, "**", "*.xlsx"), recursive=True)
    
    if not excel_files:
        st.error(f"Hata: {dataset_path} klasöründe hiçbir Excel dosyası bulunamadı!")
        return None
        
    df_list = []
    for f in excel_files:
        # Eski örnek dosyayı yanlışlıkla klasöre attıysan onu atla
        if "MetaVeri.xlsx" not in f:
            try:
                df = pd.read_excel(f)
                df_list.append(df)
            except Exception as e:
                pass
                
    if not df_list:
        st.error("Okunabilir Excel dosyası bulunamadı.")
        return None
        
    # Tüm grupların Excel verilerini tek bir tabloda birleştir
    master_df = pd.concat(df_list, ignore_index=True)
    
    results = []
    
    # İlerleme çubuğu
    progress_bar = st.progress(0)
    total_files = len(master_df)
    
    for index, row in master_df.iterrows():
        # Dosya adı sütunu "Dosya_Adi" veya "Dosya_Path" olabilir, garantiye alalım
        file_name = str(row.get('Dosya_Adi', row.get('Dosya_Path', ''))).strip()
        raw_label = str(row.get('Cinsiyet', '')).strip().upper()
        
        # Etiketi dönüştür (Baş harfi alarak garantili eşleştirme)
        true_label = "Bilinmiyor"
        if len(raw_label) > 0:
            char = raw_label[0]
            if char == 'K': true_label = "Kadın"
            elif char == 'E': true_label = "Erkek"
            elif char == 'C' or char == 'Ç': true_label = "Çocuk"
        
        if not file_name or file_name == 'nan':
            progress_bar.progress((index + 1) / total_files)
            continue
            
        # Dataset klasörü içinde bu dosyayı ara
        search_pattern = os.path.join(dataset_path, "**", file_name)
        found_files = glob.glob(search_pattern, recursive=True)
        
        # Eğer uzantı yazmayı unuttularsa .wav ekleyip tekrar ara
        if not found_files and not file_name.lower().endswith('.wav'):
            search_pattern_wav = os.path.join(dataset_path, "**", file_name + ".wav")
            found_files = glob.glob(search_pattern_wav, recursive=True)
            
        if not found_files:
            progress_bar.progress((index + 1) / total_files)
            continue # Dosya klasörde fiziksel olarak yoksa atla
            
        file_path = found_files[0] # Bulunan ilk eşleşmeyi al
        
        f0, zcr = compute_features(file_path)
        
        if f0 is not None and f0 > 0:
            predicted_label = rule_based_classifier(f0)
            results.append({
                'Dosya': file_name,
                'Gerçek_Sınıf': true_label,
                'Tahmin': predicted_label,
                'F0_Hz': f0,
                'ZCR': zcr
            })
            
        # İlerleme çubuğunu güncelle
        progress_bar.progress((index + 1) / total_files)
        
    return pd.DataFrame(results)

# --- 3. STREAMLIT KULLANICI ARAYÜZÜ (UI) ---

st.set_page_config(page_title="Ses Analizi ve Sınıflandırma", layout="wide")
st.title("🎙️ Ses İşareti Analizi ve Cinsiyet Sınıflandırma")
st.markdown("Zaman düzlemi analiz yöntemleri ve kural tabanlı algoritma ile geliştirilmiş arayüz.")

tab1, tab2 = st.tabs(["📊 Veri Seti Analizi (Toplu)", "🎵 Canlı Demo (Tekil Dosya)"])

with tab1:
    st.header("Tüm Veri Setinin Değerlendirilmesi")
    st.markdown("Bu işlem `Dataset` klasöründeki TÜM gruplara ait Excel dosyalarını otomatik bulup birleştirecek ve sesleri analiz edecektir.")
    
    if st.button("Veri Setini Analiz Et"):
        with st.spinner('Tüm grupların ses dosyaları işleniyor... (Bu işlem dosya sayısına göre birkaç dakika sürebilir)'):
            results_df = process_dataset()
            
            if results_df is not None and not results_df.empty:
                st.success(f"Analiz Tamamlandı! Toplam {len(results_df)} adet ses dosyası işlendi.")
                
                # Başarı (Accuracy) Hesaplama
                y_true = results_df['Gerçek_Sınıf']
                y_pred = results_df['Tahmin']
                
                accuracy = accuracy_score(y_true, y_pred)
                st.subheader(f"🏆 Genel Sistem Başarısı: %{accuracy*100:.2f}")
                
                # İstatistiksel Tablo (Sınıf, Örnek Sayısı, Ortalama F0, Standart Sapma, Başarı)
                st.subheader("İstatistiksel F0 Tablosu ve Sınıf Başarıları")
                
                stats = []
                classes = ["Erkek", "Kadın", "Çocuk"]
                for cls in classes:
                    cls_data = results_df[results_df['Gerçek_Sınıf'] == cls]
                    if not cls_data.empty:
                        count = len(cls_data)
                        mean_f0 = cls_data['F0_Hz'].mean()
                        std_f0 = cls_data['F0_Hz'].std()
                        
                        # Sınıf bazlı başarı
                        cls_correct = len(cls_data[cls_data['Tahmin'] == cls])
                        cls_acc = (cls_correct / count) * 100
                        
                        stats.append([cls, count, round(mean_f0, 2), round(std_f0, 2), f"%{cls_acc:.2f}"])
                
                stats_df = pd.DataFrame(stats, columns=["Sınıf", "Örnek Sayısı", "Ortalama F0 (Hz)", "Standart Sapma", "Başarı (%)"])
                st.table(stats_df)
                
                # Karışıklık Matrisi (Confusion Matrix)
                st.subheader("Hata Matrisi (Confusion Matrix)")
                cm = confusion_matrix(y_true, y_pred, labels=classes)
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax)
                plt.ylabel('Gerçek Sınıf')
                plt.xlabel('Tahmin Edilen Sınıf')
                st.pyplot(fig)

with tab2:
    st.header("Canlı Sınıflandırma Testi")
    st.markdown("Kendi sesinizi veya seçtiğiniz tek bir `.wav` dosyasını sisteme yükleyerek test edin.")
    
    uploaded_file = st.file_uploader("Bir ses dosyası seçin (.wav)", type=["wav"])
    
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("Sesi Sınıflandır"):
            with open("temp_audio.wav", "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            f0, zcr = compute_features("temp_audio.wav")
            
            if f0 is not None:
                prediction = rule_based_classifier(f0)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Tahmin Edilen Sınıf", prediction)
                col2.metric("Temel Frekans (F0)", f"{f0:.2f} Hz")
                col3.metric("Ortalama ZCR", f"{zcr:.4f}")
                
            os.remove("temp_audio.wav")