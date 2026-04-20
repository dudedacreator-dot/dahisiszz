import streamlit as st
import pandas as pd
import re
import os
import time

# --- KONFİGÜRASYON ---
st.set_page_config(page_title="Dahisis: Veri Fabrikası", layout="centered")

STORIES_DIR = "stories"
if not os.path.exists(STORIES_DIR):
    os.makedirs(STORIES_DIR)

CSV_PATH = "stories.csv"

def metni_temizle(metin):
    metin = metin.replace('\n', ' ').replace('\r', ' ')
    metin = re.sub(r'\d+', '', metin)
    metin = re.sub(r'\s+', ' ', metin)
    return metin.strip()

# --- SESSION STATE ---
if 'asama' not in st.session_state:
    st.session_state.asama = 1
if 'temiz_metin' not in st.session_state:
    st.session_state.temiz_metin = ""
if 'kayit_tamam' not in st.session_state:
    st.session_state.kayit_tamam = False

# --- ARAYÜZ ---
st.title("📜 Dahisis: Veri Hattı")
st.markdown("Ziyaretçi verisini LSTM eğitim setine dönüştürün.")
st.divider()

# --- AŞAMA 1: VERİ GİRİŞİ ---
if st.session_state.asama == 1:
    st.subheader("1. Adım: Hikaye ve Dosya İsmi")
    # Kullanıcıdan sadece isim alıyoruz, uzantıyı biz ekleyeceğiz
    dosya_adi_input = st.text_input("Dosya İsmi (Örn: hikaye_deneme_01)", help="Uzantı eklemenize gerek yoktur.")
    ham_metin = st.text_area("Ham metni buraya girin:", height=250)

    if st.button("Metni Temizle"):
        if ham_metin.strip() and dosya_adi_input.strip():
            with st.spinner("Denoising işlemi yapılıyor..."):
                st.session_state.temiz_metin = metni_temizle(ham_metin)
                # Uzantı temizleme ve formatlama
                temiz_ad = os.path.splitext(dosya_adi_input)[0].replace(" ", "_")
                st.session_state.dosya_adi = temiz_ad
                st.session_state.asama = 2
                time.sleep(0.5)
            st.rerun()
        else:
            st.error("Hata: Dosya adı ve metin boş bırakılamaz.")

# --- AŞAMA 2: ETİKETLEME VE KAYIT ---
elif st.session_state.asama == 2:
    # Eğer kayıt henüz tamamlanmadıysa formu göster
    if not st.session_state.kayit_tamam:
        st.subheader("2. Adım: Parametreleri Belirle")
        
        col1, col2 = st.columns(2)
        with col1:
            tur = st.selectbox("Tür (Genre)", ["durum", "olay"])
        with col2:
            uzunluk = st.text_input("Uzunluk (Len)", help="Sadece sayısal değer girin.")

        ziyaretci = st.text_input("Adınız (Teşekkür Listesi İçin):")

        st.code(f"Tag: {st.session_state.dosya_adi}\nTür: {tur}\nUzunluk: {uzunluk}", language="markdown")
        
        if st.button("Eğitim Setine Ekle"):
            if not ziyaretci or not uzunluk:
                st.warning("Lütfen tüm alanları doldurun.")
            else:
                bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.005)
                    bar.progress(i + 1)

                # 1. TXT Dosyasını Kaydet (Uzantıyı burada zorunlu ekliyoruz)
                txt_path = os.path.join(STORIES_DIR, f"{st.session_state.dosya_adi}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(st.session_state.temiz_metin)

                # 2. CSV Güncelleme
                yeni_satir = {
                    "tag": [st.session_state.dosya_adi],
                    "len": [uzunluk],
                    "genre": [tur]
                }
                df = pd.DataFrame(yeni_satir)

                if not os.path.isfile(CSV_PATH):
                    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
                else:
                    df.to_csv(CSV_PATH, mode='a', header=False, index=False, encoding="utf-8")

                # Teşekkür listesi
                with open("credits.txt", "a", encoding="utf-8") as c:
                    c.write(f"{ziyaretci}\n")

                st.session_state.kayit_tamam = True
                st.rerun()

    # Kayıt tamamlandığında gösterilecek ekran
    else:
        st.success(f"Başarılı! {st.session_state.dosya_adi}.txt oluşturuldu ve CSV güncellendi.")
        st.balloons()
        if st.button("Sıradaki Ziyaretçi"):
            # Tüm state'i sıfırla
            st.session_state.asama = 1
            st.session_state.temiz_metin = ""
            st.session_state.kayit_tamam = False
            st.session_state.dosya_adi = ""
            st.rerun()

# --- YAN PANEL ---
st.sidebar.markdown("### 🏆 Katkıda Bulunanlar")
if os.path.exists("credits.txt"):
    with open("credits.txt", "r", encoding="utf-8") as f:
        isimler = f.readlines()
        for isim in reversed(isimler[-10:]):
            st.sidebar.text(f"⭐ {isim.strip()}")

st.sidebar.divider()
st.sidebar.caption("Dahisis Project - TÜBİTAK 4006")