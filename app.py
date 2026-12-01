import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Prediksi Stroke", page_icon="🧠", layout="centered")
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open('models/rf_stroke_model.pkl', 'rb') as f:
        return pickle.load(f)

model_data = load_model()
rf_model = model_data['model']
median_bmi = model_data['median_bmi']

with st.sidebar:
    st.title("Menu Sistem")
    st.markdown("---")
    menu = st.radio("Pilih Halaman:", ["1. Simulasi Prediksi Pasien", "2. Kinerja & Eksplorasi Data", "3. Validasi 20 Sampel Excel"])

# H1 Prediksi stroke
if menu == "1. Simulasi Prediksi Pasien":
    st.title("Prediksi Risiko Stroke")
    st.write("Sistem ini menggunakan 4 fitur utama (Usia, Glukosa, BMI, Status Merokok).")
    st.markdown("---")
    
    with st.form("form_prediksi"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Usia (Tahun)", 0, 120, 50)
            glucose = st.number_input("Rata-rata Gula Darah (Glukosa)", 0.0, 300.0, 100.0)
        with col2:
            bmi = st.number_input("Indeks Massa Tubuh (BMI)", 0.0, 100.0, float(round(median_bmi, 1)))
            smoking = st.selectbox("Status Merokok", ["Tidak Pernah Merokok", "Perokok / Mantan Perokok"])
            
        submit = st.form_submit_button("Analisis Risiko Pasien")
        
    if submit:
        smoke_val = 1 if smoking == "Perokok / Mantan Perokok" else 0
        input_data = pd.DataFrame({'age': [age], 'avg_glucose_level': [glucose], 'bmi': [bmi], 'smoking_status': [smoke_val]})
        
        prediksi = rf_model.predict(input_data)[0]
        probabilitas = rf_model.predict_proba(input_data)[0]
            
        st.markdown("### Hasil Analisis:")
        if prediksi == 1:
            st.error(f"⚠️ **BERISIKO TINGGI STROKE** (Probabilitas: {probabilitas[1]*100:.1f}%)")
        else:
            st.success(f"✅ **BERISIKO RENDAH** (Probabilitas Aman: {probabilitas[0]*100:.1f}%)")

        # transparansi proses ensamble learning (100 pohon)
        st.markdown("---")
        st.subheader("Proses Ensemble Learning (Voting 100 Decision Tree)")
        st.write("Keputusan akhir di atas diambil berdasarkan hasil agregasi (*voting*) dari 100 pohon keputusan independen di dalam model Random Forest:")

        # konversi ke array numpy untuk 100 pohon
        input_array = input_data.values
        daftar_pohon = []
        suara_stroke = 0
        suara_sehat = 0

        for i, tree in enumerate(rf_model.estimators_):
            pred_pohon = int(tree.predict(input_array)[0])
            prob_pohon = tree.predict_proba(input_array)[0]

            if pred_pohon == 1:
                suara_stroke += 1
                keputusan = "⚠️ Berisiko Stroke (1)"
            else:
                suara_sehat += 1
                keputusan = "✅ Tidak Stroke (0)"

            daftar_pohon.append({
                "ID Pohon": f"Tree-{i + 1}",
                "Keputusan Pohon": keputusan,
                "Keyakinan Aman (%)": f"{prob_pohon[0] * 100:.1f}%",
                "Keyakinan Stroke (%)": f"{prob_pohon[1] * 100:.1f}%"
            })

        # 1. ringkasan jumlah suara
        col_v1, col_v2, col_v3 = st.columns(3)
        col_v1.metric("Total Pohon (Estimators)", f"{len(rf_model.estimators_)} Pohon")
        col_v2.metric("Suara: Tidak Stroke (0)", f"{suara_sehat} Pohon")
        col_v3.metric("Suara: Berisiko Stroke (1)", f"{suara_stroke} Pohon")

        # 2. grafik batang oerbandingan suara
        df_voting = pd.DataFrame({
            "Jumlah Suara Pohon": [suara_sehat, suara_stroke]
        }, index=["Tidak Stroke (0)", "Berisiko Stroke (1)"])
        st.bar_chart(df_voting, color="#ff4b4b")

        # 3. tabel rincian 100 pohon
        with st.expander("🔍 Klik untuk melihat rincian suara masing-masing pohon (Tree-1 s/d Tree-100)"):
            df_detail_pohon = pd.DataFrame(daftar_pohon)
            st.dataframe(df_detail_pohon, use_container_width=True)
            st.caption("Catatan: Random Forest di Scikit-Learn menggunakan metode Soft Voting (merata-ratakan persentase keyakinan/probabilitas dari seluruh 100 pohon untuk menentukan hasil akhir).")

# H2 Kinerja & Eksplorasi data
elif menu == "2. Kinerja & Eksplorasi Data":
    st.title("Kinerja Model & Analisis Fitur")
    st.write("Halaman ini menampilkan metrik evaluasi dari algoritma Random Forest dan seberapa besar pengaruh masing-masing fitur medis terhadap prediksi stroke.")

    st.markdown("---")

    # 1. Evaluasi kinerja model
    st.subheader("1. Evaluasi Kinerja (Data Uji 20%)")
    col1, col2, col3 = st.columns(3)
    col1.metric(label="Akurasi Keseluruhan", value="86.20%")
    col2.metric(label="Recall (Deteksi Stroke)", value="56.00%")
    col3.metric(label="Deteksi Aman (Sehat)", value="88.00%")
    
    st.info("💡 **Penjelasan Medis:** Model ini menggunakan teknik **Random Oversampling (ROS)**. Angka Recall 56% menunjukkan keberhasilan sistem mendeteksi pasien yang benar-benar stroke pada dataset yang sangat tidak seimbang (*imbalanced data*). Tanpa ROS, model biasanya akan mengabaikan kelas minoritas dan Recall bernilai 0%.")

    st.markdown("---")

    # 2. Matriks Evaluasi (Confusion Matrix & Classification Report)
    st.subheader("2. Matriks Evaluasi (Confusion Matrix & Classification Report)")
    st.write("Hasil pengujian pada **1.022 data uji** (972 pasien tidak stroke dan 50 pasien stroke):")

    st.markdown("**Confusion Matrix**")
    df_cm = pd.DataFrame(
        {
            "Prediksi: Sehat (0)": ["853 (TN)", "22 (FN)"],
            "Prediksi: Stroke (1)": ["119 (FP)", "28 (TP)"]
        },
        index=["Aktual: Sehat (0)", "Aktual: Stroke (1)"]
    )
    st.dataframe(df_cm, use_container_width=True)
    st.caption("TN: True Negative | FP: False Positive | FN: False Negative | TP: True Positive")

    st.markdown("**Classification Report**")
    df_cr = pd.DataFrame(
        {
            "Precision": ["0.97", "0.19", "-", "0.58", "0.94"],
            "Recall": ["0.88", "0.56", "-", "0.72", "0.86"],
            "F1-Score": ["0.92", "0.28", "0.86", "0.60", "0.89"],
            "Support": [972, 50, 1022, 1022, 1022]
        },
        index=["0 (Tidak Stroke)", "1 (Stroke)", "Accuracy", "Macro Avg", "Weighted Avg"]
    )
    st.dataframe(df_cr, use_container_width=True)

    # 3. Tingkat Kepentingan Fitur
    st.subheader("3. Tingkat Kepentingan Fitur (*Feature Importance*)")
    st.write("Grafik di bawah ini menunjukkan seberapa kuat pengaruh setiap variabel di dalam pohon keputusan (berdasarkan nilai **Gini Gain**) saat menebak risiko stroke.")
    
    importances = rf_model.feature_importances_
    
    df_importance = pd.DataFrame({
        'Fitur Medis': ['Usia', 'Glukosa', 'BMI', 'Status Merokok'],
        'Kekuatan Pengaruh (%)': importances * 100
    }).set_index('Fitur Medis').sort_values(by='Kekuatan Pengaruh (%)', ascending=True)
    
    # Grafik
    st.bar_chart(df_importance, horizontal=True, color="#ff4b4b")
    
    st.caption("Semakin panjang batang grafik, semakin sering fitur tersebut digunakan oleh sistem untuk membelah ranting keputusan (Decision Tree).")

# H3 validasi excel
elif menu == "3. Validasi 20 Sampel Excel":
    st.title("Validasi Perhitungan Manual (20 Sampel)")
    st.write("Halaman ini membuktikan keselarasan antara algoritma sistem Python dengan 20 sampel perhitungan manual di Microsoft Excel.")
    
    data_20_sampel = [
        {"No Uji": 1, "Usia": 42, "Glukosa": 82.67, "BMI": 22.5, "Merokok": 0, "Aktual": 1},
        {"No Uji": 2, "Usia": 25, "Glukosa": 60.84, "BMI": 24.5, "Merokok": 0, "Aktual": 0},
        {"No Uji": 3, "Usia": 62, "Glukosa": 230.15, "BMI": 27.6, "Merokok": 1, "Aktual": 1},
        {"No Uji": 4, "Usia": 18, "Glukosa": 95.12, "BMI": 21.0, "Merokok": 0, "Aktual": 0},
        {"No Uji": 5, "Usia": 71, "Glukosa": 204.98, "BMI": 30.1, "Merokok": 1, "Aktual": 1},
        {"No Uji": 6, "Usia": 30, "Glukosa": 105.20, "BMI": 25.5, "Merokok": 0, "Aktual": 0},
        {"No Uji": 7, "Usia": 55, "Glukosa": 180.50, "BMI": 28.4, "Merokok": 1, "Aktual": 1},
        {"No Uji": 8, "Usia": 22, "Glukosa": 88.00, "BMI": 20.2, "Merokok": 0, "Aktual": 0},
        {"No Uji": 9, "Usia": 82, "Glukosa": 240.50, "BMI": 29.0, "Merokok": 1, "Aktual": 1},
        {"No Uji": 10, "Usia": 28, "Glukosa": 92.40, "BMI": 23.8, "Merokok": 0, "Aktual": 0},
        {"No Uji": 11, "Usia": 80, "Glukosa": 252.72, "BMI": 30.5, "Merokok": 1, "Aktual": 1},
        {"No Uji": 12, "Usia": 67, "Glukosa": 228.69, "BMI": 36.6, "Merokok": 1, "Aktual": 1},
        {"No Uji": 13, "Usia": 54, "Glukosa": 104.51, "BMI": 27.3, "Merokok": 1, "Aktual": 1},
        {"No Uji": 14, "Usia": 78, "Glukosa": 135.73, "BMI": 32.1, "Merokok": 1, "Aktual": 1},
        {"No Uji": 15, "Usia": 68, "Glukosa": 112.50, "BMI": 28.5, "Merokok": 1, "Aktual": 1},
        {"No Uji": 16, "Usia": 35, "Glukosa": 85.30, "BMI": 22.0, "Merokok": 0, "Aktual": 0},
        {"No Uji": 17, "Usia": 45, "Glukosa": 120.40, "BMI": 26.5, "Merokok": 0, "Aktual": 0},
        {"No Uji": 18, "Usia": 50, "Glukosa": 145.20, "BMI": 27.8, "Merokok": 1, "Aktual": 1},
        {"No Uji": 19, "Usia": 60, "Glukosa": 160.80, "BMI": 29.2, "Merokok": 1, "Aktual": 1},
        {"No Uji": 20, "Usia": 75, "Glukosa": 195.30, "BMI": 31.0, "Merokok": 1, "Aktual": 1},
    ]
    
    if st.button("Jalankan Pengujian 20 Sampel"):
        hasil_pengujian = []
        for sampel in data_20_sampel:
            input_df = pd.DataFrame({
                'age': [sampel['Usia']],
                'avg_glucose_level': [sampel['Glukosa']],
                'bmi': [sampel['BMI']],
                'smoking_status': [sampel['Merokok']]
            })
            
            prediksi_sistem = rf_model.predict(input_df)[0]
            status_prediksi = "✅ Tepat" if prediksi_sistem == sampel['Aktual'] else "❌ Meleset"
            
            hasil_pengujian.append({
                "No. Pasien": sampel['No Uji'],
                "Usia": sampel['Usia'],
                "Glukosa": sampel['Glukosa'],
                "Status Asli (Excel)": "Stroke" if sampel['Aktual'] == 1 else "Aman",
                "Tebakan Sistem Web": "Stroke" if prediksi_sistem == 1 else "Aman",
                "Kesesuaian": status_prediksi
            })
            
        df_hasil = pd.DataFrame(hasil_pengujian)
        st.dataframe(df_hasil, use_container_width=True)
        
        jumlah_benar = len(df_hasil[df_hasil['Kesesuaian'] == '✅ Tepat'])
        st.success(f"**Tingkat Kecocokan dengan Sampel:** {jumlah_benar} dari 20 pasien.")