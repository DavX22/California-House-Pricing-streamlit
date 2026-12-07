import streamlit as st
import pandas as pd
import numpy as np
import pickle
from transformers import Ratios

st.set_page_config(page_title="EDA & Streamlit California Housing", layout="wide")

@st.cache_resource
def load_model():
    with open("model_housing_eda.pkl", "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    return pd.read_csv('housing.csv')

model = load_model()
df_housing = load_data()

st.sidebar.title("Navigasi Modul Web")
menu = st.sidebar.selectbox(
    "Pilih Modul / Halaman:",
    ("Bab 1-2: Elemen Dasar Streamlit", "Eksplorasi & Visualisasi Data EDA", "Prediksi Harga Rumah (Model EDA)")
)

st.sidebar.divider()
st.sidebar.info("Dava Ferandy (241011402975), Fahmi Abror Sodikin (241011400441), Mayyasyah Nur Azzizah (241011402291) - UNPAM Teknik Informatika")

if menu == "Bab 1-2: Elemen Dasar Streamlit":
    st.title("Aplikasi Web Streamlit Pertama")
    st.header("Praktik Modul Bab 1 dan Bab 2 Berbasis Buku Abu Tholib")
    st.subheader("Pengenalan Elemen Antarmuka & Formatting Streamlit")
    st.caption("Dibuat untuk memenuhi latihan praktikum berbasis web framework Streamlit.")
    st.divider()

    st.markdown("Teks ini memiliki format **Bold**, berwarna :blue[Biru], dan :green[Hijau].")
    st.markdown("Rumus Identitas Pythagoras: :green[$\\sqrt{x^2+y^2}=1$]")
    st.latex(r''' RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2} ''')

    sample_code = '''def hello_streamlit():
    print("Halo, Selamat Belajar Streamlit!")'''
    st.code(sample_code, language='python')

    st.divider()
    st.header("Demonstrasi Metrik & Grafik Sampel")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total Baris Data", f"{df_housing.shape[0]}", "Baris")
    col_m2.metric("Total Kolom Data", f"{df_housing.shape[1]}", "Atribut")
    col_m3.metric("Rata-rata Usia Rumah", f"{df_housing['housing_median_age'].mean():.1f}", "Tahun")

    chart_sample_data = pd.DataFrame(
        np.random.randn(10, 3),
        columns=['Kolom1', 'Kolom2', 'Kolom3']
    )
    
    tab_line, tab_area, tab_bar = st.tabs(["Grafik Garis", "Grafik Area", "Grafik Batang"])
    with tab_line:
        st.line_chart(chart_sample_data)
    with tab_area:
        st.area_chart(chart_sample_data)
    with tab_bar:
        st.bar_chart(chart_sample_data)

elif menu == "Eksplorasi & Visualisasi Data EDA":
    st.title("Eksplorasi Dataset California Housing")
    st.write("Visualisasi interaktif dataset hasil Exploratory Data Analysis (EDA).")

    st.subheader("Tabel Dataframe Housing")
    num_rows = st.slider("Pilih jumlah baris data yang ingin ditampilkan:", 5, 50, 10)
    st.dataframe(df_housing.head(num_rows))

    st.divider()

    st.subheader("Peta Sebaran Lokasi Rumah di California (`st.map`)")
    map_data = df_housing[['latitude', 'longitude']].rename(columns={'latitude': 'lat', 'longitude': 'lon'})
    st.map(map_data.head(1000))

    st.divider()

    st.subheader("Filter Data Berdasarkan Kategori Ocean Proximity")
    if 'ocean_proximity' in df_housing.columns:
        options_ocean = df_housing['ocean_proximity'].unique()
        selected_ocean = st.selectbox("Pilih Kategori Ocean Proximity:", options_ocean)
        
        filtered_df = df_housing[df_housing['ocean_proximity'] == selected_ocean]
        st.write(f"Menampilkan {len(filtered_df)} data untuk kategori: **{selected_ocean}**")
        st.dataframe(filtered_df[['housing_median_age', 'total_rooms', 'median_income', 'median_house_value']].head(10))
        
        st.write("Grafik Distribusi Nilai Rumah (Median House Value)")
        st.line_chart(filtered_df['median_house_value'].head(50))

    st.divider()
    st.subheader("Unduh Data Terfilter")
    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Data CSV",
        data=csv_data,
        file_name='filtered_housing_data.csv',
        mime='text/csv',
    )

elif menu == "Prediksi Harga Rumah (Model EDA)":
    st.title("Form Prediksi Harga Rumah (Random Forest Pipeline)")
    st.write("Masukkan nilai fitur properti untuk memprediksi **Median House Value** secara real-time.")

    with st.form("form_prediksi"):
        col1, col2 = st.columns(2)
        
        with col1:
            longitude = st.number_input("Longitude", value=-122.23)
            latitude = st.number_input("Latitude", value=37.88)
            housing_median_age = st.number_input("Housing Median Age", value=41.0)
            total_rooms = st.number_input("Total Rooms", value=880.0)
            total_bedrooms = st.number_input("Total Bedrooms", value=129.0)
            
        with col2:
            population = st.number_input("Population", value=322.0)
            households = st.number_input("Households", value=126.0)
            median_income = st.number_input("Median Income", value=8.3252)
            ocean_proximity = st.selectbox("Ocean Proximity", df_housing['ocean_proximity'].unique())

        submit_btn = st.form_submit_button("Prediksi Harga Rumah")

        if submit_btn:
            input_data = pd.DataFrame({
                'longitude': [longitude],
                'latitude': [latitude],
                'housing_median_age': [housing_median_age],
                'total_rooms': [total_rooms],
                'total_bedrooms': [total_bedrooms],
                'population': [population],
                'households': [households],
                'median_income': [median_income],
                'ocean_proximity': [ocean_proximity]
            })

            prediction = model.predict(input_data)
            st.success(f"Hasil Prediksi Median House Value: **US$ {prediction[0]:,.2f}**")