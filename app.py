import streamlit as st
import pandas as pd
import os
import html
import plotly.express as px

from pathlib import Path
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Perencana Keuangan",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
SOURCE_DIR = BASE_DIR / "sumber_data"
DATASET_DIR = BASE_DIR / "dataset"

SOURCE_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

CSV_FILE = DATASET_DIR / "transaksi_keuangan.csv"

st.title("Aplikasi Perencana Keuangan")
st.write("Kelola pemasukan, pengeluaran, dan target tabungan Anda")

# ==========================================
# 2. MEMBUAT SUMBER DATA HTML DEMO
# ==========================================

def buat_sumber_data():

    data = {
        "Makanan": [
            "makan nasi goreng",
            "membeli ayam goreng",
            "membeli roti",
            "makan bakso",
            "membeli mie ayam",
            "makan siang di restoran",
            "membeli sayuran",
            "membeli buah",
            "membeli sarapan",
        ],

        "Transportasi": [
            "membayar bensin mobil",
            "membayar bensin motor",
            "membayar tiket bus",
            "membayar tiket kereta",
            "membayar parkir",
            "membayar taksi",
            "membayar transportasi online",
            "membayar tol",
            "servis kendaraan",
            "membeli tiket perjalanan"
        ],

        "Pendidikan": [
            "membeli buku kuliah",
            "membayar uang kursus",
            "membeli alat tulis",
            "membayar biaya sekolah",
            "membeli buku komputer",
            "membayar biaya pelatihan",
            "membeli modul belajar",
            "membayar biaya ujian",
            "membeli perlengkapan belajar",
            "membayar biaya pendidikan"
        ],

        "Kesehatan": [
            "membeli vitamin",
            "membayar biaya dokter",
            "membeli obat",
            "membayar biaya rumah sakit",
            "membeli masker",
            "membayar pemeriksaan kesehatan",
            "membeli perlengkapan kesehatan",
            "membayar konsultasi dokter",
            "membeli obat batuk",
            "membayar biaya klinik"
        ],

        "Hiburan": [
            "membeli tiket bioskop",
            "berlangganan layanan film",
            "membeli tiket konser",
            "bermain game",
            "membeli perlengkapan hobi",
            "mengunjungi tempat wisata",
            "membeli tiket rekreasi",
            "bermain bowling",
            "membeli akses permainan",
            "mengunjungi taman hiburan"
        ]
    }

    # Membuat lima halaman HTML
    for nomor, (kategori, deskripsi) in enumerate(
        data.items(), start=1
    ):

        cards = ""

        for i, transaksi in enumerate(deskripsi):

            jumlah = 10000 + (i * 5000)

            cards += f"""
            <div class="transaksi"
                 data-category="{kategori}"
                 data-amount="{jumlah}">
                <p class="deskripsi">
                    {html.escape(transaksi)}
                </p>
                <span class="kategori">{kategori}</span>
                <span class="jumlah">{jumlah}</span>
            </div>
            """

        halaman = f"""
        <html>
        <head>
            <title>Data Transaksi {kategori}</title>
        </head>
        <body>
            <h1>Dataset Transaksi Keuangan</h1>
            {cards}
        </body>
        </html>
        """

        file_html = SOURCE_DIR / f"transaksi_{nomor}.html"

        file_html.write_text(
            halaman,
            encoding="utf-8"
        )


# ==========================================
# 3. WEB CRAWLING MENGGUNAKAN BEAUTIFULSOUP
# ==========================================

def crawling_data():

    hasil = []

    # Membaca semua halaman HTML
    for file in SOURCE_DIR.glob("*.html"):

        with open(file, "r", encoding="utf-8") as f:

            soup = BeautifulSoup(f, "html.parser")

            transaksi = soup.find_all(
                "div",
                class_="transaksi"
            )

            for item in transaksi:

                deskripsi = item.find(
                    "p",
                    class_="deskripsi"
                ).get_text(strip=True)

                kategori = item.get(
                    "data-category"
                )

                jumlah = item.get(
                    "data-amount"
                )

                hasil.append({
                    "deskripsi": deskripsi,
                    "jumlah": int(jumlah),
                    "kategori": kategori
                })

    df = pd.DataFrame(hasil)

    if df.empty:
        raise ValueError("Dataset hasil crawling kosong.")

    # Membersihkan data
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    df = df[
        (df["deskripsi"].str.strip() != "") &
        (df["jumlah"] > 0)
    ]

    df.to_csv(
        CSV_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    return df


# ==========================================
# 4. KLASIFIKASI MACHINE LEARNING
# ==========================================

def latih_model(df):

    X = df["deskripsi"].astype(str)
    y = df["kategori"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            MultinomialNB()
        )
    ])

    model.fit(X_train, y_train)

    prediksi = model.predict(X_test)

    akurasi = accuracy_score(
        y_test,
        prediksi
    )

    laporan = classification_report(
        y_test,
        prediksi,
        zero_division=0
    )

    return model, akurasi, laporan


# ==========================================
# 5. MENJALANKAN CRAWLING DAN MODEL
# ==========================================

if not any(SOURCE_DIR.glob("*.html")):
    buat_sumber_data()

try:

    df = crawling_data()

    model, akurasi, laporan = latih_model(df)

except Exception as e:

    st.error(f"Terjadi kesalahan: {e}")
    st.stop()


# ==========================================
# 6. MENYIMPAN TRANSAKSI PENGGUNA
# ==========================================

if "transaksi" not in st.session_state:
    st.session_state.transaksi = []


# ==========================================
# 7. SIDEBAR PERENCANAAN KEUANGAN
# ==========================================

st.sidebar.header("Pengaturan Keuangan")

pemasukan = st.sidebar.number_input(
    "Pemasukan Bulanan (Rp)",
    min_value=0,
    value=5000000,
    step=100000
)

target_tabungan = st.sidebar.number_input(
    "Target Tabungan (Rp)",
    min_value=0,
    value=1000000,
    step=100000
)


# ==========================================
# 8. FORM INPUT TRANSAKSI
# ==========================================

st.header("Tambahkan Transaksi")

with st.form("form_transaksi"):

    deskripsi = st.text_input(
        "Deskripsi Pengeluaran",
        placeholder="Contoh: membeli makan siang"
    )

    jumlah = st.number_input(
        "Jumlah Pengeluaran (Rp)",
        min_value=0,
        value=50000,
        step=5000
    )

    tanggal = st.date_input(
        "Tanggal Transaksi"
    )

    submit = st.form_submit_button(
        "Simpan Transaksi"
    )

    if submit:

        if deskripsi.strip() and jumlah > 0:

            kategori = model.predict(
                [deskripsi]
            )[0]

            st.session_state.transaksi.append({
                "tanggal": str(tanggal),
                "deskripsi": deskripsi,
                "jumlah": jumlah,
                "kategori": kategori
            })

            st.success(
                f"Transaksi berhasil disimpan! "
                f"Kategori: {kategori}"
            )

        else:
            st.warning(
                "Isi deskripsi dan jumlah pengeluaran."
            )


# ==========================================
# 9. MENGHITUNG KEUANGAN
# ==========================================

df_transaksi = pd.DataFrame(
    st.session_state.transaksi
)

if not df_transaksi.empty:

    total_pengeluaran = df_transaksi["jumlah"].sum()

    sisa_uang = pemasukan - total_pengeluaran

    saldo_tabungan = max(0, sisa_uang)

else:

    total_pengeluaran = 0
    sisa_uang = pemasukan
    saldo_tabungan = max(0, pemasukan)


# ==========================================
# 10. DASHBOARD KEUANGAN
# ==========================================

st.header("Dashboard Keuangan")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Pemasukan",
    f"Rp {pemasukan:,.0f}"
)

col2.metric(
    "Pengeluaran",
    f"Rp {total_pengeluaran:,.0f}"
)

col3.metric(
    "Sisa Uang",
    f"Rp {sisa_uang:,.0f}"
)

col4.metric(
    "Target Tabungan",
    f"Rp {target_tabungan:,.0f}"
)


# ==========================================
# 11. VISUALISASI PENGELUARAN
# ==========================================

if not df_transaksi.empty:

    st.subheader("Grafik Pengeluaran Berdasarkan Kategori")

    rekap = (
        df_transaksi.groupby("kategori")["jumlah"]
        .sum()
        .reset_index()
    )

    fig = px.pie(
        rekap,
        names="kategori",
        values="jumlah",
        title="Distribusi Pengeluaran"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Riwayat Transaksi")

    st.dataframe(
        df_transaksi,
        use_container_width=True
    )

    csv_user = df_transaksi.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "⬇️ Download Transaksi CSV",
        data=csv_user,
        file_name="transaksi_pengguna.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Belum ada transaksi. "
        "Silakan masukkan transaksi pertama."
    )


# ==========================================
# 12. ANALISIS TARGET TABUNGAN
# ==========================================

st.header("Analisis Target Tabungan")

if target_tabungan > 0:

    progress = min(
        saldo_tabungan / target_tabungan,
        1.0
    )

    st.progress(progress)

    st.write(
        f"Persentase target: {progress * 100:.1f}%"
    )

    if sisa_uang < 0:

        st.error(
            "Pengeluaran melebihi pemasukan. "
            "Periksa kembali anggaran Anda."
        )

    elif saldo_tabungan >= target_tabungan:

        st.success(
            "Target tabungan bulanan tercapai!"
        )

    else:

        st.warning(
            f"Masih membutuhkan Rp "
            f"{target_tabungan - saldo_tabungan:,.0f} "
            "untuk mencapai target."
        )


# ==========================================
# 13. HASIL DATA CRAWLING
# ==========================================

st.header("Dataset Hasil Crawling")

st.write(
    f"Total data transaksi: {len(df)}"
)

st.dataframe(
    df,
    use_container_width=True
)

st.download_button(
    "Download Dataset Crawling",
    data=df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="dataset_keuangan.csv",
    mime="text/csv"
)


# ==========================================
# 14. HASIL EVALUASI MACHINE LEARNING
# ==========================================

st.header("Evaluasi Klasifikasi")

st.metric(
    "Akurasi Naive Bayes",
    f"{akurasi * 100:.2f}%"
)

with st.expander("Lihat Classification Report"):

    st.text(laporan)

st.success(
    "Aplikasi Perencana Keuangan berhasil dijalankan."
)