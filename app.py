import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd
import matplotlib.pyplot as plt

# Konfigurasi Halaman
st.set_page_config(
    page_title="Dashboard Aljabar Matriks - Jaringan Pipa Kilang 4x4",
    page_icon="🛢️",
    layout="wide"
)

st.title("🛢️ Dashboard Analisis Jaringan Pipa Kilang Minyak (Matriks 4×4)")
st.markdown(
    "Pemodelan Hukum Kekekalan Aliran Fluida menggunakan Sistem Persamaan Linier $A\\mathbf{x} = \\mathbf{b}$, "
    "Ruang Fundamental, *Least Squares*, Nilai Eigen, dan Dekomposisi Matriks."
)

# --- SIDEBAR: INPUT PARAMETER & SIMULASI KATUP ---
st.sidebar.header("⚙️ Parameter Jaringan Pipa")

st.sidebar.subheader("1. Debit Eksternal Simpul (b) [L/dtk]")
b1 = st.sidebar.number_input("Simpul 1 (Kiri - Distilasi)", value=40.0, step=5.0)
b2 = st.sidebar.number_input("Simpul 2 (Atas - Tangki Utara)", value=50.0, step=5.0)
b3 = st.sidebar.number_input("Simpul 3 (Kanan - Blending)", value=60.0, step=5.0)
b4 = st.sidebar.number_input("Simpul 4 (Bawah - Tangki Selatan)", value=50.0, step=5.0)

# Matriks Topologi Pipa 4x4 (Sesuai Laporan Portofolio)
A_np = np.array([
    [1.0,  0.0, -1.0, 1.0],
    [1.0,  1.0,  0.0, 0.0],
    [0.0,  1.0,  1.0, 0.0],
    [0.0,  0.0,  0.0, 1.0]
])
b_np = np.array([b1, b2, b3, b4])

A_sp = sp.Matrix(A_np.astype(int))
b_sp = sp.Matrix([sp.Rational(val).limit_denominator() for val in b_np])

# Cek konsistensi sistem
rank_A = int(A_sp.rank())
aug_sp = A_sp.row_join(b_sp)
rank_aug = int(aug_sp.rank())
is_consistent = (rank_A == rank_aug)

st.sidebar.subheader("2. Kontrol Katup Variabel Bebas (x₃ = t)")
# Hitung batas operasi valid x_i >= 0 jika konsisten
if is_consistent:
    # Dari RREF: x1 = (b1 - b4) + t, x2 = (b2 - b1 + b4) - t, x3 = t, x4 = b4
    c1 = b1 - b4
    c2 = b2 - b1 + b4
    t_min_valid = max(0.0, -c1)
    t_max_valid = max(t_min_valid + 10.0, c2)
    t_val = st.sidebar.slider(
        "Bukaan Katup Pipa 3 (t) [L/dtk]",
        min_value=float(min(0.0, t_min_valid - 10.0)),
        max_value=float(max(70.0, t_max_valid + 10.0)),
        value=float(np.clip(70.0 / 3.0, 0.0, 60.0)),
        step=0.5
    )
else:
    t_val = 0.0
    st.sidebar.warning("Sistem tidak konsisten! Menggunakan pendekatan Least Squares.")

# --- TAB NAVIGASI ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Skema Pipa & Solusi SPL (Tugas 1–2)",
    "📐 Ortogonalitas & Least Squares (Tugas 3–4)",
    "🧬 Nilai Eigen & Transformasi (Tugas 5–6)",
    "🧩 Dekomposisi LU, SVD & Sparsitas (Tugas 7)"
])

# =====================================================================
# TAB 1: SKEMA PIPA, RREF, RANK, DAN SOLUSI UMUM
# =====================================================================
with tab1:
    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.subheader("Skema Aliran Jaringan Pipa (4 Simpul, 4 Ruas)")
        if is_consistent:
            x1 = (b1 - b4) + t_val
            x2 = (b2 - b1 + b4) - t_val
            x3 = t_val
            x4 = b4
        else:
            x_ls = np.linalg.pinv(A_np) @ b_np
            x1, x2, x3, x4 = x_ls

        # Diagram Graphviz
        dot_code = f"""
        digraph Refinery {{
            rankdir=LR;
            bgcolor="transparent";
            node [shape=circle, style=filled, fillcolor="#1f77b4", fontcolor="white", fontname="Arial", width=1.1, fixedsize=true];
            edge [fontname="Arial", fontsize=11, penwidth=2];

            in1 [shape=none, style="", label="Suplai\\n{b1:.1f} L/dtk", fontcolor="#2ca02c"];
            in3 [shape=none, style="", label="Suplai\\n{b3:.1f} L/dtk", fontcolor="#2ca02c"];
            out2 [shape=none, style="", label="Keluar\\n{b2:.1f} L/dtk", fontcolor="#d62728"];
            out4 [shape=none, style="", label="Keluar\\n{b4:.1f} L/dtk", fontcolor="#d62728"];

            S1 [label="Simpul 1\\n(Kiri)"];
            S2 [label="Simpul 2\\n(Atas)"];
            S3 [label="Simpul 3\\n(Kanan)"];
            S4 [label="Simpul 4\\n(Bawah)"];

            in1 -> S1 [color="#2ca02c"];
            in3 -> S3 [color="#2ca02c"];
            S2 -> out2 [color="#d62728"];
            S4 -> out4 [color="#d62728"];

            S1 -> S2 [label=" x₁ = {x1:.2f} ", color="#ff7f0e"];
            S3 -> S2 [label=" x₂ = {x2:.2f} ", color="#ff7f0e"];
            S3 -> S1 [label=" x₃ = {x3:.2f} ", color="#ff7f0e"];
            S1 -> S4 [label=" x₄ = {x4:.2f} ", color="#ff7f0e"];
        }}
        """
        st.graphviz_chart(dot_code)

        if is_consistent:
            if x1 >= 0 and x2 >= 0 and x3 >= 0 and x4 >= 0:
                st.success(f"✅ Operasi Fisik Valid (Semua debit ≥ 0). Rentang aman: {max(0.0, b4 - b1):.1f} ≤ t ≤ {b2 - b1 + b4:.1f} L/dtk.")
            else:
                st.warning("⚠️ Terdapat debit bernilai negatif (aliran berbalik arah dari desain awal). Geser slider t ke rentang positif.")

    with col_right:
        st.subheader("Matriks SPL & Reduksi Baris (RREF)")
        c_mat1, c_mat2 = st.columns(2)
        with c_mat1:
            st.markdown("**Matriks Koefisien $A$ (4×4):**")
            st.dataframe(pd.DataFrame(A_np.astype(int), columns=["x₁", "x₂", "x₃", "x₄"], index=["S1", "S2", "S3", "S4"]))
        with c_mat2:
            st.markdown("**Vektor Konstanta $\\mathbf{b}$:**")
            st.dataframe(pd.DataFrame(b_np, columns=["b (L/dtk)"], index=["S1", "S2", "S3", "S4"]))

        st.metric("Status Konsistensi (Teorema Rouché–Capelli)",
                  "KONSISTEN (Tak Hingga Solusi)" if is_consistent else "TIDAK KONSISTEN",
                  f"Rank(A) = {rank_A}, Rank([A|b]) = {rank_aug}")

        rref_mat, pivots = aug_sp.rref()
        st.markdown("**Bentuk Eselon Baris Tereduksi (RREF) $[A \\mid \\mathbf{b}]$:**")
        st.dataframe(pd.DataFrame(np.array(rref_mat.tolist(), dtype=float), columns=["x₁", "x₂", "x₃", "x₄", "b"]))

        # Grafik Batang Debit
        fig, ax = plt.subplots(figsize=(6, 2.8))
        pipes = ["Pipa 1 (x₁)", "Pipa 2 (x₂)", "Pipa 3 (x₃)", "Pipa 4 (x₄)"]
        flows = [x1, x2, x3, x4]
        colors = ["#1f77b4" if v >= 0 else "#d62728" for v in flows]
        bars = ax.bar(pipes, flows, color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Debit (L/dtk)")
        ax.set_title("Distribusi Debit Aliran pada Setiap Pipa")
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}", ha="center", fontsize=9)
        st.pyplot(fig)

        residual_norm = np.linalg.norm(A_np @ np.array(flows) - b_np)
        st.info(f"**Verifikasi Galat Neraca Massa** $\\|A\\mathbf{{x}} - \\mathbf{{b}}\\|_2 = {residual_norm:.2e}$ | **Nullity(A)** = {4 - rank_A}")

# =====================================================================
# TAB 2: ORTOGONALITAS, SOLUSI NORMA MINIMUM & LEAST SQUARES
# =====================================================================
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Tugas 3: Solusi Norma Minimum")
        st.markdown("Meminimalkan total energi pemompaan $\\|\\mathbf{x}\\|_2$ melalui proyeksi ortogonal terhadap $\\text{Null}(A)$:")
        x_min_np = np.linalg.pinv(A_np) @ b_np
        df_xmin = pd.DataFrame({
            "Variabel Pipa": ["x₁", "x₂", "x₃ (t_min)", "x₄"],
            "Debit Optimal (L/dtk)": np.round(x_min_np, 4)
        })
        st.table(df_xmin)
        st.write(f"**Norma Euclidean Minimum** $\\|\\mathbf{{x}}_{{\\min}}\\|_2 = {np.linalg.norm(x_min_np):.4f}$ L/dtk")
        st.markdown("Basis Ruang Null $\\mathbf{v} = [1, -1, 1, 0]^T$ tegak lurus terhadap seluruh baris matriks $A$ ($A\\mathbf{v} = \\mathbf{0}$).")

    with col2:
        st.subheader("Tugas 4: Simulasi Sensor Error (Least Squares)")
        st.markdown("Ubah pembacaan sensor $\\tilde{\\mathbf{b}}$ untuk mensimulasikan data tidak konsisten:")
        b4_tilde = st.number_input("Gangguan Sensor pada Simpul 4 (b̃₄)", value=54.0, step=1.0)
        b_tilde_np = np.array([b1, b2, b3, b4_tilde])

        x_hat_np = np.linalg.pinv(A_np) @ b_tilde_np
        Ax_hat_np = A_np @ x_hat_np
        e_np = b_tilde_np - Ax_hat_np

        df_ls = pd.DataFrame({
            "Simpul": ["S1", "S2", "S3", "S4"],
            "Sensor (b̃)": b_tilde_np,
            "Prediksi (Ax̂)": np.round(Ax_hat_np, 2),
            "Residual (e)": np.round(e_np, 2)
        })
        st.dataframe(df_ls)
        st.write(f"**Norma Residual** $\\|\\mathbf{{e}}\\|_2 = {np.linalg.norm(e_np):.4f}$ L/dtk")
        st.write(f"**Cek Ortogonalitas** $A^T \\mathbf{{e}} = {np.round(A_np.T @ e_np, 4).tolist()}$")

# =====================================================================
# TAB 3: NILAI EIGEN, DIAGONALISASI & TRANSFORMASI LINIER
# =====================================================================
with tab3:
    col_eig, col_lin = st.columns(2)

    with col_eig:
        st.subheader("Tugas 5: Nilai Eigen & Diagonalisasi")
        eigvals, eigvecs = np.linalg.eig(A_np)
        df_eig = pd.DataFrame({
            "Nilai Eigen (λ)": [f"{val.real:.4f} + {val.imag:.4f}j" if abs(val.imag) > 1e-6 else f"{val.real:.4f}" for val in eigvals],
            "Tipe": ["Kompleks Konjugat" if abs(val.imag) > 1e-6 else "Real" for val in eigvals]
        })
        st.table(df_eig)
        st.markdown(
            "- **Diagonalisasi atas $\\mathbb{C}$:** **Dapat didiagonalisasi** (memiliki 4 nilai eigen berbeda).\n"
            "- **Diagonalisasi atas $\\mathbb{R}$:** **Tidak dapat didiagonalisasi** karena terdapat sepasang nilai eigen kompleks."
        )

    with col_lin:
        st.subheader("Tugas 6: Transformasi Linier T(x) = Ax")
        st.markdown("Uji pemetaan vektor debit uji $\\mathbf{x}_{\\text{uji}}$ ke ruang hasil:")
        u1 = st.number_input("x₁ uji", value=20.0)
        u2 = st.number_input("x₂ uji", value=10.0)
        u3 = st.number_input("x₃ uji", value=10.0)
        u4 = st.number_input("x₄ uji", value=30.0)
        x_uji = np.array([u1, u2, u3, u4])
        Tx_uji = A_np @ x_uji
        st.write("**Hasil Transformasi $T(\\mathbf{x}_{\\text{uji}}) = A\\mathbf{x}_{\\text{uji}}$:**", np.round(Tx_uji, 2).tolist())
        st.info(f"**Teorema Rank–Nullity:** $\\text{{rank}}(T) + \\text{{nullity}}(T) = {rank_A} + {4 - rank_A} = 4 = \\dim(\\mathbb{{R}}^4)$")

# =====================================================================
# TAB 4: DEKOMPOSISI LU, SVD & SPARSITAS
# =====================================================================
with tab4:
    c_lu, c_svd, c_sp = st.columns(3)

    with c_lu:
        st.subheader("Dekomposisi LU")
        L_sp, U_sp, _ = A_sp.LUdecomposition()
        st.markdown("**Matriks Segitiga Bawah ($L$):**")
        st.dataframe(pd.DataFrame(np.array(L_sp.tolist(), dtype=float)))
        st.markdown("**Matriks Segitiga Atas ($U$):**")
        st.dataframe(pd.DataFrame(np.array(U_sp.tolist(), dtype=float)))
        st.caption("Pivot nol pada baris ke-4 matriks U menandakan det(A) = 0 (matriks singular).")

    with c_svd:
        st.subheader("Nilai Singular (SVD)")
        U_svd, S_svd, Vt_svd = np.linalg.svd(A_np)
        df_svd = pd.DataFrame({
            "Indeks": ["σ₁", "σ₂", "σ₃", "σ₄"],
            "Nilai Singular": np.round(S_svd, 4)
        })
        st.table(df_svd)
        st.caption("σ₄ = 0 memvalidasi rank(A) = 3 dan menjadi dasar perhitungan pseudoinvers A⁺.")

    with c_sp:
        st.subheader("Sparsitas Matriks A")
        zero_count = np.sum(A_np == 0)
        total_el = A_np.size
        sparsity = (zero_count / total_el) * 100
        st.metric("Tingkat Sparsitas", f"{sparsity:.2f}%", f"{zero_count} nol dari {total_el} elemen")

        fig_sp, ax_sp = plt.subplots(figsize=(3.5, 3))
        ax_sp.spy(A_np, markersize=15, color="#1f77b4")
        ax_sp.set_title("Pola Elemen Tak-Nol Matriks A")
        st.pyplot(fig_sp)