import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.optimize import linprog

st.set_page_config(page_title="ALM Scenario Lab", page_icon="📊", layout="wide")

st.title("ALM Scenario Lab")
st.caption("Công cụ thực nghiệm phân bổ tài sản và đáp ứng nghĩa vụ nợ của công ty bảo hiểm")
st.info(
    "Mô hình minh họa quy hoạch ngẫu nhiên hai giai đoạn: quyết định phân bổ ban đầu "
    "được dùng chung cho mọi kịch bản; sau khi biết kịch bản năm 1, công ty mới quyết định "
    "phân bổ lại. Số liệu mặc định là giả định phục vụ học tập, không phải dữ liệu thị trường."
)

st.sidebar.header("1. Dữ liệu công ty")
capital = st.sidebar.number_input("Vốn ban đầu (tỷ đồng)", min_value=1.0, value=100.0, step=5.0)
liability1 = st.sidebar.number_input("Nợ phải trả cuối năm 1 (tỷ đồng)", min_value=0.0, value=30.0, step=5.0)
liability2 = st.sidebar.number_input("Nợ phải trả cuối năm 2 (tỷ đồng)", min_value=0.0, value=40.0, step=5.0)
stock_cap = st.sidebar.slider("Tỷ lệ cổ phiếu tối đa (%)", 0, 100, 50) / 100
bond_cap = st.sidebar.slider("Tỷ lệ trái phiếu tối đa (%)", 0, 100, 60) / 100

st.sidebar.header("2. Xác suất các kịch bản")
prob_good = st.sidebar.number_input("Kịch bản tốt (%)", 0, 100, 30)
prob_normal = st.sidebar.number_input("Kịch bản bình thường (%)", 0, 100, 50)
prob_bad = st.sidebar.number_input("Kịch bản xấu (%)", 0, 100, 20)
probabilities = np.array([prob_good, prob_normal, prob_bad], dtype=float) / 100
prob_sum = probabilities.sum()

st.subheader("3. Điều chỉnh tỷ suất sinh lời")
default_returns = pd.DataFrame({
    "Kịch bản": ["Tốt", "Bình thường", "Xấu"],
    "Xác suất (%)": [prob_good, prob_normal, prob_bad],
    "Tiền gửi năm 1 (%)": [5.0, 5.0, 4.0],
    "Trái phiếu năm 1 (%)": [10.0, 7.0, 2.0],
    "Cổ phiếu năm 1 (%)": [20.0, 12.0, -20.0],
    "Tiền gửi năm 2 (%)": [5.0, 5.0, 4.0],
    "Trái phiếu năm 2 (%)": [10.0, 7.0, 3.0],
    "Cổ phiếu năm 2 (%)": [18.0, 12.0, -15.0],
})
edited = st.data_editor(default_returns, use_container_width=True, hide_index=True,
                        disabled=["Kịch bản", "Xác suất (%)"])

st.caption("Có thể sửa trực tiếp các tỷ suất sinh lời trong bảng. Xác suất được lấy từ phần nhập ở thanh bên.")

if st.button("▶ Chạy thực nghiệm", type="primary", use_container_width=True):
    if not np.isclose(prob_sum, 1.0):
        st.error(f"Tổng xác suất hiện là {prob_sum*100:.1f}%. Vui lòng điều chỉnh để bằng 100%.")
        st.stop()

    r1 = edited[["Tiền gửi năm 1 (%)", "Trái phiếu năm 1 (%)", "Cổ phiếu năm 1 (%)"]].to_numpy(float) / 100
    r2 = edited[["Tiền gửi năm 2 (%)", "Trái phiếu năm 2 (%)", "Cổ phiếu năm 2 (%)"]].to_numpy(float) / 100
    p = probabilities

    # Biến quyết định: x[0:3] là phân bổ ban đầu; y[s,0:3] là phân bổ lại sau kịch bản s.
    n = 12
    c = np.zeros(n)
    for s in range(3):
        c[3 + 3*s: 6 + 3*s] = -p[s] * (1 + r2[s])  # linprog tối thiểu hóa

    A_eq, b_eq = [], []
    A_ub, b_ub = [], []

    # Vốn ban đầu được phân bổ hết.
    row = np.zeros(n); row[:3] = 1
    A_eq.append(row); b_eq.append(capital)

    for s in range(3):
        # Tổng tiền tái đầu tư bằng tài sản sau năm 1 trừ nghĩa vụ năm 1.
        row = np.zeros(n)
        row[:3] = -(1 + r1[s])
        row[3 + 3*s: 6 + 3*s] = 1
        A_eq.append(row); b_eq.append(-liability1)

        # Đảm bảo đủ tài sản thanh toán nợ năm 2.
        row = np.zeros(n)
        row[3 + 3*s: 6 + 3*s] = -(1 + r2[s])
        A_ub.append(row); b_ub.append(-liability2)

        # Giới hạn tỷ trọng trái phiếu và cổ phiếu ở giai đoạn tái đầu tư.
        start = 3 + 3*s
        row = np.zeros(n); row[start + 2] = 1; row[start:start+3] -= stock_cap
        A_ub.append(row); b_ub.append(0)
        row = np.zeros(n); row[start + 1] = 1; row[start:start+3] -= bond_cap
        A_ub.append(row); b_ub.append(0)

    # Giới hạn tỷ trọng ở danh mục ban đầu.
    row = np.zeros(n); row[2] = 1; row[:3] -= stock_cap
    A_ub.append(row); b_ub.append(0)
    row = np.zeros(n); row[1] = 1; row[:3] -= bond_cap
    A_ub.append(row); b_ub.append(0)

    result = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                     A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                     bounds=[(0, None)] * n, method="highs")

    if not result.success:
        st.error("Không tìm được phương án khả thi. Hãy kiểm tra vốn, nghĩa vụ nợ, tỷ suất sinh lời và giới hạn đầu tư.")
        st.caption("Có thể công ty không đủ tài sản để thanh toán nghĩa vụ trong ít nhất một kịch bản.")
        st.stop()

    x = result.x[:3]
    names = ["Tiền gửi", "Trái phiếu", "Cổ phiếu"]
    rows = []
    for s, scenario in enumerate(["Tốt", "Bình thường", "Xấu"]):
        y = result.x[3 + 3*s:6 + 3*s]
        after1 = float(np.dot(x, 1 + r1[s]))
        available = after1 - liability1
        terminal = float(np.dot(y, 1 + r2[s]))
        rows.append({
            "Kịch bản": scenario,
            "Xác suất (%)": p[s] * 100,
            "Tài sản cuối năm 1": after1,
            "Còn lại sau trả nợ năm 1": available,
            "Tài sản cuối năm 2": terminal,
            "Thặng dư sau trả nợ năm 2": terminal - liability2
        })

    outcomes = pd.DataFrame(rows)
    expected_surplus = float(np.dot(p, outcomes["Thặng dư sau trả nợ năm 2"]))
    initial_df = pd.DataFrame({"Loại tài sản": names, "Phân bổ tối ưu (tỷ đồng)": x})

    st.success("Đã tìm được phương án phân bổ tối ưu theo các dữ liệu và ràng buộc đã nhập.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Vốn ban đầu", f"{capital:,.2f} tỷ")
    m2.metric("Thặng dư kỳ vọng cuối năm 2", f"{expected_surplus:,.2f} tỷ")
    m3.metric("Tổng xác suất", f"{prob_sum*100:.0f}%")

    st.subheader("4. Danh mục đầu tư ban đầu tối ưu")
    st.dataframe(initial_df.style.format({"Phân bổ tối ưu (tỷ đồng)": "{:,.2f}"}), use_container_width=True)
    fig1 = px.pie(initial_df, names="Loại tài sản", values="Phân bổ tối ưu (tỷ đồng)",
                  title="Cơ cấu phân bổ vốn ban đầu")
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("5. Kết quả theo từng kịch bản")
    st.dataframe(outcomes.style.format({
        "Xác suất (%)": "{:.1f}", "Tài sản cuối năm 1": "{:,.2f}",
        "Còn lại sau trả nợ năm 1": "{:,.2f}", "Tài sản cuối năm 2": "{:,.2f}",
        "Thặng dư sau trả nợ năm 2": "{:,.2f}"
    }), use_container_width=True)
    fig2 = px.bar(outcomes, x="Kịch bản", y="Thặng dư sau trả nợ năm 2",
                  color="Kịch bản", title="Thặng dư cuối kỳ theo kịch bản (tỷ đồng)")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("6. Nhận xét kết quả")
    worst = outcomes.loc[outcomes["Thặng dư sau trả nợ năm 2"].idxmin()]
    best = outcomes.loc[outcomes["Thặng dư sau trả nợ năm 2"].idxmax()]
    st.write(f"- Thặng dư kỳ vọng cuối năm 2 là **{expected_surplus:,.2f} tỷ đồng**.")
    st.write(f"- Kịch bản có thặng dư cao nhất: **{best['Kịch bản']}** ({best['Thặng dư sau trả nợ năm 2']:,.2f} tỷ đồng).")
    st.write(f"- Kịch bản có thặng dư thấp nhất: **{worst['Kịch bản']}** ({worst['Thặng dư sau trả nợ năm 2']:,.2f} tỷ đồng).")
    st.write("- Khi thay đổi vốn, nghĩa vụ nợ, xác suất hoặc tỷ suất sinh lời, hãy nhấn chạy lại để so sánh phương án tối ưu mới.")

    csv = outcomes.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Tải kết quả thực nghiệm (CSV)", csv, "ket_qua_ALM.csv", "text/csv")

with st.expander("Mô hình toán học được sử dụng"):
    st.markdown(r"""
**Biến quyết định**

- $x_i$: số vốn ban đầu đầu tư vào tài sản $i$, dùng chung cho mọi kịch bản.
- $y_{si}$: số tiền tái đầu tư vào tài sản $i$ sau khi quan sát kịch bản $s$.

**Hàm mục tiêu**

$$
\max \sum_s p_s\left[\sum_i y_{si}(1+r^{(2)}_{si})-L_2\right]
$$

**Ràng buộc chính**

$$
\sum_i x_i = C
$$

$$
\sum_i y_{si} = \sum_i x_i(1+r^{(1)}_{si}) - L_1, \quad \forall s
$$

$$
\sum_i y_{si}(1+r^{(2)}_{si}) \ge L_2, \quad \forall s
$$

Kèm theo các giới hạn tỷ trọng đầu tư và điều kiện không âm. $p_s$ là xác suất kịch bản; $r^{(1)}, r^{(2)}$ là tỷ suất sinh lời; $L_1, L_2$ là nghĩa vụ nợ ở năm 1 và năm 2.
""")

st.caption("Lưu ý học thuật: Đây là mô hình minh họa hai giai đoạn có quyết định tái đầu tư theo kịch bản. Muốn mô phỏng nhiều giai đoạn hơn, cần mở rộng cây kịch bản và các biến quyết định tương ứng.")
