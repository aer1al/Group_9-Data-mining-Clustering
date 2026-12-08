"""Group_9 FINCH marimo notebook. Use `marimo run notebooks` for a clean presentation."""
import marimo

app = marimo.App(width="medium")

@app.cell
def _():
    import marimo as mo
    return (mo,)

@app.cell
def _(mo):
    mo.md(r"""
    # 13. MLP với nhãn giả qua nhiều seed

    **Group_9 · FINCH (CVPR 2019) · Phân tích chuyên sâu**

    Lặp huấn luyện MLP với nhãn giả do FINCH tạo ra qua ba seed. Kiểm tra NMI trung bình, độ lệch chuẩn và sự thay đổi số cụm sau học đặc trưng.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/rigorous/03_deep_multiseed_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.rigorous import deep_multiseed
    raw, summary = deep_multiseed()
    return raw, summary

@app.cell
def _(mo):
    mo.md(r"""
    ## Bảng kết quả tổng hợp

    Giá trị trong bảng được tính trực tiếp từ lần chạy này. File CSV lưu cả kết quả từng seed để đối chiếu.
    """)
    return

@app.cell
def _(summary):
    summary.round(4)
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Kết quả theo từng lần lặp

    Bên dưới là một phần dữ liệu gốc để kiểm tra các lần chạy không bị chọn lọc.
    """)
    return

@app.cell
def _(raw):
    raw.head(15).round(4)
    return

@app.cell
def _(summary):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summary["stage"], summary["NMI_mean"], yerr=summary["NMI_sd"].fillna(0), capsize=4)
    ax.set_ylabel("NMI trung bình")
    ax.set_title("Đặc trưng ban đầu và đặc trưng sau MLP")
    ax.tick_params(axis="x", labelrotation=10)
    fig.tight_layout()
    fig
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Đọc NMI trung bình qua ba seed thay vì chọn lượt cao nhất.
    - MLP dùng tối đa 300 vòng huấn luyện; cần báo cáo ConvergenceWarning nếu xuất hiện.
    - Khác biệt về kiến trúc/đầu vào khiến không thể xem đây là tái hiện đúng Table 6.

    **Giới hạn quan trọng:** Chỉ có ba seed MLP, cần thận trọng nếu khái quát rằng deep learning luôn cải thiện FINCH.
    """)
    return

if __name__ == "__main__":
    app.run()
