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
    # 12. Dữ liệu cụm chồng lấn và mất cân bằng

    **Group_9 · FINCH (CVPR 2019) · Phân tích chuyên sâu**

    Dùng 1.530 mẫu giả lập, 10 thuộc tính, bốn nhóm kích thước 800/500/160/70. Thay đổi khoảng cách giữa các tâm cụm và lặp 5 seed để kiểm tra độ khó.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/rigorous/02_overlap_imbalance_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.rigorous import overlap_imbalance_study
    raw, summary = overlap_imbalance_study()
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
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, part in summary.groupby("method"):
        part = part.sort_values("gap")
        ax.errorbar(part["gap"], part["NMI_mean"], yerr=part["NMI_sd"], marker="o", capsize=3, label=name)
    ax.set_xlabel("Độ tách biệt giữa cụm (gap)")
    ax.set_ylabel("NMI trung bình")
    ax.set_title("Cụm chồng lấn: so sánh qua 5 seed")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Khi các tâm cụm gần nhau, FINCH có thể tách quá nhiều cụm.
    - Khoảng cách lớn hơn thường giúp NMI cải thiện, nhưng cần xem số cụm mà thuật toán tự chọn.
    - K-Means/Ward được cấp k=4 (oracle), nên có lợi thế khi so với FINCH auto.

    **Giới hạn quan trọng:** Dữ liệu tổng hợp, không phải dữ liệu khuôn mặt Table 3 của bài báo.
    """)
    return

if __name__ == "__main__":
    app.run()
