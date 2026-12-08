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
    # 14. Đo thời gian theo cách công bằng hơn

    **Group_9 · FINCH (CVPR 2019) · Phân tích chuyên sâu**

    Tách thời gian FINCH chỉ dựng cây khỏi thời gian FINCH vừa dựng cây vừa chọn phân hoạch theo silhouette. Đo 3 lần ở mỗi quy mô và so sánh với K-Means/Ward.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/rigorous/04_fair_runtime_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.rigorous import fair_runtime_study
    raw, summary = fair_runtime_study()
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
        part = part.sort_values("n")
        ax.plot(part["n"], part["mean_seconds"], marker="o", label=name)
    ax.set_xlabel("Số mẫu n")
    ax.set_ylabel("Thời gian trung bình (giây)")
    ax.set_title("Chi phí chạy theo kích thước dữ liệu")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Dựng cây FINCH và chọn mức bằng silhouette là hai khoản chi phí khác nhau.
    - K-Means/Ward được biết k thật và kết quả thời gian chỉ phản ánh quy mô nhỏ trên máy của nhóm.
    - Không suy ra độ phức tạp tuyến tính của toàn thuật toán chỉ từ một vài phép đo n nhỏ.

    **Giới hạn quan trọng:** Bảng thời gian là kết quả trên máy chạy hiện tại, không phải máy tác giả.
    """)
    return

if __name__ == "__main__":
    app.run()
