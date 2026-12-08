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
    # 05. Thực nghiệm tương ứng Table 2: phân cụm cơ bản

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu cấu trúc bài báo**

    So sánh FINCH với K-Means và Ward trên Wine/Digits trong cùng bộ đặc trưng. Cách làm tương ứng mục tiêu so sánh thuật toán của Table 2, nhưng đầu vào không giống tác giả.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/01_table2_small_comparison.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_table2_offline
    frame = study_table2_offline()
    return (frame,)

@app.cell
def _(mo):
    mo.md(r"""
    ## Bảng kết quả thực nghiệm

    Các giá trị được tính bằng code của nhóm và lưu lại vào file CSV; đây không phải số liệu chép từ tác giả.
    """)
    return

@app.cell
def _(frame):
    frame.round(4)
    return

@app.cell
def _(frame):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if "dataset" in frame.columns and "method" in frame.columns and "NMI" in frame.columns:
        plot_frame = frame.pivot_table(index="dataset", columns="method", values="NMI", aggfunc="mean")
        plot_frame.plot.bar(ax=ax, rot=15)
        ax.legend(fontsize=7, loc="best")
        ax.set_ylabel("NMI")
    elif "method" in frame.columns and "NMI" in frame.columns:
        ax.bar(frame["method"], frame["NMI"])
        ax.set_ylabel("NMI")
        ax.tick_params(axis="x", labelrotation=25)
    else:
        ax.text(0.5, 0.5, "Xem bảng phía trên", ha="center", va="center")
    ax.set_title("Đối chiếu chất lượng phân cụm")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Đọc kèm số cụm pred_k, vì FINCH auto có thể chọn số cụm khác k thật.
    - Chỉ đối chiếu với số liệu tác giả nếu nguồn đặc trưng và cách đánh giá thật sự khớp.
    - Bảng đánh giá của nhóm là kết quả chạy mới, không phải số liệu sao chép từ bài báo.

    **Giới hạn quan trọng:** Wine và Digits là offline proxy, không thể coi là kết quả Mice/MNIST-CNN từ bài báo.
    """)
    return

if __name__ == "__main__":
    app.run()
