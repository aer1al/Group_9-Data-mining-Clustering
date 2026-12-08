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
    # 01. So sánh FINCH với K-Means và Ward

    **Group_9 · FINCH (CVPR 2019) · Thực nghiệm chính**

    Chạy FINCH trên Wine và Digits để xem kết quả khác K-Means và Ward như thế nào. Đây là các bộ dữ liệu thay thế có sẵn trong scikit-learn, không phải đặc trưng Mice và MNIST-CNN của tác giả.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/01_main_comparison.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.experiments import run_main
    frame = run_main()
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

    - FINCH tự chọn mức phân cấp theo silhouette, không dùng nhãn thật.
    - Các kết quả có chữ true-k hoặc oracle được biết trước số lớp để so sánh, nên không hoàn toàn cùng điều kiện với FINCH tự động.
    - NMI, ARI, ACC và silhouette cần đọc cùng nhau, không nên chỉ lấy một chỉ số để kết luận.

    **Giới hạn quan trọng:** Kết quả trên Wine/Digits chỉ là phép thử thay thế, không phải tái hiện đúng Table 2 của tác giả.
    """)
    return

if __name__ == "__main__":
    app.run()
