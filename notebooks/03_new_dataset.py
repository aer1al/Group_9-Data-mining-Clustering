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
    # 03. Kiểm tra FINCH trên dữ liệu mới

    **Group_9 · FINCH (CVPR 2019) · Thực nghiệm bổ sung**

    Sử dụng Wisconsin Breast Cancer gồm 569 mẫu và 30 thuộc tính để thử khả năng áp dụng FINCH sang loại dữ liệu khác. FINCH không nhìn nhãn chẩn đoán khi phân cụm.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/03_new_dataset.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.experiments import run_new
    frame = run_new()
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

    - Số cụm FINCH tự chọn có thể khác số lớp thật, nên ACC ghép nhãn một-một cần đọc thận trọng.
    - NMI và ARI phản ánh mức đồng nhất với nhãn tham chiếu, không phải chứng nhận mô hình phân loại bệnh.
    - K-Means và Ward trong bảng được biết số lớp, đây là điều kiện đối chứng có lợi thế.

    **Giới hạn quan trọng:** Breast Cancer là tập dữ liệu mới của nhóm, không nằm trong các bảng gốc của FINCH.
    """)
    return

if __name__ == "__main__":
    app.run()
