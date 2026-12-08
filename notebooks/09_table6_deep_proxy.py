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
    # 09. Thực nghiệm tương ứng Table 6: học đặc trưng với nhãn giả

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu cấu trúc bài báo**

    Dùng nhãn giả FINCH tạo ra để huấn luyện MLP rồi phân cụm lại trên biểu diễn mới. Nhãn Digits thật chỉ dùng để đánh giá sau khi train.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/05_table6_deep_proxy.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_table6_deep_proxy
    frame = study_table6_deep_proxy()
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

    - So sánh trực tiếp NMI trước và sau MLP; xem notebook 13 để đánh giá nhiều seed.
    - MLP dùng tối đa 300 vòng huấn luyện; không có cảnh báo không đồng nghĩa bảo đảm tối ưu toàn cục.
    - Kiến trúc MLP và dữ liệu của nhóm không trùng với thiết lập deep clustering gốc.

    **Giới hạn quan trọng:** Đây là thí nghiệm học nhãn giả đơn giản của nhóm, không phải tái hiện đúng kiến trúc Table 6 của FINCH.
    """)
    return

if __name__ == "__main__":
    app.run()
