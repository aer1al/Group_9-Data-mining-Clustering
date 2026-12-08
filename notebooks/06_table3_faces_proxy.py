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
    # 06. Thực nghiệm tương ứng Table 3: dữ liệu giả lập kiểu embedding

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu cấu trúc bài báo**

    Tạo dữ liệu giả lập 48 chiều để xem FINCH xử lý các nhóm có độ tách biệt và mức mất cân bằng khác nhau. Đây chỉ là phép thử thay thế hướng đến chủ đề phân cụm khuôn mặt.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/02_table3_face_proxy.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_table3_faces_proxy
    frame = study_table3_faces_proxy()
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

    - Khi dữ liệu tách biệt quá dễ, nhiều thuật toán có thể đạt NMI bằng 1; kết quả đó không chứng minh thuật toán đủ tốt trên khuôn mặt thật.
    - So sánh chế độ auto và oracle-k cho thấy việc biết trước số cụm có thể làm thay đổi kết quả.
    - Không được viết đây là thí nghiệm khuôn mặt thực tế của tác giả.

    **Giới hạn quan trọng:** Tất cả các nhóm ở notebook này đều dùng dữ liệu tổng hợp, KHÔNG phải ảnh hoặc embedding khuôn mặt thật.
    """)
    return

if __name__ == "__main__":
    app.run()
