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
    # 07. Thực nghiệm tương ứng Table 4: thay đổi quy mô dữ liệu

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu cấu trúc bài báo**

    Lấy mẫu lại dữ liệu Digits để khảo sát số cụm và chất lượng phân hoạch khi số quan sát tăng. Đây không phải bản MNIST nhiều triệu mẫu trong nghiên cứu FINCH.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/03_table4_large_proxy.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_table4_large_proxy
    frame = study_table4_large_proxy()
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

    - Lấy mẫu lại có thể tạo ra các điểm trùng nhau; quan hệ láng giềng của FINCH chịu ảnh hưởng mạnh từ điều này.
    - Số cụm tự chọn quá lớn cần được xem là một dấu hiệu phải phân tích, không được xóa khỏi bảng.
    - Một thí nghiệm nhỏ trên laptop không đủ để kết luận tốc độ trên hàng triệu mẫu.

    **Giới hạn quan trọng:** Đây là phép kiểm tra áp lực bằng Digits lấy mẫu lại, khác về quy mô và đặc trưng so với Table 4 gốc.
    """)
    return

if __name__ == "__main__":
    app.run()
