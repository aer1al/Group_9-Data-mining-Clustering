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
    # 08. Thực nghiệm tương ứng Table 5: thời gian chạy

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu cấu trúc bài báo**

    Đo thời gian chạy FINCH, K-Means và Ward trên các kích thước dữ liệu nhỏ bằng cùng một máy. Mỗi cấu hình lặp lại nhiều lượt, lấy trung bình và độ lệch chuẩn.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/04_table5_runtime_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_table5_runtime
    frame = study_table5_runtime()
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
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Thời gian chạy còn phụ thuộc CPU, phiên bản thư viện và cách tính láng giềng.
    - Kết quả tính bằng giây trên máy của nhóm không so trực tiếp với máy tác giả năm 2019.
    - Muốn so tốc độ công bằng cần phân biệt FINCH chỉ dựng cây với FINCH có cả chọn mức bằng silhouette.

    **Giới hạn quan trọng:** Không sử dụng số giây đo được để khẳng định tốc độ giống Table 5 gốc vì cấu hình và quy mô khác nhau.
    """)
    return

if __name__ == "__main__":
    app.run()
