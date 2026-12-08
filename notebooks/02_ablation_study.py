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
    # 02. Ablation: thay đổi các thành phần của FINCH

    **Group_9 · FINCH (CVPR 2019) · Ablation study**

    Thử ba thay đổi nhỏ: dùng medoid thay mean, chỉ giữ cạnh láng giềng gần nhất hai chiều và thay khoảng cách Euclid bằng cosine. Mục đích là tìm xem thành phần nào ảnh hưởng rõ nhất đến phân hoạch.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/02_ablation.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.experiments import run_ablation
    frame = run_ablation()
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

    - Medoid có thể khiến tâm đại diện thay đổi ở các mức phân cấp sau.
    - Chỉ giữ liên kết hai chiều là thay đổi thực sự quy tắc kết nối của FINCH, có nguy cơ chia quá nhiều cụm.
    - Chỉ bỏ cạnh cùng láng giềng trong đồ thị vô hướng không làm đổi thành phần liên thông nếu cạnh trực tiếp vẫn giữ, vì có đường đi qua láng giềng chung.

    **Giới hạn quan trọng:** Đây là ablation do nhóm thiết kế trên Wine, không phải tất cả phép thử của bài báo gốc.
    """)
    return

if __name__ == "__main__":
    app.run()
