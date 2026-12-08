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
    # 10. Ablation: nhiễu qua nhiều lần chạy

    **Group_9 · FINCH (CVPR 2019) · Ablation study**

    Thêm nhiễu Gaussian ở nhiều mức và lặp 8 lần/điều kiện. Mục đích là xem xu hướng trung bình và độ phân tán, tránh kết luận dựa trên một seed may mắn.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/full_scope/06_ablation_noise_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.full_studies import study_robust_ablation
    frame = study_robust_ablation()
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

    - NMI trung bình đi xuống khi nhiễu lớn hơn không có nghĩa từng seed đều giảm.
    - Độ lệch chuẩn cho thấy mức độ không ổn định giữa những lần lặp.
    - Muốn giải thích cơ chế thay đổi, xem tiếp notebook 11 về láng giềng gần nhất.

    **Giới hạn quan trọng:** Nhiễu và cách tăng nhiễu do nhóm thiết kế, không phải phép kiểm chứng trực tiếp trên dữ liệu gốc.
    """)
    return

if __name__ == "__main__":
    app.run()
