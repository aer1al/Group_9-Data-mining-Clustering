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
    # 11. Cơ chế: nhiễu làm đổi láng giềng và phân hoạch

    **Group_9 · FINCH (CVPR 2019) · Phân tích chuyên sâu**

    Thử 20 seed trên Wine với năm mức nhiễu. Kiểm tra chuỗi tác động: thêm nhiễu → đổi first neighbor → thay đổi phân hoạch → chất lượng NMI/ARI biến động.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen (2019), *Efficient Parameter-Free Clustering Using First Neighbor Relations*.

    **Đầu ra được lưu ở:** `results/rigorous/01_neighbor_noise_summary.csv` (đường dẫn tương đối trong project).
    """)
    return

@app.cell
def _():
    from src.rigorous import noise_neighbor_mechanism
    raw, summary = noise_neighbor_mechanism()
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
    ax.errorbar(summary["sigma"], summary["FINCH_NMI_mean"], yerr=summary["FINCH_NMI_sd"], marker="o", capsize=3, label="FINCH NMI")
    ax.plot(summary["sigma"], summary["nn_change_mean"], marker="s", label="Tỷ lệ đổi láng giềng")
    ax.set_xlabel("Mức nhiễu sigma")
    ax.set_ylabel("Giá trị (0–1)")
    ax.set_title("Nhiễu đầu vào và độ ổn định của FINCH")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét và giới hạn

    - Nhiễu 0,15 có thể làm NMI trung bình cao hơn dữ liệu sạch, nhưng không thể kết luận thêm nhiễu luôn có lợi.
    - Khi nhiễu tăng, tỷ lệ first neighbor thay đổi có xu hướng tăng; đây là cơ chế trực tiếp ảnh hưởng quy tắc kết nối FINCH.
    - K-Means trong phép đối chứng biết k thật, nên không cùng điều kiện với FINCH tự chọn mức.

    **Giới hạn quan trọng:** Đây là phân tích mới trên Wine, không phải thí nghiệm trong các bảng gốc của bài báo.
    """)
    return

if __name__ == "__main__":
    app.run()
