import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Figure 3 — Phân cấp và độ tinh khiết
    Dữ liệu MAT được tự tải và kiểm tra kích thước, nhãn và SHA-256. Không dùng pixel thô thay thế CNN. Kết quả là số liệu mới chạy, không phải sao chép từ paper.
    """)
    return


@app.cell
def _():
    from src.paper_reproduction import run
    a, b, errors = run()
    return b, errors


@app.cell
def _(b, errors, mo):
    mo.vstack([mo.md("**Kết quả thực nghiệm**"), b, mo.md("**Lỗi tải/chạy (nếu có):**"), mo.md(str(errors) if errors else "Không có")])
    return


if __name__ == "__main__":
    app.run()
