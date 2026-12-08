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
    # Table 2 — FINCH trên đặc trưng tác giả
    Dữ liệu MAT được tự tải và kiểm tra kích thước, nhãn và SHA-256. Không dùng pixel thô thay thế CNN. Kết quả là số liệu mới chạy, không phải sao chép từ paper.
    """)
    return


@app.cell
def _():
    from src.paper_reproduction import run
    a, b, errors = run()
    return a, errors


@app.cell
def _(a, errors, mo):
    mo.vstack([mo.md("**Kết quả thực nghiệm**"), a, mo.md("**Lỗi tải/chạy (nếu có):**"), mo.md(str(errors) if errors else "Không có")])
    return


if __name__ == "__main__":
    app.run()
