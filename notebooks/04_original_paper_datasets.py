"""Group_9 FINCH: optional actual paper datasets. Only project-relative paths."""
import marimo

app = marimo.App(width="medium")

@app.cell
def _():
    import marimo as mo
    return (mo,)

@app.cell
def _(mo):
    mo.md(r"""
    # 04. Thử nghiệm trên dữ liệu có trong bài FINCH

    **Group_9 · FINCH (CVPR 2019) · Đối chiếu bài báo gốc**

    Notebook này kiểm tra hai dữ liệu công khai có thể tải về: **Mice Protein** và **MNIST 10.000 mẫu**. Notebook tự tải dữ liệu thiếu khi chạy, không tạo kết quả giả.

    Dữ liệu Mice có thể được xử lý thiếu và chuẩn hóa khác bài báo. MNIST tải về ở đây là **pixel thô**, còn một số bảng của bài báo dùng đặc trưng CNN. Do đó không được so trực tiếp các NMI khi giao thức khác.

    Không cần tải thủ công. MNIST được bật mặc định; đặt RUN_MNIST_10K=0 nếu chỉ muốn chạy Mice.

    **Nguồn:** Sarfraz, Sharma và Stiefelhagen, CVPR 2019.
    """)
    return

@app.cell
def _():
    import os
    from src.data import ROOT, download_original_data
    mnist_enabled = os.environ.get("RUN_MNIST_10K", "1") != "0"
    download_original_data(only="both" if mnist_enabled else "mice")
    mice_present = (ROOT / "data/external/Data_Cortex_Nuclear.csv").exists()
    mnist_present = (ROOT / "data/external/mnist.npz").exists()
    return mice_present, mnist_present, mnist_enabled

@app.cell
def _(mo, mice_present, mnist_present, mnist_enabled):
    mo.md(f"""## Trạng thái dữ liệu

- Mice Protein đã có trên máy: **{mice_present}**
- MNIST đã có trên máy: **{mnist_present}**
- Đã bật MNIST 10K: **{mnist_enabled}**

MNIST 10.000 mẫu có thể chạy chậm trên máy cá nhân, nên có thể đặt RUN_MNIST_10K=0 để giảm thời gian chạy.
""")
    return

@app.cell
def _(mice_present, mnist_present, mnist_enabled):
    from src.experiments import run_original_paper_dataset
    outputs = {}
    if mice_present:
        outputs["mice"] = run_original_paper_dataset("mice")
    if mnist_present and mnist_enabled:
        outputs["mnist10k"] = run_original_paper_dataset("mnist10k")
    return (outputs,)

@app.cell
def _(mo, outputs):
    if outputs:
        mo.md("## Kết quả chạy trên dữ liệu có nguồn gốc thực\n\nBên dưới là các bảng tự tính từ dữ liệu đã tải. Hãy xem thêm `results/04_original_*.csv`.")
    else:
        mo.md("**Chưa có thực nghiệm đầu ra.** Hãy tải Mice, hoặc bật MNIST sau khi chuẩn bị đủ tài nguyên. Không có số liệu nào được giả lập thành kết quả gốc.")
    return

@app.cell
def _(mo, outputs):
    blocks = []
    for name, table in outputs.items():
        blocks.extend([mo.md(f"### {name}"), table.round(4)])
    mo.vstack(blocks) if blocks else mo.md("Chưa có bảng dữ liệu nào để hiển thị.")
    return

@app.cell
def _(mice_present):
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    from src.data import ROOT as mice_root
    from src.finch import finch
    from src.metrics import clustering_accuracy

    if mice_present:
        mice_frame = pd.read_csv(mice_root / "data/external/Data_Cortex_Nuclear.csv")
        mice_features = mice_frame.loc[:, mice_frame.columns.str.endswith("_N")].apply(
            pd.to_numeric, errors="coerce"
        )
        keep = mice_features.isna().sum(axis=1) <= 5
        mice_labels = mice_frame.loc[
            keep, ["Genotype", "Treatment", "Behavior"]
        ].astype(str).agg("|".join, axis=1).to_numpy()
        mice_x = SimpleImputer(strategy="median").fit_transform(mice_features.loc[keep])
        mice_x = StandardScaler().fit_transform(mice_x)
        mice_result = finch(mice_x, metric="cosine")
        mice_hierarchy = pd.DataFrame([
            {
                "level": level,
                "cluster_count": int(mice_result.cluster_counts[level - 1]),
                "NMI": float(normalized_mutual_info_score(mice_labels, labels)),
                "ARI": float(adjusted_rand_score(mice_labels, labels)),
                "ACC": clustering_accuracy(mice_labels, labels),
            }
            for level, labels in enumerate(mice_result.partitions, start=1)
        ])
        mice_hierarchy.to_csv(mice_root / "results/mice_hierarchy_reproduction.csv", index=False)
    else:
        mice_hierarchy = pd.DataFrame()
    return (mice_hierarchy,)

@app.cell
def _(mo):
    mo.md(r"""
    ## Thực nghiệm cốt lõi thứ hai: đường đi phân cấp Mice (Figure 3)

    Trên 1.077 mẫu Mice, loại các hàng thiếu hơn năm thuộc tính, điền trung vị,
    chuẩn hóa Z-score và chạy FINCH với cosine. Nhãn thật chỉ dùng để tính NMI,
    ARI, ACC sau khi phân cụm. Bảng này đối chiếu số cụm từng mức với Figure 3
    trong bài báo; các khác biệt tiền xử lý vẫn được ghi rõ trong báo cáo.
    """)
    return

@app.cell
def _(mo, mice_hierarchy):
    if len(mice_hierarchy):
        mice_hierarchy.round(4)
    else:
        mo.md("Chưa có dữ liệu Mice để chạy thực nghiệm đường đi phân cấp.")
    return

@app.cell
def _(mo):
    mo.md(r"""
    ## Điều cần viết trong báo cáo

    - Mô tả rõ đã dùng dữ liệu thực nào, phiên bản, số quan sát, tiền xử lý, chuẩn hóa và đặc trưng đầu vào.
    - Chỉ đối chiếu phần trăm sai lệch khi điều kiện thử thật sự tương đương với tác giả.
    - **Bảng Table 2/4 gốc không tự động được tái hiện** chỉ vì tên dataset giống: đặc trưng CNN và thiết lập máy cũng là một phần của thí nghiệm.
    """)
    return

if __name__ == "__main__":
    app.run()
