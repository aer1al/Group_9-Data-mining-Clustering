# FINCH — phân cụm phân cấp

Tài liệu này tóm tắt đồ án cài đặt và khảo sát FINCH (*First Integer Neighbor Clustering Hierarchy*), theo bài báo của Sarfraz, Sharma và Stiefelhagen tại CVPR 2019.

Nhóm tự cài đặt FINCH bằng Python, dùng quan hệ láng giềng gần nhất và union–find để tạo phân hoạch phân cấp. Báo cáo phân biệt phần kiểm chứng thuật toán với các kết quả thực nghiệm trên dữ liệu thật và dữ liệu proxy.

## Phạm vi tái hiện

Mice Protein là dữ liệu thật gần nhất với Table 2 và Figure 3 của bài báo. Nhóm kiểm tra tiền xử lý trên 1.077 mẫu, so sánh cài đặt của nhóm với gói FINCH tham chiếu, và đo chất lượng tại từng mức phân cụm. Cài đặt hai bên cho cùng phân hoạch ở các mức đã đối chiếu, nhưng kết quả NMI trên Mice chưa khớp con số công bố; tiền xử lý và đặc trưng của tác giả chưa được xác minh trùng nhau.

Wine, Digits, Breast Cancer và dữ liệu tổng hợp là các thí nghiệm bổ sung hoặc proxy. Chúng không được trình bày như tái hiện trực tiếp các bảng gốc dùng đặc trưng ảnh và quy mô dữ liệu khác.

## Tài liệu

- [Kết quả và giới hạn thực nghiệm](results.md)
- [Danh sách notebook Marimo](notebooks.md)
- [Báo cáo hoàn chỉnh](../Report.pdf)
- [Bài báo FINCH của tác giả](../paper/paper.pdf)
