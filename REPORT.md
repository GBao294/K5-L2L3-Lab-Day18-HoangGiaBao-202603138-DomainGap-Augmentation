# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603138
Link fork GitHub: https://github.com/GBao294/K5-L2L3-Lab-Day18-HoangGiaBao-202603138-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, NVIDIA GeForce RTX 4050 Laptop GPU (CUDA)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi chạy `labels`, tập test (24 ảnh) giữ nguyên 140 box, chỉnh 2, thêm 1, xóa 1 — nhìn chung YOLO26x gán khá ổn trên tập này. Tập train (30 ảnh) thì nặng hơn: giữ 148, chỉnh 1, thêm 1, xóa tới 28 box. Phần lớn những box bị xóa là xe máy và xe đạp có người ngồi mà model cứ gán thành `person` — đây là lỗi phổ biến nhất thấy trong quá trình rà. Ảnh r050.jpg và r053.jpg là hai trường hợp điển hình: có vài người đang đi xe máy gần nhau, model vẽ box cả người lẫn xe vào chung một khung `person`, vừa sai lớp vừa sai vùng. Trường hợp khó nhất là ảnh r062.jpg — có một người đứng cạnh xe, nửa thân bị xe che khuất, box nhỏ chỉ còn khoảng 15×20 pixel, cân nhắc một lúc mới quyết định giữ vì vẫn còn trên ngưỡng 12×12.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.0 | 61.4 | 30.7 | 73.1 |
| synth_only | 32.4 | 39.7 | 25.0 | 95.6 |

Model train thuần synthetic đạt 95.6 trên ảnh CARLA nhưng rớt xuống 32.4 khi chạy trên ảnh thật — tệ hơn cả lượt chỉ dùng 30 ảnh thật. Nhìn vào `synth_only_misses.jpg`, ảnh r028 là ví dụ rõ nhất: hàng loạt xe đậu dọc lề đường bị bỏ sót gần hết (toàn khung đỏ), chỉ nhặt được một xe to phía trước. Lý do chính là ảnh CARLA render ban ngày với ánh sáng đồng đều, texture nhà/cây/xe trông rất "game", trong khi ảnh thật r028 chụp trong điều kiện thiếu sáng và xe chen dày đặc — hai phân phối ảnh quá khác nhau nên model không generalize được.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Bắt đầu từ việc thêm ảnh synthetic vào tập train thật để xem gap có thu hẹp không.

**thu1** — thêm 200 ảnh synthetic, không augmentation. AP50 thật tăng từ 46.0 lên 53.8, lớp `person` cải thiện rõ nhất (30.7 → 46.3). Nhìn `thu1_batch.jpg` thấy ảnh đưa vào model vẫn còn khá nguyên vẹn. Quyết định thử giảm xuống 100 ảnh xem có tốt hơn không vì 200 có thể kéo model lệch về domain synthetic.

**thu2** — giảm xuống 100 ảnh synthetic. AP50 thật lên 54.5 — nhỉnh hơn thu1 một chút, xác nhận ít synthetic hơn không phải cứ kém hơn. Car lên 67.0 so với 61.4 của thu1. Từ đây thấy 100 ảnh là điểm ngọt hơn 200 với tập train này.

**thu3** — bỏ synthetic hoàn toàn, chỉ dùng ảnh thật nhân 3 lần kết hợp augmentation đơn giản (fliplr 0.5, HSV, scale, translate). AP50 thật lên 57.5 — augmentation đơn giản thôi đã hiệu quả hơn trộn synthetic mà không augmentation. `thu3_batch.jpg` cho thấy ảnh đã có độ đa dạng màu và góc nhìn hơn, box vẫn khớp vật thể.

**thu4** — kết hợp 100 synthetic với augmentation nâng cao (mosaic, mixup, dán thêm người và xe từ simulator). AP50 thật lên 59.5, `person` đạt 53.0 — dán thêm người từ simulator vào ảnh thật giúp lớp này tăng đáng kể. `thu4_batch.jpg` thấy rõ các vật thể dán vào có kích thước nhỏ, khá tự nhiên.

**thu5** — kết hợp toàn bộ: ảnh thật ×3, 100 synthetic, augmentation đơn giản + nâng cao + dán vật thể. AP50 thật đạt 66.0, `person` lên 67.6 — tăng gần gấp đôi so với real_only (30.7). Đây là cấu hình được chọn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.0 | 61.4 | 30.7 | 53.1 | 71.0 | 73.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.4 | 39.7 | 25.0 | 25.2 | 80.0 | 95.6 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.8 | 61.4 | 46.3 | 49.0 | 78.7 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 54.5 | 67.0 | 41.9 | 50.3 | 79.1 | 99.8 |
| thu3 | 90+0+0 | 400 | 480 | 10 | 57.5 | 66.1 | 49.0 | 53.1 | 73.8 | 62.6 |
| thu4 | 30+100+130 | 400 | 480 | 10 | 59.5 | 66.1 | 53.0 | 53.8 | 81.9 | 99.8 |
| thu5 | 90+100+130 | 400 | 480 | 10 | 66.0 | 64.4 | 67.6 | 55.2 | 81.4 | 100.0 |

Cấu hình chọn là **thu5**: ảnh thật lặp 3 lần, 100 ảnh synthetic, augmentation đơn giản (fliplr, HSV, scale, translate) và nâng cao (mosaic, mixup, dán người và xe từ simulator). AP50 thật đạt 66.0, tăng +20.0 điểm so với real_only. Cải thiện lớn nhất ở lớp `person` (+36.9 điểm), đây cũng là lớp khó nhất vì ít ảnh mẫu và hay bị che khuất. Một giới hạn của quá trình chọn cấu hình là tất cả đều so trên cùng 24 ảnh test — chênh vài điểm giữa các lượt có thể do may mắn chọn mẫu hoặc ngẫu nhiên khi train, chưa chắc phản ánh đúng hiệu năng tổng quát trên dữ liệu thật chưa thấy bao giờ.
