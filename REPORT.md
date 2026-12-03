# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO). Mọi vòng dùng cùng cấu hình: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test lấy từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 99 box: `car` 77, `truck` 9, `pedestrian` 13.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. 20 ảnh trải đủ 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Hai ảnh cùng đoạn cách nhau ít nhất 3 giây. 
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Áp dụng chặt ngưỡng 16 px: box thấp hơn 16 px bị xóa ở cả test và các vòng train (ví dụ d19_035, d19_068, d19_168 ở test). Ở d19_091 (round1), hai box chồng nhau trên một vật rộng 33 × cao 19 px, tôi giữ lớp `car` và xóa box `pedestrian` vì tỉ lệ khung hình là của xe.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.613 | 0.786 | 0.778 | 0.782 | 0.862 | 0.203 | 0.774 |
| round0 | 20 | 0.653 | 0.812 | 0.788 | 0.800 | 0.922 | 0.325 | 0.712 |
| round1 | 35 | 0.704 | 0.789 | 0.869 | 0.827 | 0.920 | 0.440 | 0.753 |
| round2 | 50 | 0.655 | 0.764 | 0.848 | 0.804 | 0.925 | 0.318 | 0.723 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 3 / 2 / 9 / 5 | d19_093 (R09, uncertainty 0.977, 9 box conf ≥ 0,05), d19_086 (R03, 0.956, 6 box). |
| round2 | 15 / 15 | 43 / 0 / 1 / 4 / 5 | d19_012 (R01, 0.938, 6 box), d19_207 (R03, 0.840, 5 box). |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2) so với baseline: mAP50 0.613 → 0.655. `car` 0.862 → 0.925, `truck` 0.203 → 0.318, `pedestrian` 0.774 → 0.723. Round1 đạt cao nhất (mAP50 0.704, truck 0.440). Round2 thêm 15 ảnh nhưng mAP50 giảm còn 0.655, chủ yếu do truck (0.440 → 0.318); vòng 2 chỉ thêm 2 box truck. 
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Số liệu: truck tăng nhiều nhất về tuyệt đối so với baseline (+0.115) nhưng vẫn kém nhất; test chỉ có 9 truck và toàn bộ nhãn train có rất ít truck (round0: 1, round1: 4, round2: 2). Pedestrian là lớp duy nhất thấp hơn baseline. 
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Dữ kiện từ `results/round2/test_predictions.csv` (IoU ≥ 0,5, conf ≥ 0,25): **Bỏ sót**: d19_272 sót cả 3 truck (cao 46–75 px), model dự đoán `car` ở cùng vị trí (IoU 0.56 và 0.70 với box truck); d19_266 sót 3 pedestrian trong một nhóm người đi sát nhau. **Nhận nhầm**: d19_231 dự đoán `pedestrian` (conf 0.54) trùng box `car` (IoU 0.91); d19_035 dự đoán `car` (conf 0.66) ở chỗ không có nhãn, nơi tôi đã xóa xe cao 8 px và 15 px do dưới ngưỡng. 
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn). Model dồn vào ít đoạn: round1 có 6/15 ảnh từ R07; round2 có 11/15 ảnh từ R01 và R03. Ảnh model chọn thường đông xe (5–9 box có conf ≥ 0,05). 

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Dữ kiện: test lấy từ R04, R05, R06, còn pool train không có ảnh nào từ ba đoạn này. Test chỉ có 9 truck và 13 pedestrian, nên một box đúng/sai làm AP50 của lớp đó thay đổi đáng kể.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng sau round2 (đủ yêu cầu rubric); model đã chọn sẵn ảnh cho round3 (`selections/round3.txt`, `prelabels/round3.xml`).
