# Day 23 · Báo cáo cá nhân · ROBOT

- Họ tên: Nguyễn Trung Hải
- MSSV: 2A202603728
- Lớp: K5 L3 · Track 4
- Nhánh chính: ROBOT
- Dùng AI: Codex hỗ trợ đọc yêu cầu, cài đặt các vùng TODO/BONUS, chạy test và CLI, phân tích kết quả, soạn báo cáo. Mã và thí nghiệm trong bài được thực hiện với hỗ trợ AI; cần tự đọc và giải thích lại trước khi bảo vệ bài theo phạm vi Coach cho phép.

## 1. TODO và phương pháp

Kết quả kiểm thử lần đầu sau cài đặt: `27 passed in 8.56s` (gồm bonus Re-ID). Không có test TODO thất bại trong lượt kiểm đầu; không ghi nhận một lỗi thuật toán đã xảy ra để thay cho trải nghiệm thực tế. TODO cần chú ý nhất là gán Hungarian: gate phải được áp dụng trước khi giải, nếu không phép gán tối ưu trên ma trận chưa gate có thể làm mất cặp hợp lệ.

| TODO | Cách cài đặt |
|---|---|
| 1 | Dựng F cho mô hình vận tốc không đổi; Q = G diag(sigma_a²) Gᵀ, hỗ trợ nhiễu khác nhau từng trục; trả mảng mới. |
| 2 | Tính innovation và covariance S; dùng `np.linalg.solve` để tính gain và NIS; cập nhật toàn bộ trạng thái, covariance dạng Joseph rồi đối xứng hoá để giảm sai số số học. |
| 3 | Tính giao/hợp các box bằng broadcasting, giới hạn kích thước không âm; IoU dưới ngưỡng nhận INF_COST; giữ đúng shape khi đầu vào rỗng. |
| 4 | Hungarian dùng bộ giải given sau gate; greedy chọn cost nhỏ nhất rồi bỏ hàng/cột; trả matches và unmatched theo chỉ số tăng dần. |
| 5 | Tentative cần đủ hits để confirmed; tentative bị xoá khi miss; confirmed chỉ xoá khi time_since_update > max_age. |
| 6 | Ưu tiên detection score cao, sau đó ghép track còn dư với score thấp bằng gate chặt hơn; trả chỉ số gốc, không dùng score thấp để sinh track. |
| 7 | Dùng khoảng cách cosine khi đủ gần về hình học và ngoại hình; không cứu cặp bị gate; EMA chuẩn hoá sau cập nhật và ngay lần khởi tạo. |
| 8 | Biến đổi tâm box qua homography rồi chia thành phần thuần nhất; giữ kích thước, vận tốc và đầu vào. |
| Bonus | Tìm đặc trưng gần nhất trong gallery bằng cosine, chỉ trả ID cũ khi khoảng cách không vượt max_dist. |

Tracker nhận box và odometry, không nhận ID thật. Ground truth chỉ được dùng để chấm và chẩn đoán sau chạy. CMC của bài chỉ dời tâm, chưa biến đổi covariance hay toàn bộ box; đây là giới hạn của mô hình given.

Môi trường: Windows AMD64, Python 3.12.9, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0. Chạy lệnh Python với `-X utf8` trên Windows để in tiếng Việt. Các lỗi UnicodeEncodeError ban đầu được giữ nguyên trong runs.csv; dự đoán A đã được runner lưu trước khi lệnh in bị lỗi và trước lần A đầu tiên.

Seed tuning: 900398, 854088, 493962, 289134. Seed eval: 886074, 754832, 385744, 483436. Mỗi seed mô phỏng 60 giây ở 10 Hz. Các bảng metric sau dùng trung bình số học trên 4 seed của đúng split, không gộp các detection thành một chuỗi. Các số đếm trung bình như FP và IDSW do đó có thể là số lẻ. HOTA, IDF1, MOTA dùng thang 0–1; chênh lệch là giá trị tuyệt đối trên thang đó.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu:** Tôi dự đoán HOTA tuning normal tốt nhất ở q=1.2 và r=0.03: tăng nhiễu quá trình giúp box theo chuyển động người và camera, còn giảm nhiễu đo giúp bám detection sát hơn; NIS có thể cao hơn 4 vì mô hình vận tốc không đổi chưa mô tả cú quay.

| Vai trò | Cấu hình | HOTA tuning normal | HOTA eval normal | NIS_mean eval normal |
|---|---|---:|---:|---:|
| Mặc định | q 0.6 · r 0.06 | 0.2879 | 0.3128 | 2.4103 |
| Chọn | q 2.4 · r 0.03 | 0.3161 | 0.3413 | 3.2855 |

Các ô lưới A (tuning, normal, trung bình 4 seed):

| Cấu hình | HOTA | NIS_mean |
|---|---:|---:|
| q 0.6 · r 0.06 | 0.2879 | 2.2732 |
| q 0.3 · r 0.015 | 0.2983 | 25.4008 |
| q 0.6 · r 0.015 | 0.3102 | 19.1870 |
| q 1.2 · r 0.015 | 0.3153 | 13.0153 |
| q 2.4 · r 0.015 | 0.3050 | 9.3838 |
| q 0.3 · r 0.03 | 0.2875 | 8.7573 |
| q 0.6 · r 0.03 | 0.2988 | 6.5860 |
| q 1.2 · r 0.03 | 0.3108 | 4.9805 |
| q 2.4 · r 0.03 | 0.3161 | 3.4278 |
| q 0.3 · r 0.06 | 0.2706 | 2.9780 |
| q 1.2 · r 0.06 | 0.2986 | 1.7770 |
| q 2.4 · r 0.06 | 0.3110 | 1.3178 |

A chọn q=2.4, r=0.03 theo HOTA tuning; không chọn theo eval hoặc theo NIS. HOTA eval tăng 0.0285 so với mặc định. NIS eval 3.2855 thấp hơn 4 một lượng 0.7145 (17.86%); nếu dùng dải ±20% làm tham chiếu thì nằm trong vùng gần nhất quán. Tuy nhiên NIS_in95 eval chỉ 0.8538, thấp hơn mốc lý tưởng 0.95: chỉ nhìn trung bình không chứng minh phân phối đúng chi-square. Mặc định có NIS 2.4103 thấp hơn đáng kể nhưng HOTA cũng thấp hơn, nên NIS nhỏ không phải mục tiêu tối ưu.

NIS tính trên các cặp đã ghép, không phải mọi detection. Gate IoU loại những box lệch nhiều, phép gán chọn các ứng viên có cost thấp và mẫu gồm cả ghép nhầm. Đây là thiên lệch chọn mẫu; không thể áp trực tiếp diễn giải chi-square của phép đo đúng, chưa bị chọn lọc. Khác AV, Robot không dùng gate chi-square trực tiếp.

Hai ô có cùng q/r=20: q=0.3,r=0.015 có HOTA 0.2983, NIS 25.4008; q=1.2,r=0.06 có HOTA 0.2986, NIS 1.7770 (tuning, normal). HOTA gần nhau nhưng NIS rất khác. Nếu tăng đồng thời độ lệch chuẩn quá trình và phép đo 4 lần thì Q và R tăng 16 lần; trong tình huống lý tưởng gain có thể gần giữ nguyên nhưng S tăng, nên NIS giảm. Ở runner thực tế, covariance vận tốc khởi tạo không được nhân theo cùng hệ số, h của box thay đổi và lịch sử ghép có thể đổi, nên không có tính bất biến chính xác.

Dự đoán đúng về hướng giảm r xuống 0.03 và tăng q, nhưng sai khi đoán q=1.2: ô này HOTA tuning 0.3108, thấp hơn ô chọn 0.3161. Dự đoán NIS >4 đúng với ô dự đoán (4.9805 tuning), không đúng với ô được chọn (3.4278 tuning). Khi chưa bật CMC, nhiễu quá trình lớn còn phải hấp thụ chuyển động ảnh do camera; lựa chọn A không nhất thiết tối ưu sau khi bổ sung CMC.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu:** Tôi dự đoán CMC tăng HOTA eval nhiều nhất khi so ByteTrack với ByteTrack+CMC, vì robot quay làm toàn ảnh dịch khoảng 30 pixel mỗi khung và IoU bị giảm. Hungarian chỉ tăng ít so greedy khi gate còn ít ứng viên. Dense có thể tăng ích lợi ngoại hình nhưng người mặc giống nhau vẫn gây nhầm ID.

B dùng q=2.4,r=0.03 chọn từ A; mọi cấu hình giữ các tham số khác như nhau ngoại trừ thành phần được nêu. B chọn theo HOTA tuning normal, không chọn theo dense hoặc eval. Cấu hình chọn là ReID + CMC (HOTA tuning normal 0.3943). Trong bảng sau, tất cả số là eval, trung bình 4 seed.

| Bậc | HOTA normal | IDF1 normal | IDSW normal | HOTA dense | IDF1 dense | IDSW dense |
|---|---:|---:|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3335 | 0.3868 | 140.75 | 0.2685 | 0.3173 | 267.25 |
| IoU · Hungarian · 1 tầng | 0.3342 | 0.3887 | 140.50 | 0.2706 | 0.3201 | 265.75 |
| + ByteTrack 2 tầng | 0.3413 | 0.3844 | 144.25 | 0.2795 | 0.3221 | 268.75 |
| + ngoại hình (ReID) | 0.3468 | 0.3960 | 136.00 | 0.2869 | 0.3314 | 251.50 |
| + bù chuyển động camera | 0.4154 | 0.4533 | 85.00 | 0.3363 | 0.3667 | 163.50 |
| + ReID + CMC | 0.4231 | 0.4653 | 77.25 | 0.3426 | 0.3729 | 143.25 |

Các so sánh chỉ khác một thành phần (ΔHOTA = sau − trước, eval, trung bình 4 seed):

| So sánh | Thành phần thêm/thay | ΔHOTA normal | ΔHOTA dense |
|---|---|---:|---:|
| IoU · greedy · 1 tầng → IoU · Hungarian · 1 tầng | Hungarian thay greedy | +0.0007 | +0.0021 |
| IoU · Hungarian · 1 tầng → + ByteTrack 2 tầng | ByteTrack | +0.0071 | +0.0089 |
| + ByteTrack 2 tầng → + ngoại hình (ReID) | Ngoại hình | +0.0055 | +0.0074 |
| + ByteTrack 2 tầng → + bù chuyển động camera | CMC | +0.0741 | +0.0568 |
| + ngoại hình (ReID) → + ReID + CMC | CMC khi đã có ngoại hình | +0.0763 | +0.0557 |
| + bù chuyển động camera → + ReID + CMC | Ngoại hình khi đã có CMC | +0.0077 | +0.0063 |

CMC là thành phần cải thiện lớn nhất trong các cặp kiểm soát trên normal: cả khi thêm vào ByteTrack lẫn khi đã có ngoại hình. Robot quay khiến nhiều box cùng dịch chuyển, nên mô hình vận tốc riêng của từng người bị sai có hệ thống. Bù yaw đưa tâm dự đoán gần box thật hơn, tăng cơ hội qua gate và nối lại ID. CMC không tạo ra detection mới, nhưng giúp tracker giữ và xác nhận các detection đã có.

Hungarian chỉ tốt hơn greedy rất ít trên eval, và trên tuning normal còn thấp hơn. Tối ưu tổng cost một khung không đồng nghĩa tối ưu danh tính toàn chuỗi; nếu gate và dự đoán đã khiến nhiều track có một ứng viên rõ ràng thì hai thuật toán thường trả cùng ghép. Tôi chưa đo số ứng viên mỗi hàng, nên đây là cơ chế giải thích phù hợp kết quả, không phải một thống kê đã đo. Những lúc cắt nhau hoặc box chồng mới tạo khác biệt; cost sai vẫn có thể dẫn Hungarian đến một lời giải tối ưu nhưng sai danh tính.

Dense giữ kết luận CMC có lợi lớn. Tuy nhiên cần đọc đầy đủ bảng Δ: lợi ích ngoại hình phụ thuộc đã bật CMC hay chưa, không mặc định tăng chỉ vì đông người hơn. Người mặc giống nhau và box chồng nhau làm cosine kém phân biệt. Dự đoán CMC hữu ích nhất được ủng hộ; nhận định dense có thể giúp ngoại hình hơn chỉ là giả thuyết và phải đối chiếu các cặp cụ thể, không được khẳng định chung.

Đây là phiên bản ý tưởng ReID/CMC đơn giản theo lab, không phải toàn bộ thuật toán BoT-SORT/DeepSORT gốc. Ngoại hình chỉ áp dụng với detection điểm cao; tầng hai ByteTrack giữ IoU để tránh tin vào đặc trưng khi bị che.


## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu:** Tôi dự đoán n_init=3 và max_age=60 cho HOTA tuning normal tốt: xác nhận ba lần hạn chế track giả, giữ sáu giây giúp nối lại người bị cột che. n_init=1 có thể tăng recall nhưng tăng FP; max_age dài có thể giảm IDSW sau che khuất hoặc tăng ghép nhầm khi người đi cắt nhau.

| Cấu hình | HOTA tuning normal | FP tuning normal | IDSW tuning normal |
|---|---:|---:|---:|
| n_init 3 · max_age 30 | 0.3943 | 6.50 | 83.75 |
| n_init 1 · max_age 5 | 0.3730 | 3.75 | 114.75 |
| n_init 1 · max_age 30 | 0.4102 | 9.00 | 96.50 |
| n_init 1 · max_age 60 | 0.4107 | 9.50 | 97.00 |
| n_init 3 · max_age 5 | 0.3566 | 1.75 | 100.00 |
| n_init 3 · max_age 60 | 0.3947 | 6.75 | 83.75 |
| n_init 5 · max_age 5 | 0.3358 | 1.75 | 90.75 |
| n_init 5 · max_age 30 | 0.3776 | 2.75 | 74.50 |
| n_init 5 · max_age 60 | 0.3793 | 2.75 | 74.75 |

Đối chiếu eval, normal, trung bình 4 seed:

| Vai trò | Cấu hình | HOTA | IDF1 | FP | IDSW | MOTA | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| Mặc định C | n_init 3 · max_age 30 | 0.4231 | 0.4653 | 2.50 | 77.25 | 0.6778 | 1501.75 |
| Chọn C | n_init 1 · max_age 60 | 0.4337 | 0.4612 | 10.25 | 88.50 | 0.7173 | 1289.00 |

C chọn n_init=1,max_age=60 trên tuning. Dự đoán đúng max_age, sai n_init: xác nhận ngay tăng số khung được xuất cho người mới vào ảnh. Trong cấu hình chọn, HOTA eval tăng dù IDF1 giảm nhẹ và IDSW, FP tăng. Bộ chọn tối ưu HOTA, không tối ưu riêng số lần đổi ID.

So các cặp tuning có kiểm soát: tại max_age=30, giảm n_init từ 3 xuống 1 làm FP tăng từ 6.50 lên 9.00 và IDSW từ 83.75 lên 96.50; lợi ích recall đủ để HOTA tăng. Tại n_init=3, tăng max_age từ 5 lên 30 làm IDSW giảm từ 100.00 xuống 83.75, nhưng FP tăng từ 1.75 lên 6.50. Tăng tiếp lên 60 không giảm IDSW trung bình (vẫn 83.75), nên giữ lâu hơn không tự động tốt hơn mọi metric. Với n_init=1, max_age 30→60 còn làm IDSW tăng 96.50→97.00.

max_age=60 nghĩa là giữ trạng thái đến 6 giây ở 10 Hz; track bị xoá ở lần miss thứ 61. Đây không phải 6 giây box dự đoán được xuất: output_coast vẫn bằng 0, nên track chỉ xuất khi vừa có ghép. Lợi ích là giữ cơ hội lấy lại ID khi detection quay lại; nguy cơ là dự đoán trôi rồi ghép nhầm. n_init=1 không đồng nghĩa mọi detection sinh track vì new_thresh=0.7 vẫn lọc điểm đầu vào.

## 5. Lỗi còn lại · diagnose và trình xem

### Trước D: cấu hình C-chosen

Chạy `diagnose` sau C, trước D, trên tuning normal. Giữ nguyên bản CSV máy sinh tại [C_diagnose_tuning.csv](data/C_diagnose_tuning.csv) và [C_diagnose_tuning_events.csv](data/C_diagnose_tuning_events.csv), trước khi chạy diagnose lại cho D. Kết quả 4 seed:

| Seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 900398 | 117 | 11 | 56 | 50 | 85 | 13 | 248 |
| 854088 | 97 | 13 | 44 | 40 | 58 | 6 | 193 |
| 493962 | 96 | 11 | 54 | 31 | 61 | 4 | 249 |
| 289134 | 105 | 13 | 48 | 44 | 60 | 8 | 234 |
| Tổng 4 seed | 415 | 48 | 202 | 165 | 264 | 31 | 924 |

Nhóm khoảng mất dấu lớn nhất là gap_2_29: 202/415 sự kiện, tiếp theo reentry_30plus 165 và swap_0gap 48. Có 264 sự kiện đi kèm quay camera và 31 đi kèm người thuộc nhóm ngoại hình giống nhau. Hai cờ ngữ cảnh có thể trùng nhau và trùng các nhóm khoảng mất dấu, không cộng chúng thành tổng mới. reentry_30plus là tên nhóm theo gap, không chứng minh mọi sự kiện đều ra ngoài ảnh; gap ngắn cũng không chứng minh chắc chắn do cột che. Số diagnose không nhất thiết bằng IDSW của CLEAR vì cách ưu tiên ghép khác nhau.

Ví dụ đã xem bằng trình xem HTML, seed 900398, cấu hình C, tuning normal: ở t=8.1 s (khung 81), person=0 đổi ID 3→2 sau gap 5 khung, cả turning=True và lookalike=True trong CSV sự kiện. Đối chiếu khung 76 (7.6 s) với khung 81: yaw rate từ 0 lên 0.43 rad/s; nhiều box trong cụm người chồng sát nhau, các box dịch ngang, và có ground-truth box nét đứt không có track khớp rõ. CSV cung cấp danh tính person và cặp ID; trình xem giúp quan sát chuyển động/chồng lấn, không tự hiển thị nhãn ID ground truth.

CMC đã bật nhưng chỉ dời tâm từ yaw: không giải quyết toàn bộ chuyển động tịnh tiến, biến dạng box, che khuất và ngoại hình giống nhau. Lỗi còn lại có thể cần đặc trưng phân biệt hơn, depth/3D, mô hình chuyển động phù hợp hoặc giữ nhiều giả thuyết liên kết. Re-ID dài hạn ở D chỉ sửa cơ hội lấy lại ID sau khi track đã xoá; không trực tiếp sửa đổi ID khi track còn sống trong cụm box chồng.

### Sau D: cấu hình reid-120

Nguồn: `src/robot/results/diagnose_tuning.csv`, tuning normal, bốn seed.

| Seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 900398 | 104 | 11 | 56 | 37 | 72 | 11 | 248 |
| 854088 | 83 | 13 | 44 | 26 | 44 | 5 | 193 |
| 493962 | 88 | 11 | 54 | 23 | 53 | 4 | 249 |
| 289134 | 83 | 13 | 48 | 22 | 38 | 5 | 234 |
| Tổng 4 seed | 358 | 48 | 202 | 108 | 207 | 25 | 924 |

Tổng đổi ID giảm 415→358; reentry_30plus giảm 165→108, trong khi swap_0gap=48 và gap_2_29=202 không đổi. Cờ turning giảm 264→207, lookalike giảm 31→25; lost_tracks vẫn 924. Các số này phù hợp việc gallery lấy lại danh tính sau khoảng mất dấu dài mà không làm detector thấy thêm người hoặc sửa mọi mất dấu ngắn. Nhóm nhiều nhất sau D vẫn là gap_2_29. Ví dụ 8.1 s ở seed 900398 vẫn nằm trong tệp sự kiện cuối và cho thấy bonus không giải quyết mọi lỗi khi box chồng trong lúc quay.

## 6. Thí nghiệm D · Re-ID dài hạn

**Giả thuyết ghi trước:** Tôi dự đoán bật Re-ID dài hạn bằng reid_memory=120 thay cho 0 sẽ tăng HOTA và IDF1, giảm IDSW trên tuning normal và dense vì có thể lấy lại ID sau khi track bị xoá rồi người quay lại. So thêm cửa sổ 30 khung để đo nguy cơ gallery cũ nhận nhầm người mặc giống nhau. Chỉ đổi reid_memory; chọn nhãn theo HOTA tuning trung bình normal và dense, hoà thì ưu tiên IDF1 rồi cửa sổ ngắn. Eval chỉ chạy một lần sau khi chọn.

Thay đổi chính duy nhất là `reid_memory`; C đã có `appearance=true`, nên không cần khóa phụ. Hai tệp riêng được giữ nguyên sau tuning. Hoàn tất mã trước A và không đổi mã trong các lượt A–D.

| Nhãn tuning | Tệp | Thay đổi | HOTA normal | HOTA dense | Trung bình hai mật độ |
|---|---|---|---:|---:|---:|
| reid-30 | `configs/D-reid-30.json` | `{"reid_memory": 30}` | 0.4222 | 0.3533 | 0.38775 |
| reid-120 | `configs/D-reid-120.json` | `{"reid_memory": 120}` | 0.4573 | 0.3763 | 0.41680 |

Chọn reid-120 vì HOTA tuning trung bình hai mật độ cao nhất (0.41680 so với 0.38775); không cần dùng quy tắc phá hoà. Sau khi chọn mới chạy `D --final --label reid-120` đúng một lần. Không dùng eval để thay cấu hình.

Nội dung tệp chốt `configs/D-reid-120.json`:

```json
{
  "reid_memory": 120
}
```

Cấu hình hiệu lực gồm q=2.4, r=0.03, appearance=true, cmc=true, n_init=1, max_age=60 và reid_memory=120. Các trường còn lại giữ mặc định: Hungarian, min_iou=0.2, byte=true, high=0.6, low=0.1, new_thresh=0.7, output_coast=0, reid_dist=0.15.

| Cấu hình | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal | IDSW eval dense |
|---|---:|---:|---:|---:|---:|---:|
| C-chosen | 0.4107 | 0.3423 | 0.4337 | 0.3613 | 88.5000 | 168.5000 |
| reid-120 | 0.4573 | 0.3763 | 0.4703 | 0.3949 | 74.2500 | 150.5000 |

Các số sau đều là eval, trung bình 4 seed:

| Mật độ | Cấu hình | IDF1 | MOTA | DetA | AssA | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| normal | C-chosen | 0.4612 | 0.7173 | 0.6371 | 0.2959 | 10.2500 | 1289.0000 |
| normal | reid-120 | 0.5232 | 0.7201 | 0.6373 | 0.3473 | 10.2500 | 1289.0000 |
| dense | C-chosen | 0.3840 | 0.6332 | 0.5676 | 0.2310 | 31.0000 | 2401.2500 |
| dense | reid-120 | 0.4466 | 0.6358 | 0.5673 | 0.2759 | 31.0000 | 2401.2500 |

D cải thiện HOTA eval normal +0.0366, dense +0.0336; IDF1 tương ứng +0.0620 và +0.0626. IDSW giảm 88.50→74.25 (normal), 168.50→150.50 (dense). FP và FN ở ngưỡng CLEAR không đổi trong cả hai mật độ: lợi ích chính đến từ tái sử dụng danh tính, không phải detector phát hiện thêm người. AssA tăng rõ, trong khi DetA gần như không đổi. Thay ID có thể ảnh hưởng nhẹ phép ghép toàn cục của HOTA nên DetA không nhất thiết giống hệt.

Giả thuyết được ủng hộ về cải thiện trung bình trên cả tuning và eval. Đây chỉ là kết quả trên 4 seed mỗi split trong mô phỏng, chưa phải kết luận có ý nghĩa thống kê hoặc khái quát cho robot thật. Dense vẫn khó hơn vì nhiều che khuất, box chồng và ứng viên cạnh tranh. Kết quả tốt trung bình không loại trừ việc gallery nhận sai ID trong một số trường hợp.

## 7. Metric: cùng số liệu, khác góc nhìn

Ví dụ B, eval normal, trung bình 4 seed: Hungarian một tầng→ByteTrack làm MOTA 0.5373→0.5622 (+0.0249), HOTA 0.3342→0.3413 (+0.0071), nhưng IDF1 0.3887→0.3844 (−0.0043). FN giảm 2132.25→1997.50 trong khi FP tăng 1.75→9.75 và IDSW 140.50→144.25. Detection điểm thấp cứu nhiều khung bị bỏ sót, nên MOTA tăng, nhưng nối ID xuyên chuỗi không tốt hơn theo IDF1.

Ví dụ D, eval normal: MOTA chỉ tăng 0.7173→0.7201 (+0.0028), trong khi IDF1 0.4612→0.5232 (+0.0620), HOTA 0.4337→0.4703 (+0.0366). FP/FN giữ nguyên; giảm đổi ID làm MOTA tăng ít vì mỗi lần đổi ID chỉ là một hạng đếm trong tổng lỗi trên nhiều nghìn GT. IDF1 dùng ghép danh tính toàn chuỗi nên việc nối lại các đoạn track tác động đến nhiều detection. HOTA cân bằng DetA và AssA, phản ánh cải thiện liên kết.

MOTA = 1 − (FN + FP + IDSW)/GT ở ngưỡng IoU 0.5. HOTA tính căn DetA×AssA ở từng ngưỡng alpha rồi trung bình 19 ngưỡng; không lấy căn tích hai số DetA/AssA đã trung bình để đòi khớp HOTA cuối. Tương tự, MOTA trung bình 4 seed có thể khác việc lấy tổng lỗi trung bình chia GT trung bình. Các bảng dùng số tổng hợp runner sinh ra.

## 8. Bonus · Re-ID dài hạn

`reid_lookup` chọn ID trong gallery có khoảng cách cosine nhỏ nhất, trả lại ID nếu khoảng cách ≤0.15; gallery rỗng hoặc không đủ giống trả None. Đặc trưng đầu vào đã chuẩn hoá bởi pipeline, việc tìm kiếm không sửa gallery. Hàm đã qua test bonus và được bật, thử tuning, chốt eval trong D.

Với max_age=60, track confirmed bị xoá sau hơn 60 khung không ghép; reid_memory=120 giữ đặc trưng thêm khoảng 12 giây kể từ khi xoá, khác với thời gian track còn sống 6 giây. Khi tái nhận diện, tracker khởi tạo lại động học từ box hiện tại và gắn lại ID cũ; không giữ dự đoán Kalman cũ xuyên quãng mất dấu dài. Vì vậy NIS không đổi trong các bảng D, trong khi IDF1 và AssA tăng.

Nguy cơ quan trọng: hai người mặc giống nhau có cosine gần nhau. Gallery có thể cho người mới ID của người khác; chỉ chọn gần nhất dưới ngưỡng chưa đủ chứng minh danh tính. Bằng chứng cụ thể ở mục 5 cho thấy sự kiện lookalike vẫn tồn tại cùng lúc robot quay. Cần phân biệt cờ lookalike (người thuộc nhóm dễ nhầm) với bằng chứng xác nhận đã ghép nhầm đúng hai người giống nhau; CSV không tự chứng minh cặp đối tượng gây nhầm. Mục chẩn đoán sau D ở phần 5 đối chiếu số sự kiện trước và sau D.

### Kiểm tra thêm nguy cơ nhận nhầm người mặc giống nhau

Chạy [reid_audit.py](reid_audit.py) trên đúng 4 seed tuning normal và cấu hình D chốt. Script bọc hàm reid_lookup để ghi nhận kết quả rồi trả nguyên kết quả của hàm gốc; ground truth chỉ dùng gắn nhãn hậu kiểm, không tác động quyết định tracker, không sửa tệp given hoặc kết quả CLI. Có thể tái lập từ gốc repo:

```powershell
.venv/Scripts/python.exe -X utf8 report/individual/reid_audit.py
```

Dữ liệu bổ sung: [reid_audit_tuning.csv](data/reid_audit_tuning.csv). Có 121 lần lấy lại ID; 8 lần detection hiện tại khác người thật được ghép gần nhất trước đó với ID tái dùng, trong đó 4 lần có ngữ cảnh lookalike. Đây là dấu hiệu cần kiểm tra, không phải ước lượng chính xác tỷ lệ lỗi Re-ID: nhãn người trước đó cũng suy từ ghép IoU≥0.5 và bản thân phép ghép đó có thể sai hoặc đã bị lẫn ID.

Trường hợp cụ thể: seed 289134, t=8.0 s và 23.2 s, gallery trả ID 6 cho detection của person 1, trong khi người được ghép gần nhất trước đó với ID 6 là person 0; hai người thuộc nhóm lookalike. Đã xem seed 289134 bằng trình xem ở khung 80 (8.0 s, yaw rate 0.29 rad/s) và khung 232 (23.2 s, yaw rate 0 rad/s); box ID 6 được xuất lại trong cảnh nhiều người, trong khi một số GT box chưa có track. Trình xem không hiển thị ID thật, nên liên hệ person 0/1 lấy từ CSV audit. Đây là ví dụ về rủi ro dùng cosine gần nhất: gallery có thể nối hai người khác nhau vào cùng một ID. Cửa sổ dài cải thiện HOTA/IDF1 trung bình nhưng cần thêm ràng buộc không gian, thời gian hoặc đặc trưng tốt hơn để kiểm soát trường hợp này.

## 9. Tái lập và tệp nộp

Tất cả số liệu A–D lấy từ `src/robot/results.json` và các CSV do runner tạo; bảng diagnose lấy từ CSV máy sinh. Các tổng, chênh lệch và trung bình hai mật độ trong báo cáo được tính từ các số đó. Mã chỉ thay trong vùng TODO/BONUS của `robot_lab/solution.py`; các tệp given giữ nguyên hash. Không sửa tay hoặc xoá lượt chạy lỗi, không sửa dự đoán đầu tiên, không chọn cấu hình bằng eval. Chỉ làm nhánh chính ROBOT và bonus Re-ID, không yêu cầu điểm nhánh phụ AV.

Lệnh kiểm cuối (từ src/robot):

```powershell
../../.venv/Scripts/python.exe -X utf8 verify.py --mssv 2A202603728 --rerun
```

Verifier chạy lại A–C, cả hai lượt D tuning và eval của nhãn chốt để so khớp từng dòng CSV và số tổng hợp. Trình xem HTML là tệp sinh cục bộ bị gitignore theo quy định; có thể tạo lại bằng `run_lab.py view --mssv 2A202603728 --index 0` hoặc `--index 3`.

Kết quả kiểm cuối: **0 FAIL · 0 WARN · 18 OK**. Pytest trong verifier: **27 passed in 2.68s**. A tái lập khớp 12 cấu hình; B 12 cấu hình (6 bậc × 2 mật độ); C 9 cấu hình; D khớp cả 2 lượt tuning và eval cấu hình chốt trên normal/dense. Nhật ký đầy đủ: [2A202603728_verify.txt](2A202603728_verify.txt).
