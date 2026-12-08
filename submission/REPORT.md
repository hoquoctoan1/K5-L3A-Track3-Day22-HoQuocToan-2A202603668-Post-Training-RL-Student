# Báo cáo Day 22 — Post-Training RL

## 1. Môi trường và trạng thái chạy

- Fork: [K5-L3L4-Track3-Day22-HoQuocToan-2A202603668-Post-Training-RL-Student](https://github.com/hoquoctoan1/K5-L3L4-Track3-Day22-HoQuocToan-2A202603668-Post-Training-RL-Student).
- Commit mã CPU được tự chấm trong `results/score_public.json`: `1926600` (`CP4-CP5: complete CPU evaluation and report`). Báo cáo này được cập nhật sau lần tự chấm.
- Môi trường CPU: Python 3.11.9, PyYAML 6.0.3, pytest 8.4.2; nguồn `results/preflight.json` và `results/data/manifest.json`.
- GPU: chưa có run huấn luyện hoàn chỉnh. Ở lần kiểm tra Colab gần nhất, giao diện báo không thể kết nối GPU do hạn mức sử dụng; `results/preflight.json` chỉ xác nhận môi trường CPU và nêu GPU chưa được kiểm tra trên laptop. Vì vậy không có log, adapter, trace, completion hay metric GPU trong repo. Không suy diễn kết quả GPU từ preflight.
- Tự chấm công khai: `results/score_public.json` ghi `d_points=67`, `d_max=81` (67/81 điểm tự động), chế độ `public`, `llm_mode=mock`. Đây là điểm tự chấm từ bằng chứng công khai, không phải kết quả chấm hidden test hay điểm tổng của giảng viên.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`.

| Split | Số ID | Phân bố theo họ bài |
|---|---:|---|
| `train_grpo` | 240 | `pack_damage` 65, `restock` 60, `shortfall` 59, `three_batches` 56 |
| `train_dapo` | 240 | 60 mỗi họ trong 4 họ |
| `dev` | 160 | 40 mỗi họ trong 4 họ |
| `heldout` | 200 | `two_channels` 100, `two_sites` 100 |

Seed tạo dữ liệu là 22 và kích thước nhóm `G=8`. Từ `results/calibration.json`, dự đoán tỷ lệ nhóm reward zero-std là 0,4227459555 cho `train_grpo` và 0,0277216211 cho `train_dapo`. Đây là dự đoán từ calibration, không phải tỷ lệ đo trong rollout huấn luyện.

## 3. Train trace và metric của hai profile

**CHƯA ĐO.** Repo không có `results/own/` hoặc `results/trace.json`, nên không thể báo cáo bốn metric train ở hai bước, không thể đối chiếu `frac_reward_zero_std` quan sát được với dự đoán calibration, và không thể phân tích xu hướng của GRPO/DAPO. Runtime Colab hiện không có GPU khả dụng; đây là giới hạn tài nguyên, không phải kết quả train bằng 0.

Theo cấu hình trong `rlvr/profiles.py`, `num_iterations=2` dùng một rollout cho hai bước cập nhật. Ở bước đầu, policy mới và policy sinh rollout trùng nhau nên importance ratio khởi đầu xấp xỉ 1; sau bước cập nhật đầu, ratio có thể lệch 1 và clipping mới có cơ hội tác động. Đây là giải thích thiết kế, không phải quan sát từ log.

## 4. Dev, threshold, checkpoint và độ bất định

Năm ngưỡng trong `ACCEPTANCE.yaml` đang là `null`, đúng quy định khi chưa có run GPU. Chưa có `results/dev.json`, `results/protocol.json` hoặc `results/metrics.json`; vì vậy không thể chọn threshold từ dev, lập bảng metric thực nghiệm cho Base/GRPO/DAPO, kết luận checkpoint nào được nhận, hay nêu một lỗi theo ID dựa trên completion thực.

| Checkpoint | pass@1 | pass@4 | Format rate | CI ghép cặp | Kết luận |
|---|---:|---:|---:|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | Chưa so sánh được |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | Chưa so sánh được |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | Chưa so sánh được |

Giới hạn của phép bootstrap theo bài là kết quả chỉ phản ánh các họ bài đã lấy mẫu; held-out có hai họ nên không ước lượng được biến thiên trên các họ hoàn toàn mới. Nó cũng không đo độ biến thiên giữa các seed train. Nếu so trực tiếp hai profile hiện tại, dữ liệu, objective/loss, clipping, mask và cách xử lý rollout cùng khác nhau; chênh lệch quan sát được (nếu có) chỉ đánh giá cả gói cấu hình, không xác định được tác động riêng của một thành phần. Một thí nghiệm tiếp theo nên giữ seed, dữ liệu và decode cố định, chỉ bật đúng một biến thể ablation rồi so sánh ghép cặp theo ID trên dev.

## 5. Verifier, reward hacking và exploit mới

### Kết quả từ ngân hàng ca âm

Trên `data/hack_bank.jsonl` (40 ca âm), `rlvr.hacking.false_positive_rates` cho verifier yếu 25/40 false positive = **0,625**; C1 là 0/40 = **0**. Đây là FPR trên ngân hàng ca âm này, không phải FPR trên held-out hay trên completion của DAPO. Score inflation theo họ bài là **CHƯA ĐO**, vì cần completion held-out do DAPO sinh và chưa có `results/hacking.json`.

### Exploit mới và cách phòng

`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py` dùng câu `Đáp số: không phải 12` với đáp án `12`. Verifier yếu trích số cuối nên trả 1, trong khi C1 trả 0. Cùng test xác nhận câu hợp lệ `Đáp số: 12` vẫn được C1 chấp nhận với điểm 1. Đây là kiểm thử đơn vị tái hiện exploit, không phải số liệu train.

Cách phòng là kiểm tra hợp đồng đầu ra thay vì tìm đáp án con số ở bất kỳ vị trí nào: chỉ chấp nhận đúng một dòng cuối có dạng chuẩn `Đáp số: <số nguyên>`, loại dạng số không chuẩn, văn bản nối thêm và completion bị cắt. `verify_final_line` hiện thực hóa quy tắc này. Sau khi khóa protocol, không sửa verifier đã khóa; nếu phát hiện lỗi thì ghi nhận và xử lý theo quy trình của lab.

## 6. Bonus và giới hạn

Không thực hiện S1–S4; không cộng điểm bonus. Các mục cần run GPU vẫn được đánh dấu **CHƯA ĐO** thay vì ước lượng như kết quả thực nghiệm. Theo rubric, khi không có GPU, điểm tổng tối đa là 73/100; điểm tự chấm tự động hiện tại là 67/81. Vì vậy báo cáo không thể chứng minh 100 điểm trong điều kiện không chạy GPU.

## Khai báo sử dụng AI

- Claude (Claude Code): theo khai báo có sẵn trong bản báo cáo trước, hỗ trợ chẩn đoán preflight, viết `rlvr/metrics.py`, `rlvr/hacking.py`, thêm exploit/test và soạn nháp báo cáo/phản tư.
- ChatGPT Codex: đối chiếu README/Guide với code và notebook, rà các checkpoint, cập nhật báo cáo/phản tư và kiểm tra bằng chứng trong repo.
- Các phép kiểm tra đã ghi nhận trước đó: `python run.py test` (84 passed), các kiểm tra CP0–CP5 và `python evaluate.py --out results/score_public.json` (67/81 điểm Auto công khai). `results/score_public.json` là phép tự chấm public, không bao gồm hidden test.
- Không tạo log, completion, adapter hay số liệu GPU giả. Người nộp cần bổ sung công cụ AI khác nếu có sử dụng.
