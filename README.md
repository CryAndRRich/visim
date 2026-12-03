# visim

**Real or Simulated Readers? Mining Vietnamese News Comments and Evaluating LLM-Generated Discussions**

Khai phá bình luận báo VnExpress (5 chuyên mục) theo ba nhánh: nội dung (tiêu đề clickbait), cấu trúc (cây trả lời, đồ thị người dùng), cảm xúc (cảm xúc và mức thiếu văn minh). Sau đó so sánh luồng bình luận thật với luồng do LLM (Qwen2.5-7B-Instruct, thêm Qwen2.5-14B-Instruct-AWQ cho một điều kiện) mô phỏng.

## Dữ liệu

Hai đợt thu thập, gộp trong `data/processed/` với cột `period`: đợt 1 (chốt 13/10/2026) 1.244 bài, 20.468 bình luận; đợt 2 (thu 29 đến 30/11/2026, bài đăng từ giữa tháng 10 đến 29/11/2026) 2.911 bài, 48.477 bình luận. Tổng 4.155 bài, 68.945 bình luận; chỉ số luồng tính trên bình luận của 48 giờ đầu. Mã người dùng được băm HMAC-SHA256, tên hiển thị và ảnh đại diện không được lưu, số điện thoại và email bị che.

| Thư mục | Nội dung |
|---|---|
| `data/processed/` | `articles`, `comments`, `threads` (chỉ số cây), `users`, `reply_centrality`, `thread_sentiment` (dạng parquet), các file tóm tắt `*.json`, `edge_check*.csv` (kiểm tra tay cây đã khôi phục) |
| `data/tasks/<clickbait\|sentiment\|incivility>/` | `dev.csv` (nhãn đánh giá), `test.csv` (tập kiểm tra giữ riêng, lấy ngẫu nhiên từ đợt thu thập thứ hai, khi đã có), `train.csv` (dữ liệu công khai, nếu có), `corpus_labels.csv` (`id,label,score`, với cảm xúc thêm `p_neg,p_neu,p_pos`: nhãn của model cuối cho toàn bộ dữ liệu) |
| `data/tasks/clickbait/corpus.csv`, `data/tasks/comments_corpus.csv` | Đầu vào để gán nhãn: toàn bộ bài báo; toàn bộ bình luận (dùng chung cho cảm xúc và thiếu văn minh) |
| `data/external/` | ViClickbait-2025 và UIT-ViCTSD (tải bằng `scripts/fetch_data.py`) |
| `data/simulation/` | Bài mô phỏng, bài chạy thử, ví dụ văn phong, ví dụ theo bài gần nhất, lịch sử người đọc (mã ẩn danh), mốc truy hồi, mốc trung bình chuyên mục (chỉ có id và số), tiêu đề viết lại, các mẫu gán mù |
| `data/simulation/generated/` | Các lượt sinh (`main`: A đến D; `ar`; `scale`: 14B; `temp10`: nhiệt độ 1,0; `rewrite/`: đổi tiêu đề, 3 bản lặp), nhãn cảm xúc và thiếu văn minh, độ tương đồng, bảng Fréchet. Vector E5 không đưa lên git |

Nhãn `dev` do LLM gán theo một hướng dẫn viết sẵn, rồi được rà lại qua các vòng sửa cũng có LLM hỗ trợ. Lịch sử thay đổi xem bằng git.

## Mã nguồn

| Gói | Vai trò |
|---|---|
| `src/crawler/` | Thu thập bài và bình luận: giới hạn tốc độ, tuân thủ robots.txt, dừng khi gặp 403/429. `--exclude-processed` để thu một đợt mới bên cạnh dữ liệu đã chốt |
| `src/processing/` | Ẩn danh, chốt dữ liệu, cây hai cấp và cây khôi phục từ thẻ nhắc tên, kiểm tra cạnh bằng tay |
| `src/features/` | Chỉ số cấu trúc, đồ thị người dùng–bài báo (Louvain), đồ thị trả lời (PageRank, HITS), vector E5 của bài và bình luận (`embeddings.py`, cần GPU) |
| `src/classifiers/` | Thang model cho clickbait, cảm xúc, thiếu văn minh; độ đo và bootstrap dùng chung (`common.py`); tập kiểm tra giữ riêng và mở rộng `dev` (`annotate.py`); fine-tune trên GPU (`finetune.py`) |
| `src/analysis/` | Chỉ số cảm xúc theo luồng; so luồng bài clickbait với bài thường (kể cả ghép cặp theo chủ đề); dự đoán tranh cãi sớm (mô hình bảng và mạng đồ thị trên cây trả lời, `controversy_gnn.py`); phân tích thêm trên kết quả đã lưu (`report_extras.py`) |
| `src/simulation/` | Chọn bài, ví dụ văn phong, các mốc so sánh, prompt, kiểm tra đầu ra, sinh luồng bằng vLLM (`generate.py`), gán nhãn luồng mô phỏng, đánh giá (`evaluate.py`, `frechet.py`, `transfer.py`, `rewrite.py`) |
| `notebooks/` | Notebook GPU (PhoBERT, ViSoBERT, Qwen) của ba bài toán phân loại |

## Cài đặt và chạy

Python 3.9 trở lên: `pip install -r requirements.txt`. Mọi lệnh chạy từ thư mục gốc của repo.

```bash
python -m src.features.structure            # cây và chỉ số cấu trúc
python -m src.features.user_graph           # đồ thị người dùng, Louvain
python -m src.features.reply_graph          # đồ thị trả lời, độ đo trung tâm
python scripts/fetch_data.py                # tải dữ liệu công khai
python -m src.classifiers.data              # dựng train.csv và các corpus
python -m src.classifiers.<clickbait|sentiment|incivility> ladder
python -m src.classifiers.annotate test-sample|test-score|extend-sample|extend-merge <bài toán>
python -m src.analysis.thread_sentiment     # chỉ số cảm xúc (theo xác suất), trả lời tiêu cực, chê tiêu đề theo luồng
python -m src.analysis.clickbait_effect     # -> results/clickbait_effect/ (kèm kiểm định tương đương, ghép cặp)
python -m src.analysis.controversy          # -> results/controversy/ (--label-full, --label volume, --legacy, --period)
python -m src.analysis.report_extras        # ghép cặp, calibration, lỗi theo chuyên mục của dự đoán tranh cãi
python -m src.classifiers.report_extras test-classical|test-extras|dev-fair <bài toán>   # lỗi, calibration, so với cổ điển
python -m src.features.period_extras        # cấu trúc và đồ thị theo đợt, độ ổn định của Louvain
python -m src.simulation.sample             # -> data/simulation/
python -m src.simulation.prompts preview ID A|B|C|D|E|AR
python -m src.simulation.rewrite sheets|evaluate
```

Sinh luồng mô phỏng (cần GPU, vLLM và Qwen2.5-Instruct, chạy trên server):

```bash
python -m src.simulation.generate download                 # tải model vào cache Hugging Face
python -m src.simulation.generate run --out data/simulation/generated/main --conditions A B C D
python -m src.simulation.generate run --out data/simulation/generated/ar --conditions AR
python -m src.simulation.generate run --out data/simulation/generated/scale --conditions A --model Qwen/Qwen2.5-14B-Instruct-AWQ --gpu-memory 0.5 --max-model-len 32768
python -m src.analysis.controversy_gnn vectors|run   # mạng đồ thị cho dự đoán tranh cãi
python -m src.classifiers.finetune <bài toán> --model ... --name ...   # fine-tune trên dev, giữ trọng số
python -m src.features.embeddings           # vector E5 của bài và bình luận
python -m src.simulation.label sentiment --weights results/models/sentiment/visobert_ft
python -m src.simulation.label incivility    # chạy được trên CPU khi model cuối là TF-IDF
python -m src.simulation.gpu_eval           # độ tương đồng ngữ nghĩa, vector E5, khoảng cách Frechet, PhoBERT phân biệt thật/mô phỏng
python -m src.simulation.frechet            # khoảng cách Frechet từ vector đã lưu (chạy được trên CPU)
python -m src.simulation.evaluate           # so luồng thật và mô phỏng, kể cả các mốc theo nội dung bài -> results/simulation_eval/
python -m src.simulation.transfer           # model dự đoán tranh cãi áp lên luồng mô phỏng
python -m src.simulation.label titles --titles data/simulation/rewritten_neutral.csv
```

Toàn bộ vòng chạy lại, theo thứ tự: `bash scripts/rerun_local.sh <giai đoạn>` trên máy và `bash scripts/rerun_server.sh <giai đoạn>` trên server (chạy không tham số để xem danh sách giai đoạn).

Kết quả ghi vào `results/` (không đưa lên git). Khóa băm nằm trong `secrets/` và không bao giờ được đưa lên git.

## Giấy phép

MIT (xem `LICENSE`). Bình luận vốn công khai trên VnExpress và đã được ẩn danh trước khi lưu.
