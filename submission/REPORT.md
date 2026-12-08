# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Dư Văn Hùng – 2A202603975 (làm 1 mình) · Máy: MacBook Apple M1, RAM 16 GB, GPU tích hợp (Metal, offload 37/37 lớp) · Engine: llama.cpp 1.1.1 build 12977 (llama-server, cài bằng Homebrew)
Model: Qwen3-8B (Q4_K_M, Q8_0) · Ngày đo: 08/12/2026

## Khuyến nghị

Theo gate đã chốt trước khi đo, Q4_K_M **trượt** vì same-top 91,569% thấp hơn ngưỡng 97%; Q8_0 là bản duy nhất qua, nên chọn llama.cpp 1.1.1 build 12977 (`llama-server`), `Qwen3-8B-Q8_0.gguf`, `-np 2`. Theo đề, knee chỉ đo trên Q4_K_M: 0,05 req/s (3 request/phút) là cận trên ước tính để lập kế hoạch cho Q8_0, không phải số đo đã kiểm chứng trên Q8_0; `tg128` của Q8_0 là 7,225 so với 12,027 token/s của Q4_K_M, tức Q8_0 mất khoảng 138,4 ms/token ngay trong benchmark decode, sát SLO ITL 150 ms. Chọn 2 thay vì 4 slot vì cùng knee trên Q4_K_M nhưng goodput tối đa cao hơn (0,04448 so với 0,03330 req/s), và trên máy RAM 16 GB, trọng số Q8_0 (8,111 GiB) cộng KV `f16` (576 MiB mỗi slot 4.096 token) chiếm khoảng 9,236 GiB với 2 slot so với 10,361 GiB với 4 slot, chưa tính chi phí chạy. Laptop này chỉ đủ cho một người dùng thử, không đủ phục vụ đội tài xế; nếu chấp nhận nới ngưỡng same-top thì Q4_K_M decode nhanh hơn, nhưng phải ghi lại quyết định đó trước một lần đo mới.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0,05 (đo trên Q4_K_M; cận trên cho Q8_0) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 150 ms | |

## 1 · KV calculator

**Công thức:** bytes/token = 2 × số lớp × số KV head × head_dim × số byte mỗi phần tử. Hệ số 2 tính cả K và V; `f16` dùng 2 byte, `q8_0` dùng trung bình 34/32 byte mỗi phần tử. Các trường tương ứng trong `config.json` là `num_hidden_layers`, `num_key_value_heads` và `head_dim`.

| Config Qwen3 | Số lớp | Số KV head | head_dim | Bytes/token (f16) | MiB ở `-c 4096` (f16) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448,00 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448,00 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576,00 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576,00 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640,00 |

Đối chiếu `llama-server` với cùng trọng số Qwen3-8B-Q4_K_M ở `-c 4096`; lượt dùng KV `q8_0` bật thêm `-fa on`:

| Kiểu KV cache | MiB tính | MiB server | Lệch (%) |
|---|---:|---:|---:|
| f16 | 576,00 | 576,00 | 0 |
| q8_0 | 306,00 | 306,00 | 0 |

Trích mỗi log `results/logs/kv-*.log` một dòng `llama_kv_cache`:

```text
0.15.995.991 I llama_kv_cache: size =  576.00 MiB (  4096 cells,  36 layers,  1/1 seqs), K (f16):  288.00 MiB, V (f16):  288.00 MiB
0.00.359.022 I llama_kv_cache: size =  306.00 MiB (  4096 cells,  36 layers,  1/1 seqs), K (q8_0):  153.00 MiB, V (q8_0):  153.00 MiB
```

Số tính khớp vì Qwen3 dùng GQA, lưu K và V ở mọi lớp attention, và server cấp đúng 4096 ô; Qwen3-0.6B và Qwen3-1.7B cho cùng kết quả vì có cùng số lớp, số KV head và `head_dim`. Dòng kích thước KV chỉ hiện khi bật `-v` và xuất hiện hai lần trong mỗi log: lúc dò cấu hình vừa bộ nhớ và lúc khởi tạo để phục vụ. Không áp dụng trực tiếp công thức này cho model hybrid (không phải mọi lớp đều lưu KV như nhau) hoặc MLA (cache dùng biểu diễn latent).

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 16:38 ngày 08/12/2026, trước khi đo):** A đặt khối system, luật và 18 schema công cụ ở đầu, rồi đặt giờ và câu hỏi trong phần user; B đưa dòng giờ lên đầu phần system, ngay trước khối cố định, và chỉ để câu hỏi trong phần user. Giờ tiến 37 giây và câu hỏi đổi theo từng lượt, còn khối system, luật và schema giữ nguyên. Để ước lượng TTFT trung vị, tôi giả định M1 chạy Qwen3-8B Q4_K_M ở tốc độ prefill hiệu dụng 60 token/giây, cộng 0,2 giây cho chi phí ngoài prefill; cả hai đều là giả định chưa đo. Từ lượt 2 trở đi, A·reuse 0 dự kiến có `cache_n` ≈ 2.980 và `prompt_n` ≈ 52 token mỗi lượt, cho TTFT ≈ 52/60 + 0,2 ≈ 1,1 giây. B·reuse 0 dự kiến có `cache_n` ≈ 12 và `prompt_n` ≈ 3.020 token mỗi lượt, cho TTFT ≈ 3.020/60 + 0,2 ≈ 50,5 giây. B·reuse 256 dự kiến cũng có `cache_n` ≈ 12 và `prompt_n` ≈ 3.020 token mỗi lượt, cho TTFT ≈ 3.020/60 + 0,2 ≈ 50,5 giây. Vậy A·reuse 0 nhanh nhất, còn hai biến thể B gần như ngang nhau: ở A, KV cache giữ được tiền tố dài đến chỗ giờ đổi; ở B, token giờ đổi làm đứt tiền tố ngay đầu, và cơ chế reuse của build 12977 chỉ bỏ qua được token thừa trong cache cũ chứ không thể nhảy qua token mới của prompt để khớp lại khối cố định phía sau.

Đo 20 lượt mỗi biến thể với Qwen3-8B Q4_K_M, `-np 1`, trên Apple M1 16 GB. Lượt 1 là `turn: 0` trong JSON, sau lượt làm nóng ghi riêng trong log; các trung vị tính trên cả 20 lượt.

| Biến thể | TTFT trung vị (s) | TTFT lượt 1 (s) | TTFT min–max từ lượt 2 (s) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|---:|
| A·reuse 0 | 0,610 | 0,682 | 0,602–0,663 | 42,5 | 2.990 |
| B·reuse 0 | 30,576 | 31,395 | 29,637–32,454 | 3.018,5 | 14 |
| B·reuse 256 | 31,515 | 31,029 | 29,001–35,353 | 3.018,5 | 14 |

**Tốc độ thực đo:** Trung vị của `prompt_n / (prompt_ms / 1000)` theo từng lượt là 99,4 token/s ở B·reuse 0 và 96,8 token/s ở B·reuse 256. Theo TTFT trung vị, hai biến thể B chậm gấp 50,1 và 51,6 lần A.

**So với dự đoán:** Đúng về thứ tự (A nhanh nhất, hai B gần nhau), về `cache_n` (A giữ 2.990 so với dự đoán 2.980; B giữ 14 so với 12), và về việc reuse 256 không cứu B. Dự đoán cao hơn thực đo 0,49 s ở A (ước 1,1 s), 19,92 s ở B·reuse 0 và 18,99 s ở B·reuse 256 (cùng ước 50,5 s): prefill nhanh hơn giả định 60 token/s, còn A tính lại ít token hơn dự kiến (42,5 thay vì 52) và phần TTFT ngoài prefill chỉ khoảng 0,011 s ở trung vị thay vì 0,2 s.

**Cơ chế:** Một token giờ đổi ngay đầu B làm đứt tiền tố chung, nên KV của khối cố định phía sau không được tái dùng dù văn bản không đổi. Trong build 12977, `--cache-reuse 256` có thể bỏ qua token trong cache cũ nhưng không nhảy qua token mới bị lệch trong prompt để khớp lại khối phía sau.

**Cho Trợ lý Vận hành:** Đặt system, luật và schema công cụ ở đầu prompt, đưa giờ và câu hỏi thay đổi xuống cuối để tái dùng KV cache.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,02 · same-top ≥ 97 % · điểm tiếng Việt giảm ≤ 3,34 điểm so với bản lớn nhất (ghi lúc 16:38 ngày 08/12/2026). Lý do: trợ lý LogiX phải giữ đúng mã vận đơn, số liệu và quyết định vận hành khi gọi công cụ, nên đặt trần KLD và sàn trùng token đầu chặt; 30 task thì một task là 3,33 điểm, tức chỉ chấp nhận kém Q8_0 tối đa một câu.

Đo xong lúc 18:20 trên Apple M1 16 GB, Docker đã tắt. Đề yêu cầu so với logits gốc 16 bit do giảng viên phát, nhưng nhóm không có file đó nên dùng Q8_0 làm bản gốc (`--base-model models/Qwen3-8B-Q8_0.gguf`, file `results/Qwen3-8B-Q8_0.kld`, 8 chunk × 512 token). Q8_0 so với chính nó nên KLD gần 0 và same-top gần 100% là hiển nhiên, không chứng minh Q8_0 tốt so với bản 16 bit. Chỉ Q4_K_M thực sự được kiểm ở cửa 1, và chỉ so với Q8_0.

| Bản quant | GiB | tg128 token/s (mean ± SD; số lần lặp) | pp512 token/s (mean ± SD) | Mean KLD | Same-top (%) | Tỉ lệ PPL | Tiếng Việt | Cửa 1 | Cửa 3 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Q4_K_M | 4,682 | 12,027 ± 0,165 (5) | 123,536 ± 3,076 | 0,012252 | 91,569 | 1,009422 | 24/30 | Trượt | Đạt | Trượt |
| Q8_0 | 8,111 | 7,225 ± 0,037 (5) | 136,451 ± 0,357 | 0,000000 | 99,951 | 0,999999 | 24/30 | Đạt (tự so) | Đạt | Qua |

Cửa 2 (needle, context dài) không chạy vì là phần tùy chọn của lab. Ngưỡng được ghi trước khi đo và không nới sau khi thấy kết quả. **Q4_K_M trượt gate** vì same-top 91,569%, thấp hơn ngưỡng 97% đúng 5,431 điểm phần trăm. Bản này vẫn đạt ngưỡng mean KLD (0,012252, thấp hơn trần 0,02 là 0,007748) và cửa 3 (giảm 0 điểm phần trăm, thấp hơn mức cho phép 3,34 điểm phần trăm).

So với Q8_0, Q4_K_M tăng tốc decode (`tg128`: 1,665×, nhanh hơn 66,45%) nhưng không tăng tốc prefill (`pp512`: 0,905×, chậm hơn 9,46% trên máy này).

Dù same-top của Q4_K_M thấp hơn ngưỡng, hai bản cùng đạt 24/30 task tiếng Việt. Mẫu 30 task còn nhỏ nên điểm bằng nhau chưa đủ để kết luận hai bản có chất lượng tương đương.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán (ghi lúc 16:38 ngày 08/12/2026, trước khi đo):** Tôi dự đoán `-np 2` cho knee cao nhất trên M1: hai slot cho phép request mới bắt đầu trong khi request trước còn decode, giúp giảm thời gian chờ so với `-np 1`. Với `-np 4`, tôi dự đoán lợi ích từ xử lý đồng thời không đủ bù tranh chấp tài nguyên trên M1. Khi nhiều slot cùng decode, tôi kỳ vọng ITL mỗi request tăng, rõ nhất ở `-np 4`; ở tải nhẹ, chỉ tăng số slot chưa chắc làm ITL tăng.

**SLO (ghi lúc 16:38 ngày 08/12/2026, trước khi đo):** TTFT p95 ≤ 2 s · ITL ≤ 150 ms (`--slo-itl 0.15`). Nới ITL so với mặc định 100 ms vì câu trả lời cho tài xế ngắn, phản hồi sớm quan trọng hơn nhịp sinh token; và vì Qwen3-8B Q4_K_M trên MacBook Air M4 chỉ decode 12,8–13,6 token/s (74–78 ms/token, theo README), máy M1 chậm hơn có nguy cơ vượt 100 ms ngay cả khi không có tải.

**TTFT p95 (s)** — lần đo chính trên Q4_K_M, Docker đã tắt (`results/sweep.json`).

| Tải (req/s) | `-np 1` | `-np 2` | `-np 4` |
|---:|---:|---:|---:|
| 0,05 | 3,726 | 1,676 | 1,082 |
| 0,075 | 4,287 | 3,331 | 3,263 |
| 0,1 | 5,996 | 4,255 | 6,413 |
| 0,125 | 5,940 | 5,074 | 10,375 |
| 0,187 | 6,685 | 10,892 | 9,246 |

| `-np` | Knee (req/s) | TTFT p95 tại knee (s) | ITL p50 ở 0,05 req/s (ms) | ITL p50 ở 0,187 req/s (ms) | Goodput tối đa (req/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | Không thấy | — | 89,36 | 88,42 | 0,08133 |
| 2 | 0,05 | 1,676 | 90,53 | 157,42 | 0,04448 |
| 4 | 0,05 | 1,082 | 92,20 | 277,92 | 0,03330 |

- `-np 1` không có knee ở các mức đã thử: một request chiếm slot khoảng 3,4 s ở tải nhẹ, nên nếu hai request đến sát nhau, request sau phải chờ quá 2 s. Vì 0,05 req/s là mức thấp nhất đã thử, knee của `-np 1` nếu có nằm dưới mức này và chưa được đo.
- Dự đoán `-np 2` thắng, nhưng thực tế `-np 2` và `-np 4` hòa ở 0,05 req/s; `-np 4` có TTFT p95 thấp hơn tại knee nhưng goodput tối đa thấp hơn. Thêm slot giảm TTFT ở tải nhẹ nhưng đổi lại ITL cao hơn khi tải tăng: ITL p50 vượt 150 ms từ 0,125 req/s với `-np 2`, từ 0,1 req/s với `-np 4`, và không vượt ở mức nào với `-np 1`. Script xác định knee theo TTFT p95 và độ ổn định, không dùng ITL để loại cả mức tải; goodput chỉ đếm request đạt cả hai ngưỡng.
- Ở 0,125 req/s với `-np 4`, TTFT p95 là 1,382 s ở lần đầu khi Docker còn bật (`results/sweep_run1_docker_on.json`), dưới 2 s, nhưng lên 10,375 s ở lần đo chính; p95 trên 20 request là ước lượng nhiễu, không thể quy chênh lệch riêng cho Docker.

![Knee](../results/sweep.svg)

## Giới hạn

- Task 1 và 2 đo khi Docker Desktop chiếm khoảng 10 GB RAM, máy swap nặng và Q8_0 đang tải nền; thời gian khởi tạo và TTFT có thể bị kéo dài. Task 3 và 4 đo lại sau khi tắt Docker; hai file `_run1_docker_on.json` chỉ để đối chiếu: `tg128` của Q8_0 tăng từ 5,051 lên 7,225 token/s.
- Logits gốc là Q8_0, không phải bản 16 bit của giảng viên; KLD và same-top không phản ánh độ lệch so với bản 16 bit.
- Không chạy cửa 2, nên gate chưa kiểm khả năng truy xuất thông tin trong ngữ cảnh dài.
- Knee đo trên Q4_K_M, chưa đo trên Q8_0 được khuyến nghị; chưa biết Q8_0 giữ được mức tải nào.
- Mỗi mức tải có 20 request và dùng một seed, nên TTFT p95 dễ dao động; chưa biết kết quả dưới 0,05 req/s.
- Chỉ có 30 task tiếng Việt và 8 chunk × 512 token cho KLD; điểm tiếng Việt và KLD có thể thay đổi trên tập khác.
- SLO ITL được nới từ 100 lên 150 ms trước khi đo; goodput có thể cao hơn so với khi dùng ngưỡng 100 ms.
- MacBook Pro M1 16 GB vẫn mở VS Code, Discord và Claude; lần đo lại bắt đầu khi máy chạy pin. Tải nền và chế độ nguồn có thể làm lệch throughput và độ trễ.
- Chạy trực tiếp các script starter trong `steps/` bằng `python3`, với llama.cpp cài qua Homebrew; đổi build hoặc cách triển khai có thể làm thay đổi tốc độ và độ trễ.
