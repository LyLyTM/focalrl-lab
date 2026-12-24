# focalrl-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của bài toán gán credit trong RL agent dài hạn:
advantage cấp quỹ đạo kiểu GRPO lệch khỏi credit từng hành động bao nhiêu,
và sửa lỗi cục bộ kiểu FocalRL mua được bao nhiêu dưới cùng ngân sách
rollout — lấy cảm hứng từ abstract của arXiv:2612.37570 — *Focal Credit
Assignment for Ultra Long-Horizon Agentic Reinforcement Learning*
(Shengda Fan, Zihao Tang, Shengze Huang, Murong Ma, Haizhen Huang, Weiwei
Deng, Yeyun Gong, Jian Jiao, Yankai Lin, nộp 22/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống hay số liệu của tác
> giả (BrowseComp 57,9% với Qwen3.5-9B, GAIA, SWE-bench Verified đều là
> khẳng định của tác giả, chưa tái lập). Nó tự định nghĩa một MDP chuỗi nhỏ
> mà mọi đại lượng đều tính exact, để soi cơ chế.

## Mô hình

- **Chuỗi `T` bước**: bước *quan trọng* policy chọn hành động tốt với xác
  suất `pi` (hành động xấu làm hỏng cả tác vụ), bước *trung tính* hành động
  không ảnh hưởng kết quả. Phần thưởng `R = 1` khi mọi bước quan trọng đều
  tốt; `P` là xác suất thành công.
- **Credit GRPO**: `A = R − P` (giới hạn nhóm lớn của trung bình nhóm) gán
  cho mọi hành động. **Credit lý tưởng**: `A*_t = Q(s_t,a_t) − V(s_t)`.
  Lệch phân rã exact: `A − A*_t = [V(s_t) − P] + [R − Q(s_t,a_t)]` —
  offset giá trị kế thừa lịch sử + ngẫu nhiên hậu tố.
- **Sửa cục bộ (kiểu FocalRL)**: khôi phục trạng thái ngay trước lỗi đã định
  vị, lấy mẫu đoạn tiếp nối ngắn (cửa sổ `w` bước) chấm bằng rubric; locator
  có precision, rubric có nhiễu lật điểm. So sánh dưới **cùng ngân sách
  bước rollout**.
- Bốn hồ sơ: **A** đều `pi=4/5`, `T=12`; **B** 3 nút thắt `pi=1/2` giữa 17
  bước trung tính, `T=20`; **C** như B nhưng bước còn lại `pi=19/20`;
  **D** 4 nút thắt, `T=40`.

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Credit quỹ đạo không thiên lệch, chỉ nhiễu — và nhiễu chiếm gần hết.**
   `E[A|tốt] − E[A|xấu]` bằng đúng tín hiệu lý tưởng ở mọi bước (test kiểm
   chứng), nhưng phân rã phương sai `Var(A) = Var(lịch sử) + Var(A*) +
   Var(hậu tố)` (ba phần không tương quan từng cặp) cho thấy phần tín hiệu
   thật `A*` rất nhỏ ở đầu chuỗi: hồ sơ A tại `t=0` chỉ **1,84%** phương sai
   là tín hiệu, **98,16%** là ngẫu nhiên hậu tố; tại `t=5` lịch sử 15,14% +
   hậu tố 79,23%; cuối chuỗi `t=11` lịch sử 78,52%, tín hiệu 21,48%. Hồ sơ
   C bước đầu tín hiệu chỉ 0,29%. Bước trung tính nhận credit nhiễu thuần
   100%. GRPO không sai hướng — nó trả tín hiệu đúng bằng một kênh mà
   >90% năng lượng là nhiễu không liên quan tới hành động được chấm.
2. **Hành động tốt bị phạt là thường, hành động xấu không bao giờ được
   thưởng.** Xác suất hành động tốt ở nút thắt đầu tiên vẫn nhận advantage
   âm: B **75,00%**, D **87,50%**, A `t=0` **91,41%**, C `t=0` **94,50%**
   (đúng bằng `1 − P/pi_t`: hậu tố tự hỏng). Ngược lại hành động xấu luôn
   cho `R=0` nên advantage luôn âm — bất đối xứng này là cấu trúc của phần
   thưởng nhị phân, không phải lỗi thuật toán.
3. **Thay đổi giá trị sắc tập trung chỉ khi `pi` dị thể.** Khối lượng
   `E|V(s_{t+1}) − V(s_t)| = 2P(1−pi_t)` ở bước quan trọng, 0 ở bước trung
   tính — **không phụ thuộc vị trí**. `pi` đều (A) thì khối lượng đều:
   top-3 bước chỉ 25,00%. Nút thắt dị thể (C): top-3 giữ **63,83%**; B/D
   (bước còn lại trung tính) 100%/75,00%. "Ít hành động gây thay đổi giá
   trị sắc" là tính chất của độ dị thể kỹ năng, không phải của độ dài
   chuỗi.
4. **Nhóm suy biến nuốt ngân sách theo hàm mũ số nút thắt.** Xác suất cả
   nhóm cùng kết quả (advantage = 0, không học được gì): `k` nút thắt
   `pi=1/2`, nhóm `G=16`: k=2 là 1,00%, k=3 **11,81%**, k=4 **35,61%**,
   k=6 **77,73%**, k=8 **93,93%**; `G=64` vẫn 77,84% ở k=8. Tăng kích thước
   nhóm không cứu được chân trời dài — `P` sụp theo hàm mũ còn `G` tăng
   tuyến tính theo ngân sách.
5. **Sửa cục bộ thắng cùng ngân sách, và thắng càng rõ khi chuỗi càng
   dài.** Ngân sách 400 bước rollout, cửa sổ 3: phương sai ước lượng tín
   hiệu nút thắt đầu tiên — B: toàn cục 0,00547 so cục bộ **0,00188**
   (2,91 lần), C: 0,00248 so 0,00186 (1,33 lần — bước nhẹ `19/20` làm `P`
   nhỏ nhưng cũng làm tín hiệu toàn cục rẻ hơn tương đối), D (`T=40`):
   0,00586 so 0,00188 (**3,12 lần**). Chia ngân sách tối ưu cho một nút
   thắt đã định vị là **0 bước toàn cục** ở cả ba hồ sơ: khi locator đã
   biết lỗi ở đâu, rollout toàn quỹ đạo là cách mua tín hiệu đắt nhất.
   (Toàn cục vẫn cần để *phát hiện* nút thắt chưa biết — mô hình này chỉ
   chấm tín hiệu tại nút đã định vị.)
6. **Precision locator và nhiễu rubric nhân phương sai theo nghịch đảo
   bình phương biên độ.** Biên độ tín hiệu cục bộ co theo
   `precision·(1−2·noise)`, phương sai ước lượng không thiên lệch phình
   theo `1/biên độ²`: B precision `1/2` làm phương sai gấp đúng 4
   (0,00188 → 0,00752, đã thua toàn cục 0,00547); nhiễu rubric `1/4` cũng
   0,00752; cả hai cùng lúc 0,03008; nhiễu `2/5` là 0,04699 kể cả precision
   hoàn hảo. Ngưỡng hoà vốn precision ≈ 0,59 khi rubric sạch. Locator/rubric
   yếu hơn ngưỡng này thì sửa cục bộ tệ hơn GRPO thuần — chất lượng định
   vị là điều kiện tiên quyết, không phải chi tiết triển khai.
7. **Cửa sổ tiếp nối càng hẹp càng tốt — cho tới khi nó cắt mất ngữ cảnh
   sửa lỗi.** Hồ sơ C, ngân sách 600: cửa sổ 1 phương sai 0,00042, cửa sổ
   3 là 0,00124, cửa sổ 5 là 0,00201; cửa sổ 6 (chạm nút thắt kế tiếp,
   `p_local` rơi 40,73% → 20,36%) phương sai *giảm* xuống 0,00162 vì
   phương sai Bernoulli `q(1−q)` co khi `q` xa `1/2` — nhưng đó là tín
   hiệu về cả hai nút thắt trộn lẫn, không còn là credit của riêng nút
   được sửa. Đo phương sai mà không đo độ thuần của tín hiệu sẽ chọn cửa
   sổ rộng sai lý do.
8. **Định vị lỗi: bước thay đổi giá trị lớn nhất thắng áp đảo, bước cuối
   gần như vô ích.** Trên quỹ đạo thất bại, precision của locator chọn
   bước có `E|ΔV|` lớn nhất: B **57,14%** (so ngẫu nhiên đều 5,00%, bước
   cuối 0,00%), C 40,82% (đều 5,00%, cuối 0,29%), D 53,33% (đều 2,50%).
   Ngay cả `pi` đều (A) locator này đạt 21,48% vì lỗi đầu tiên thiên về
   đầu chuỗi. Lỗi hậu quả lớn nhất thường là lỗi *đầu tiên*, không phải
   lỗi nhìn thấy ở cuối.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test, đối chiếu brute-force
python3 -m benchmarks.bench             # 8 bảng số exact
```

## Giới hạn

MDP chuỗi một chiều, hành động xấu hấp thụ (không phục hồi), phần thưởng
nhị phân, advantage không chuẩn hoá theo độ lệch chuẩn nhóm, locator/rubric
mô hình hoá bằng precision/nhiễu vô hướng, chi phí tính theo bước rollout
(không tính chi phí locator). Kết luận là về cơ chế trong mô hình đồ chơi,
không phải về FocalRL thật.

## English summary

Exact rational toy model of GRPO trajectory-level credit vs ideal
action-level credit on a chain MDP with critical (bottleneck) and neutral
steps, inspired by the FocalRL abstract (arXiv:2612.37570); the authors'
system and numbers are not reproduced. Findings: trajectory credit is an
unbiased but extremely noisy signal (>90% of its variance at early steps
is history offset + suffix stochasticity, not action signal); good
bottleneck actions are punished 75–95% of the time while bad actions are
never rewarded; sharp value changes concentrate only under skill
heterogeneity (mass `2P(1-pi_t)`, position-free); degenerate GRPO groups
grow exponentially in the number of bottlenecks (93.93% at k=8, G=16);
local repair beats global rollouts 1.33–3.12x in estimator variance under
the same step budget, with an all-local optimal split once the error is
located; locator precision and rubric noise inflate variance by the
inverse square of signal amplitude (break-even precision ≈ 0.59); narrower
continuation windows are better until they mix in the next bottleneck; a
max-value-change locator reaches 40–57% precision on failed trajectories
vs 2.5–5% uniform.

MIT License. Tác giả: Ly Ly.
