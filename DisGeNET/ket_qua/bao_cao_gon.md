# Báo cáo đêm 23/11/2026: làm gọn bản không GPU

Mục tiêu (bạn đặt): nhẹ, dễ dùng, vẫn hơn BGF, cơ chế dễ hiểu và có lý.
Luật chơi giữ nguyên: chọn trên **nửa A valid**; chấm **nửa B một lần** cho bản chốt. Sáng 23/11 bạn cho chấm test một lần cho hai bản gọn có lý (mục 9).
Ngưỡng đã thống nhất: bản gọn được nhận nếu trên nửa B vẫn hơn BGF cả 3 chỉ số, và MRR thua bản hiện tại cùng số thế giới không quá ~0,003.

Mọi số dưới đây là **nửa A valid** trừ khi ghi "nửa B". Ngoặc vuông = khoảng tin cậy 95% của chênh lệch (bootstrap ghép cặp, 1000 lần); khoảng chứa 0 = chưa chắc.

## 1. Kết luận nhanh

**Test (chấm 1 lần, mục 9): cả hai bản gọn có lý hơn BGF cả 3 chỉ số.** DisGeNET 0,4495 / 0,4050 / 0,5335 (BGF 0,429 / 0,377 / 0,529); STITCH 0,7121 / 0,6690 / 0,7983 (BGF 0,702 / 0,657 / 0,795).

**Công thức gọn, dùng chung cho cả hai đồ thị** (không GPU):
1. EASE lọc 500 ứng viên cho mỗi câu hỏi.
2. Mỗi ứng viên có 21 cột bằng chứng, gom thành 6 nhóm: điểm EASE + vị trí, bậc, Jaccard, luật, SVD, bạn cùng top.
3. **Một** giám khảo LightGBM chấm, học trên các "thế giới tập luyện".
4. Giám khảo bị ép **"có lý"**: bằng chứng mạnh hơn thì điểm không được giảm. Ép mọi nhóm, **trừ** nhóm nào ép vào làm tụt điểm trên nửa A. Riêng bậc (độ phổ biến) luôn để tự do, vì không có chiều "tốt hơn".

So với bản không GPU cũ: 1 giám khảo thay 2, bỏ bước chấm chéo 3 phần, 21 cột thay 27, học giám khảo nhanh hơn 3–4 lần.

**Kết quả nửa B** (mỗi bản chấm đúng 1 lần):

| Đồ thị | Bản | Nửa B MRR / H@1 / H@10 | Hơn BGF cả 3? | Ép có lý với | Chi phí CPU |
|---|---|---|---|---|---|
| DisGeNET | Gọn, có lý một phần, 1 thế giới | 0,4564 / 0,4147 / 0,5345 | **Có** | EASE, vị trí, luật, SVD | ~30 phút |
| DisGeNET | Gọn tự do, 4 thế giới | 0,4625 / 0,4208 / 0,5402 | **Có** | (không ép) | ~1 giờ |
| STITCH | Gọn, có lý hoàn toàn (chỉ dạng z), 10 thế giới | 0,7147 / 0,6711 / 0,7991 | **Có** | mọi nhóm | ~½ giờ |

BGF (số test bài báo): DisGeNET 0,429 / 0,377 / 0,529; STITCH 0,702 / 0,657 / 0,795.

**Nên dùng bản nào:**
- STITCH: bản có lý hoàn toàn, 10 thế giới. Có lý ở mọi nhóm, hơn BGF cả 3, hơn cả bản nhẹ GPU ở MRR (+0,009) và H@1 (+0,017), chỉ thua H@10 (−0,008).
- DisGeNET: bản **có lý một phần, 1 thế giới**. Nhẹ nhất (~30 phút CPU), hơn BGF cả 3 trên nửa B, qua ngưỡng (−0,0024 so với 2 giám khảo), có lý với điểm EASE, vị trí, luật, SVD. Muốn thêm điểm mà vẫn không GPU thì dùng bản gọn tự do 4 thế giới (~1 giờ, nửa B +0,006 MRR), nhưng bản này không ép có lý và sát mép ngưỡng. Bản có lý một phần 4 thế giới **không chọn**: ở nửa A thua 2 giám khảo 4 thế giới −0,0034 (quá ngưỡng 0,003) và học giám khảo mất 65 phút, nên không chấm nửa B (mục 5).

**Điều đáng nói nhất về "có lý":** giám khảo tự do hay làm điều vô lý: thêm bằng chứng mà ứng viên lại tụt hạng (28–45% số lần thử, mục 7). Ép có lý trên STITCH không mất gì, còn được thêm. Trên DisGeNET, ép Jaccard và bạn cùng top thì mất rõ (0,014–0,017); ép phần còn lại thì gần như miễn phí.

**Cái giá của bản gọn:** vẫn kém bản chính có GPU. DisGeNET kém ~0,014–0,020 MRR trên nửa B (bản chính 0,4760). STITCH kém ~0,003 MRR (chưa chắc) và ~0,012 H@10. Bản gọn là bản "nhẹ, dễ hiểu", không phải bản điểm cao nhất.

## Cơ chế bản gọn, nói đơn giản

Ví dụ DisGeNET: cho một bệnh, đoán gen liên quan (STITCH: cho một hoá chất, đoán protein). Chỉ dùng các cạnh đã biết của đồ thị, không tên, không dữ liệu ngoài, **không GPU**.
Giống tuyển dụng hai bước:

1. **Lọc hồ sơ (vòng 1, EASE).** Ý tưởng "người mua món này cũng mua món kia": bệnh giống nhau thì hay có gen giống nhau. EASE là một phép tính tuyến tính làm một lần. Mỗi câu hỏi giữ 500 ứng viên (khoảng 78% đáp án lọt vào 500 này).
2. **Phỏng vấn (một giám khảo).** Mỗi ứng viên có 21 con số bằng chứng, gom thành 6 nhóm:
   - điểm vòng 1 (EASE), kèm vị trí trong danh sách;
   - độ phổ biến (bậc) của ứng viên và của câu hỏi;
   - hàng xóm chung (Jaccard) với các đáp án đã biết;
   - luật "A hay đi cùng B" (lấy luật mạnh nhất);
   - giống các đáp án đã biết (vector SVD của đồ thị);
   - "bạn cùng top": giống 5 ứng viên mạnh nhất vòng 1.
   Giám khảo là LightGBM xếp hạng (một rừng cây quyết định).
3. **Học trên "thế giới tập luyện".** Giấu 10% cạnh đã biết rồi bắt máy đoán lại. Nhờ vậy giám khảo học được bằng chứng nào đáng tin. Nhiều thế giới = luyện trên nhiều đề khác nhau, chắc tay hơn.
4. **Điểm cuối** = điểm giám khảo + mu × điểm vòng 1 (mu chọn trên nửa A).

So với bản cũ đã bỏ: giám khảo 1, bước chấm chéo 3 phần, 2 cột đếm đường, 4 cột EASE tách chiều (27 → 21 cột, 2 → 1 giám khảo).

Giám khảo dựa vào đâu (phần đóng góp "gain", 1 thế giới):

| Nhóm | DisGeNET | STITCH |
|---|---|---|
| Điểm EASE | 44,8% | 48,9% |
| Vị trí vòng 1 | 14,9% | 13,6% |
| Luật | 16,5% | 5,7% |
| SVD (giống đáp án đã biết) | 10,9% | 11,1% |
| Jaccard (hàng xóm chung) | 7,4% | 14,1% |
| Bạn cùng top | 3,5% | 4,6% |
| Bậc (độ phổ biến) | 2,0% | 2,1% |

## 2. Cách 1: một giám khảo thay hai

Trước: EASE chọn 500 ứng viên → giám khảo 1 → chấm chéo 3 phần trên thế giới tập luyện → "bạn cùng top" theo giám khảo 1 → giám khảo 2.
Sau: "bạn cùng top" lấy theo **điểm EASE** (không cần giám khảo 1) → **một giám khảo duy nhất** nhìn mọi cột cùng lúc.
Ví dụ dễ hình dung: trước đây có vòng sơ khảo rồi chung khảo; giờ chỉ còn một hội đồng chấm một lần, nhưng được xem đủ hồ sơ ngay từ đầu.

| | DisGeNET 1 thế giới | DisGeNET 4 thế giới | STITCH 1 thế giới |
|---|---|---|---|
| 2 giám khảo (bản hiện tại) | 0,4547 / 0,4148 / 0,5280 | 0,4615 / 0,4196 / 0,5382 | 0,7100 / 0,6611 / 0,8017 |
| **1 giám khảo** (27 cột) | 0,4524 / 0,4101 / 0,5293 | 0,4600 / 0,4190 / 0,5371 | 0,7113 / 0,6635 / 0,8057 |
| Chênh MRR | −0,0023 [−0,0037; −0,0009] | −0,0014 [−0,0027; −0,0001] | +0,0013 [−0,0004; +0,0030] |
| Thời gian học giám khảo | 2010 s → **551 s** | 6815 s → **2567 s** (*) | 478 s → **149 s** |

(MRR / H@1 / H@10.) (*) lượt 4 thế giới chạy song song với việc khác một lúc nên số giây bị đội lên.
Kết luận: thua rất ít trên DisGeNET (trong ngưỡng 0,003), **không thua** trên STITCH (H@10 còn hơn +0,0039), học nhanh hơn 3–4 lần, và bỏ hẳn bước chấm chéo 3 phần.
Riêng 4 thế giới DisGeNET: 1 giám khảo (0,4600) đã nhỉnh hơn bản đang khuyên dùng "nhẹ GPU + luật" (0,4586; +0,0015 [−0,0002; +0,0033], H@1 +0,0046) mà **không cần GPU**.

## 3. Cách 2: bỏ thử từng nhóm bằng chứng

Mỗi lần bỏ một nhóm cột, học lại 1 giám khảo (1 thế giới), xem mất bao nhiêu MRR so với bản đủ 27 cột.
Âm = nhóm đó có ích (bỏ thì tụt); quanh 0 = thừa.

| Nhóm bằng chứng (số cột) | Ý nghĩa đời thường | DisGeNET | STITCH |
|---|---|---|---|
| Đếm đường (2) | "bạn của bạn": số đường 3 bước bệnh→gen→bệnh→gen | +0,0000 [−0,0010; +0,0011] | +0,0009 [−0,0025; +0,0043] |
| Bậc (2) | độ phổ biến của gen và của bệnh | −0,0010 [−0,0020; +0,0001] | −0,0001 [−0,0019; +0,0015] |
| Jaccard (4) | ứng viên và các đáp án đã biết có chung nhiều "hàng xóm" không | **−0,0033** [−0,0045; −0,0020] | +0,0012 [−0,0018; +0,0039] |
| EASE thêm (4) | điểm EASE tách riêng 2 chiều + thứ hạng | +0,0002 [−0,0009; +0,0013] | −0,0006 [−0,0027; +0,0015] |
| Luật (4) | "gen A thường đi cùng gen B" mạnh nhất | **−0,0058** [−0,0071; −0,0043] | +0,0025 [−0,0008; +0,0055] |
| SVD (7) | ứng viên có "hồ sơ" giống các đáp án đã biết không | −0,0007 [−0,0020; +0,0005] | −0,0017 [−0,0036; +0,0002] |
| Bạn cùng top (3) | ứng viên có giống 5 ứng viên mạnh nhất không | **−0,0053** [−0,0067; −0,0039] | **−0,0035** [−0,0056; −0,0014] |

Thừa ở **cả hai** đồ thị: đếm đường, EASE thêm. Cần thiết: bạn cùng top (cả hai), luật và Jaccard (DisGeNET).

Bỏ **cùng lúc** nhiều nhóm (vì các nhóm có thể thay thế nhau, phải thử chung):

| Bản | DisGeNET 1 thế giới | STITCH 1 thế giới |
|---|---|---|
| Đủ 27 cột | 0,4524 | 0,7113 |
| **Bỏ đếm đường + EASE thêm (21 cột)** | **0,4526** (+0,0002; H@10 +0,0031 có ý nghĩa) | **0,7136** (+0,0023) |
| Bỏ thêm SVD (14 cột) | 0,4499 (−0,0025 [−0,0039; −0,0012]; so 2 giám khảo −0,0048 → **trượt ngưỡng**) | 0,7110 (−0,0003) |
| Bỏ thêm bậc (12 cột) | — | 0,7102 (−0,0011) |

Kết luận: bản **21 cột** (bỏ đếm đường + EASE thêm) là điểm dừng hợp lý cho cả hai đồ thị. Bỏ tiếp SVD thì DisGeNET tụt rõ: SVD và "EASE thêm" thay được cho nhau (bỏ một trong hai không sao, bỏ cả hai thì tụt), nên giữ SVD (dễ giải thích hơn: "giống các đáp án đã biết").

## 4. Cách 3: giám khảo "có lý" (đơn điệu)

Ép giám khảo theo luật: bằng chứng mạnh hơn (nhiều hàng xóm chung hơn, luật mạnh hơn, giống đáp án hơn...) thì điểm **không được giảm**. Riêng cột độ phổ biến để tự do.

| | DisGeNET | STITCH |
|---|---|---|
| Có lý, cách "intermediate", 27 cột | 0,4399 (**−0,0126** so với không ép) | 0,7113 (+0,0000) |
| Có lý, cách "advanced" (nới hơn), 27 cột | 0,4376 (**−0,0148** [−0,0165; −0,0132]) | 0,7108 (−0,0005) |
| Có lý trên bản 21 cột | — | 0,7095 (−0,0040 [−0,0088; +0,0005] so với 21 cột không ép) |

Kết luận: **ép có lý thì DisGeNET mất 0,013–0,015 MRR** (gấp 4–5 lần ngưỡng 0,003), STITCH gần như không mất.
Không dùng ép cứng. Thay vào đó đo xem giám khảo **không ép** có hay làm điều vô lý không (mục 7).

## 5. DisGeNET: bản gọn 21 cột, chấm nửa B một lần

| Bản (MRR / H@1 / H@10) | nửa A (chọn) | **nửa B** (chấm 1 lần) |
|---|---|---|
| **Gọn 21 cột, 1 giám khảo, 1 thế giới** | 0,4526 / 0,4097 / 0,5324 | **0,4574 / 0,4154 / 0,5359** |
| **Gọn 21 cột, 1 giám khảo, 4 thế giới** | 0,4591 / 0,4171 / 0,5364 | **0,4625 / 0,4208 / 0,5402** |
| **Gọn, có lý một phần** (ép trừ Jaccard + bạn cùng top, mục 7), 1 thế giới | 0,4517 / 0,4089 / 0,5316 | **0,4564 / 0,4147 / 0,5345** |
| Gọn, có lý một phần, 4 thế giới | 0,4581 / 0,4167 / 0,5333 | không chấm (trượt ngưỡng ở nửa A) |
| Tham khảo: không GPU 2 giám khảo, 1 thế giới | 0,4547 / 0,4148 / 0,5280 | 0,4588 / 0,4193 / 0,5312 |
| Tham khảo: không GPU 2 giám khảo, 4 thế giới | 0,4615 / 0,4196 / 0,5382 | 0,4654 / 0,4240 / 0,5419 |
| Tham khảo: nhẹ GPU + luật (đang khuyên dùng) | 0,4586 / 0,4144 / 0,5396 | 0,4633 / 0,4199 / 0,5429 |
| Tham khảo: bản chính 10 thế giới (có GPU) | 0,4705 / 0,4285 / 0,5478 | 0,4760 / 0,4354 / 0,5506 |
| BGF (số test bài báo) | | 0,429 / 0,377 / 0,529 |

1 thế giới, nửa B so với 2 giám khảo: MRR −0,0014 [−0,0029; −0,0000] (**trong ngưỡng**), H@1 −0,0039 [−0,0061; −0,0018], H@10 **+0,0047** [+0,0025; +0,0071].
Nghĩa là: bản gọn hơi kém ở "đoán trúng ngay câu đầu" nhưng đưa được nhiều đáp án vào top 10 hơn.
So với BGF trên nửa B: hơn cả 3 (MRR +0,028, H@1 +0,038, H@10 +0,007) → **qua ngưỡng**.

4 thế giới, nửa B so với 2 giám khảo: MRR **−0,0030** [−0,0041; −0,0018] (chính xác −0,00296: **qua ngưỡng nhưng sát mép**), H@1 −0,0032, H@10 −0,0017 (chưa chắc).
So với bản đang khuyên dùng "nhẹ GPU + luật" trên nửa B: MRR −0,0009 [−0,0025; +0,0008], H@1 +0,0010, H@10 −0,0027 [−0,0053; +0,0001]: **ngang nhau** (mọi khoảng đều chứa 0), mà **không cần GPU**.
So với BGF trên nửa B: hơn cả 3 (MRR +0,034, H@1 +0,044, H@10 +0,011).
Ở nửa A, bản 27 cột 1 giám khảo 4 thế giới nhỉnh hơn bản 21 cột 0,0009 [−0,0018; −0,0000]. Vẫn chọn 21 cột vì đã qua ngưỡng và đơn giản hơn (đúng luật đã thống nhất). Bản 27 cột không chấm nửa B, để khỏi chọn lại theo nửa B.

Giám khảo 4 thế giới dựa vào: điểm EASE 50,2%, luật 16,6%, vị trí vòng 1 16,0%, SVD 7,7%, Jaccard 5,9%, bạn cùng top 2,2%, bậc 1,5%.

**Có lý một phần, 1 thế giới.** Giám khảo bị ép "có lý" với điểm EASE, vị trí vòng 1, luật, SVD. Jaccard và bạn cùng top để tự do (lý do ở mục 7).
- Nửa B so với 2 giám khảo: MRR −0,0024 [−0,0039; −0,0010] (**trong ngưỡng**), H@1 −0,0046 [−0,0068; −0,0024], H@10 **+0,0033** [+0,0010; +0,0057]. Ở nửa A là −0,0030, đúng mép ngưỡng.
- So với bản gọn tự do 1 thế giới: nửa A −0,0009 [−0,0020; +0,0002] (chưa chắc), nửa B 0,4564 so với 0,4574.
- So với BGF trên nửa B: hơn cả 3 (MRR +0,027, H@1 +0,038, H@10 +0,005).
- Giám khảo dựa vào: điểm EASE 37,7%, luật 18,3%, vị trí vòng 1 14,4%, Jaccard 12,7%, SVD 7,6%, bạn cùng top 6,1%, bậc 3,1%. Jaccard nặng gần gấp đôi bản tự do (7,4%), hợp với vai "phanh" ở mục 7.

**Có lý một phần, 4 thế giới** (nửa A, 1727 cây, học giám khảo 3904 s ≈ 65 phút, máy gần hết RAM nên có thể bị chậm):
- So với 2 giám khảo 4 thế giới: **−0,0034** [−0,0049; −0,0019], quá ngưỡng 0,003 → **không chọn, không chấm nửa B** (chọn trên nửa A, đúng luật).
- So với bản gọn tự do 4 thế giới: −0,0011 [−0,0022; +0,0001] (chưa chắc), H@10 −0,0031 [−0,0050; −0,0012].
- So với nhẹ GPU + luật: MRR −0,0005 [−0,0023; +0,0013] (ngang), H@1 +0,0023 (chưa chắc), H@10 −0,0063 [−0,0090; −0,0034].
- So với bản có lý một phần 1 thế giới: +0,0064. Thêm thế giới vẫn có ích, nhưng ép có lý làm số cây tăng gấp 3 (541 → 1727) nên học lâu gấp 2,5 lần.

### Chi phí DisGeNET (CPU, không GPU)

| | Tính cột bằng chứng | Học giám khảo | Tổng |
|---|---|---|---|
| Gọn 1 thế giới | ~17 phút (1 thế giới tập luyện ~5,6 phút + valid ~11 phút) | 809 s ≈ 13 phút | **~30 phút** |
| Gọn 4 thế giới | ~33 phút | 1566 s ≈ 26 phút | **~1 giờ** |
| Cũ: không GPU 2 giám khảo, 4 thế giới | ~33 phút | 6815 s (*) + chấm chéo 3 phần | ~2 giờ |
| Đang khuyên dùng: nhẹ GPU + luật | 2 hồ sơ ≈ 3,5 giờ **GPU** + cột | 2 giám khảo + chấm chéo | trên 3,5 giờ, **cần GPU** |

(*) chạy song song việc khác. Thời gian tính cột từng thế giới: EASE vòng 1 31–44 s, cột cơ bản 27–52 s, Jaccard 88–139 s, luật 62–158 s, SVD 57–167 s, bạn cùng top 17–49 s; cột "EASE thêm" (52–62 s) hiện vẫn được tính rồi bỏ, có thể bỏ hẳn để tiết kiệm thêm ~1 phút mỗi thế giới.

## 6. STITCH: bản gọn 21 cột, 1 và 10 thế giới, chấm nửa B một lần

| Bản (MRR / H@1 / H@10) | nửa A (chọn) | **nửa B** (chấm 1 lần) |
|---|---|---|
| **Gọn 21 cột, 1 giám khảo, 1 thế giới** | 0,7136 / 0,6683 / 0,8054 | 0,6995 / 0,6525 / 0,7914 |
| Gọn 21 cột, 1 giám khảo, 10 thế giới | 0,7169 / 0,6707 / 0,8083 | 0,7058 / 0,6592 / 0,7937 |
| **Gọn 21 cột, 1 giám khảo CÓ LÝ, chỉ dạng z, 10 thế giới** (mục 7) | **0,7235 / 0,6798 / 0,8117** | **0,7147 / 0,6711 / 0,7991** |
| Tham khảo: không GPU 2 giám khảo, 1 thế giới | 0,7100 / 0,6611 / 0,8017 | 0,7019 / 0,6546 / 0,7894 |
| Tham khảo: nhẹ GPU (đang khuyên dùng) | 0,7180 / 0,6687 / 0,8117 | 0,7060 / 0,6544 / 0,8071 |
| Tham khảo: bản chính 10 thế giới (có GPU) | 0,7261 / 0,6796 / 0,8187 | 0,7181 / 0,6704 / 0,8108 |
| BGF (số test bài báo) | | 0,702 / 0,657 / 0,795 |

- 1 thế giới: bản gọn ngang bản 2 giám khảo (nửa B −0,0024 [−0,0056; +0,0009], trong ngưỡng), nhưng **cả hai đều dưới BGF** trên nửa B.
- 10 thế giới (không GPU, giám khảo học 3027 s khi máy đang bận việc khác): hơn BGF ở MRR (+0,004) và H@1 (+0,002) nhưng **thiếu H@10 0,0013** → chưa qua ngưỡng "hơn cả 3".
  So với nhẹ GPU trên nửa B: MRR ngang (−0,0003 [−0,0047; +0,0043]), H@1 +0,0048 (chưa chắc), H@10 **−0,0134** [−0,0190; −0,0078] (chắc chắn thua).
- Để ý: trên nửa B, ngay bản nhẹ GPU cũng dưới BGF ở H@1 (0,6544 < 0,657). Trên STITCH, chỉ bản chính 10 thế giới có GPU là hơn BGF rõ ràng.
- Kết luận STITCH (trước khi có mục 7): công thức gọn (1 giám khảo, 21 cột) **không làm hại** STITCH, nhưng bỏ GPU thì STITCH chỉ còn ngang BGF.
- **Sau mục 7: giám khảo có lý, chỉ dạng z, 10 thế giới, không GPU hơn BGF cả 3 trên nửa B** (MRR +0,013, H@1 +0,014, H@10 +0,004).
  - Ở nửa A nó hơn bản gọn 21 cột +0,0067 [+0,0021; +0,0114] và hơn bản nhẹ GPU +0,0055 [+0,0012; +0,0100]; được chọn ở nửa A rồi mới chấm nửa B.
  - Nửa B so với nhẹ GPU: MRR **+0,0087** [+0,0043; +0,0129], H@1 **+0,0166** [+0,0099; +0,0235], H@10 −0,0080 [−0,0136; −0,0026].
  - Nửa B so với bản chính có GPU: MRR −0,0034 [−0,0086; +0,0014] (chưa chắc), H@1 +0,0006 (ngang), H@10 **−0,0117** [−0,0175; −0,0060].
  - Học giám khảo 1248 s (~21 phút) khi máy chạy song song việc khác; cột STITCH ~25 s mỗi thế giới.
  - Giám khảo dựa vào: vị trí vòng 1 44,4%, điểm EASE 33,8%, luật 9,5%, SVD 5,2%, Jaccard 5,1%, bậc 1,9%, **bạn cùng top 0,0%** (không dùng tới).

## 7. Giám khảo không ép có "có lý" không?

**Cách đo** (chế độ `ly` của `gon.py`, chỉ nửa A): lấy 2000 câu hỏi. Với mỗi câu, chọn ngẫu nhiên một ứng viên trong top 20 của giám khảo. Đẩy **cả một nhóm** bằng chứng của nó mạnh lên một chút (mỗi cột thêm 1/4 độ lệch chuẩn theo chiều "tốt hơn"; điểm tăng thì thứ hạng cũng tốt lên). Giữ nguyên mọi thứ khác, rồi xem ứng viên đó **tụt hạng** hay **lên hạng** trong câu.
**Tự kiểm tra:** chạy trên giám khảo đã ép có lý (STITCH) thì ra **0,0% tụt hạng** ở mọi nhóm, đúng như phải thế, nên cách đo không sai.

| Nhóm được đẩy mạnh lên | DisGeNET bản gọn: tụt / lên hạng | STITCH bản gọn: tụt / lên hạng |
|---|---|---|
| Điểm EASE | 12,8% / 65,7% | 46,4% / 20,0% |
| Jaccard (hàng xóm chung) | **55,2%** / 16,9% | 44,1% / 29,5% |
| Luật | 16,7% / 60,0% | **61,6%** / 20,8% |
| SVD (giống đáp án) | 14,3% / 62,6% | 19,0% / 64,9% |
| Bạn cùng top | **43,5%** / 17,3% | **52,5%** / 18,4% |
| Tất cả các lần đẩy | 28,5% / 44,5% | 44,7% / 30,7% |

Đọc bảng: giám khảo tự do **không** hành xử kiểu "thêm bằng chứng thì lên hạng" một cách chắc chắn. Ví dụ trên DisGeNET, cứ đẩy Jaccard lên thì hơn nửa số lần ứng viên lại tụt hạng.
Lưu ý công bằng: đẩy một nhóm mà giữ nguyên các nhóm hay đi cùng (Jaccard, SVD, bạn cùng top thường tăng giảm cùng nhau) tạo ra những tổ hợp giám khảo chưa từng gặp khi học. Một phần con số trên là "đoán bừa ngoài vùng đã học", không hẳn là quy luật giám khảo học được.

**Thử ép có lý theo nhiều cách** (21 cột, 1 thế giới, nửa A):

| Giám khảo | DisGeNET | STITCH |
|---|---|---|
| Tự do, mỗi bằng chứng 2 dạng (bản gọn) | 0,4526 | 0,7136 |
| Tự do, chỉ dạng "so trong câu" (z) | 0,4456 (**−0,0070**) | **0,7159** (+0,0023) |
| Tự do, chỉ số thô | — | 0,7108 (−0,0028) |
| Ép có lý, 2 dạng | 0,4399 (đo trên 27 cột, **−0,0126**) | 0,7095 (−0,0040) |
| Ép có lý, chỉ số thô | 0,4385 (**−0,0141**) | 0,7084 (−0,0052) |
| Ép có lý, chỉ dạng z | 0,4352 (**−0,0174**) | **0,7154** (+0,0019) |
| **Ép có lý trừ Jaccard + bạn cùng top** (2 nhóm này để tự do) | **0,4517** (−0,0009 [−0,0020; +0,0002], **chưa chắc mất**) | — |

- STITCH: chỉ dùng dạng z là đủ (thậm chí nhỉnh hơn), và ép có lý trên dạng z **không mất gì** ở 1 thế giới. Với 10 thế giới, giám khảo có lý dạng z còn **hơn rõ** bản tự do (+0,0067, mục 6) và hơn BGF cả 3 trên nửa B. Đo lại "có lý" trên chính giám khảo này: **0,0% tụt hạng** ở mọi nhóm (trung bình lên 2,2 hạng).
- DisGeNET: ép **mọi** nhóm theo dạng nào cũng mất 0,014–0,017, nhưng **ép mọi nhóm trừ Jaccard và bạn cùng top thì gần như không mất** (−0,0009, chưa chắc). Nghĩa là: với điểm EASE, vị trí vòng 1, luật, SVD, giám khảo có thể "có lý" miễn phí; toàn bộ cái giá nằm ở 2 nhóm "hàng xóm chung" và "giống top 5", nơi DisGeNET cần quan hệ không thẳng (chưa rõ vì sao; đây cũng chính là 2 nhóm phép đo ở trên thấy "tụt hạng" nhiều nhất). Đo lại "có lý" trên giám khảo có lý một phần này: điểm EASE, luật, SVD **0,0% tụt hạng** (lên hạng ~80%); hai nhóm để tự do thì Jaccard tụt hạng 68,1%, bạn cùng top 45,2%. Giám khảo dùng Jaccard như một "phanh": nếu riêng hàng xóm chung cao bất thường trong khi các bằng chứng khác (SVD, EASE) không cao theo, nó nghi ngờ ứng viên. Đây là cách đọc có thể, chưa kiểm chứng.
Giả thuyết "mất vì mỗi bằng chứng có 2 dạng" **sai** với DisGeNET. Riêng việc bỏ số thô (chỉ giữ z) đã mất 0,0070: trên DisGeNET, độ mạnh tuyệt đối của bằng chứng có ích. Có lẽ vì các bệnh khác nhau rất nhiều (bệnh có 1 gen đã biết, bệnh có hàng nghìn), còn STITCH đồng đều hơn.

## 8. Chưa làm và rủi ro

- Test đã chấm một lần cho hai bản khuyên dùng (mục 9); các bản khác chỉ có nửa B.
- **Một seed.** Mỗi bản chỉ học 1 lần. Chênh lệch dưới ~0,002 có thể đổi chiều nếu học lại.
- **Chọn sau khi nhìn.** Để tự do Jaccard + bạn cùng top (DisGeNET) và chỉ dùng dạng z (STITCH) là chọn sau khi xem kết quả nửa A. Đúng luật (chọn trên nửa A) và nửa B đã xác nhận, nhưng vẫn là lựa chọn sau khi nhìn.
- **Sát mép ngưỡng.** DisGeNET gọn tự do 4 thế giới thua 2 giám khảo −0,00296 trên nửa B. Có lý một phần 1 thế giới thua −0,0030 trên nửa A (nửa B −0,0024).
- **Phép đo "có lý" đẩy một nhóm mà giữ nguyên các nhóm khác**, nên tạo ra tổ hợp ngoài vùng đã học. Tỉ lệ "tụt hạng" của giám khảo tự do có thể bị phóng đại. Con số 0% của giám khảo bị ép thì chắc chắn, vì do cấu trúc mô hình bảo đảm.
- **Ép có lý chỉ bảo đảm cho các nhóm bị ép.** Ở DisGeNET, tăng Jaccard hoặc bạn cùng top vẫn có thể làm tụt hạng.
- **Cột "EASE thêm" vẫn được tính rồi bỏ.** Dọn code sẽ tiết kiệm ~1 phút mỗi thế giới. Chưa làm để khỏi đụng code đang chạy.
- **Thời gian đo khi máy bận.** Một số lượt chạy song song việc khác, nên số giây có thể bị đội lên.

## 9. Chấm test một lần (bạn cho phép sáng 23/11)

Chạy `gon.py test` với `PHAN=test`. Trước khi chấm, code kiểm tra giám khảo nạp lại ra đúng điểm valid đã báo. STITCH phải tính cột test trước (~1 phút). Mỗi đồ thị chấm mất ~1–3 phút.

| Bản (test, MRR / H@1 / H@10) | DisGeNET | STITCH |
|---|---|---|
| **Gọn có lý** (DisGeNET: một phần, 1 thế giới; STITCH: hoàn toàn, 10 thế giới) | **0,4495 / 0,4050 / 0,5335** | **0,7121 / 0,6690 / 0,7983** |
| BGF (bài báo) | 0,429 / 0,377 / 0,529 | 0,702 / 0,657 / 0,795 |
| Hơn BGF | +0,021 / +0,028 / +0,005 | +0,010 / +0,012 / +0,003 |
| Không GPU 2 giám khảo, 1 thế giới | 0,4522 / 0,4103 / 0,5298 | — |
| Nhẹ GPU (+ luật ở DisGeNET) | 0,4573 / 0,4121 / 0,5392 | 0,7056 / 0,6566 / 0,8016 |
| Bản chính 10 thế giới có GPU | 0,4709 / 0,4294 / 0,5478 | 0,7149 / 0,6681 / 0,8048 |
| Bản trộn (điểm cao nhất từng đo, không phải bản chính) | 0,4738 / 0,4330 / 0,5491 | — |

Chênh lệch của bản gọn có lý (test, khoảng tin cậy 95%):
- DisGeNET so với 2 giám khảo: MRR −0,0027 [−0,0043; −0,0011], H@1 −0,0054, H@10 **+0,0037** [+0,0013; +0,0063].
- DisGeNET so với nhẹ GPU + luật: MRR −0,0078 [−0,0096; −0,0060], H@10 −0,0057.
- DisGeNET so với bản chính: MRR **−0,0214** [−0,0232; −0,0194], H@1 −0,0244, H@10 −0,0143.
- DisGeNET so với bản trộn: MRR **−0,0243** [−0,0260; −0,0225], H@1 −0,0280, H@10 −0,0156.
- STITCH so với nhẹ GPU: MRR **+0,0065** [+0,0020; +0,0107], H@1 **+0,0123**, H@10 −0,0032 [−0,0093; +0,0022] (ngang).
- STITCH so với bản chính: MRR −0,0028 [−0,0075; +0,0022] (ngang), H@1 +0,0009 (ngang), H@10 −0,0065 [−0,0128; −0,0004].

Đọc: STITCH bản gọn có lý **ngang bản chính có GPU** về MRR và H@1, chỉ kém nhẹ H@10. DisGeNET bản gọn kém bản điểm cao nhất ~0,02 MRR: đó là cái giá của việc bỏ GPU và chỉ dùng 1 thế giới. Dự đoán trước ("STITCH có thể thua H@10") đã sai: H@10 test chỉ thấp hơn nửa B 0,0008.

## 10. Chiều 23/11: DisGeNET 10 thế giới và thử cứu nút ít cạnh (nửa A)

**Gọn có lý một phần, 10 thế giới** (1533 cây, học 5051 s ≈ 84 phút; cột thế giới 4–9 dùng lại từ bản không GPU 10 thế giới, chỉ tính thêm bạn cùng top ~17 s mỗi thế giới):

| Số thế giới | Nửa A MRR / H@1 / H@10 | So 2 giám khảo cùng số thế giới | So bản chính có GPU (0,4705) |
|---|---|---|---|
| 1 | 0,4517 / 0,4089 / 0,5316 | −0,0030 | −0,0188 |
| 4 | 0,4581 / 0,4167 / 0,5333 | −0,0034 | −0,0124 |
| 10 | **0,4609 / 0,4205 / 0,5363** | **−0,0054** [−0,0068; −0,0039] | **−0,0097** [−0,0114; −0,0079] |

- Thêm thế giới có ích (1 → 10: +0,0092) và thu hẹp khoảng cách với bản chính một nửa (−0,019 → −0,010). Hơn bản nhẹ GPU + luật +0,0023 [+0,0005; +0,0041] mà không cần GPU.
- Nhưng trượt ngưỡng so với 2 giám khảo 10 thế giới (−0,0054 > 0,003) → **không chọn, không chấm nửa B**. Khoảng cách với 2 giám khảo lớn dần khi thêm thế giới: công thức 1 giám khảo + ép có lý hưởng lợi từ thế giới ít hơn.
- Cùng 10 thế giới: bản chính có GPU hơn bản không GPU 2 giám khảo ~0,004, bản này kém thêm ~0,005 nữa (1 giám khảo + ép có lý).

**Thử cứu nút ít cạnh** (`it_canh.py`, nửa A):
- Ý 4, tỉ lệ EASE riêng từng nhóm số cạnh: +0,0003 [−0,0002; +0,0009] (cả 1 và 10 thế giới) → không đáng.
- Ý 1, độ phổ biến riêng cho nút ít cạnh (cộng cho câu hỏi ≤ 2–5 cạnh): +0,0003–0,0004; nhóm 0–5 cạnh chỉ +0,002–0,004 MRR → không đáng.
- Đề luyện đã có tỉ lệ nút ít cạnh giống valid/test (0 cạnh 4–5%, 6–20 cạnh ~18%) → ý 2 không hứa hẹn; ý 3 (trọng số) không thử vì giám khảo đã thấy số cạnh và hai ý rẻ đều không nhúc nhích.
- **Nút thắt thật ở vòng 1:** đáp án lọt top 500 của EASE chỉ 39% (0 cạnh), 63% (1–2), 72% (3–5), so với 82% (21–100). Giám khảo không cứu được đáp án không có trong 500. Mở rộng vòng 1 đã thử ngày 20/11 (500 → 1000) và ước chỉ +0,0007. Kết luận: nút ít cạnh yếu vì **thiếu thông tin**, không phải vì giám khảo thiết kế sai; chỉ dùng đồ thị thì khó cứu thêm.

### 10.1 Chấm bản có lý một phần 10 thế giới (người dùng đồng ý "chấm đi", nới ngưỡng, 2026-11-23)
- Nửa B: 0,4653 / 0,4247 / 0,5401. So với 2 giám khảo 10 thế giới −0,0059, so với nhẹ GPU + luật +0,0020, so với bản chính −0,0106.
- **TEST 1 lần: 0,4604 / 0,4194 / 0,5366**, hơn BGF cả 3. So với bản có lý 1 thế giới (0,4495) +0,0109; so với nhẹ GPU + luật +0,0031 (H@10 −0,0026); so với không GPU 2 giám khảo 10 thế giới (0,4669) −0,0065; so với bản chính −0,0105.
- Log: `gon_ly10_B.log`, `gon_ly10_test.log`. Chi phí học ~5051 s nửa giám khảo trên 10 thế giới (cộng đặc trưng 10 thế giới).

### 10.2 Thử cải thiện bản gọn có lý (2026-11-23, 1 thế giới, nửa A, gốc 0,4517; code `gon.py` chế độ hoc/seed/gk2)
| Ý | Nửa A MRR | Chênh |
|---|---|---|
| 1. Cột "ngoại lệ" (điểm EASE, luật, SVD chia 1 + log bậc ứng viên), có lý | 0,4521 | +0,0004 |
| 4. Thêm lại đếm đường + EASE thêm (có lý) | 0,4512 | −0,0005 |
| 3. Trung bình 3 seed | 0,4529 | +0,0012 [+0,0004, +0,0021] |
| 2. Giám khảo 2 có lý (+ điểm giám khảo 1 oof) | 0,4494 | −0,0023 [−0,0034, −0,0013] |

Chỉ ý 3 giúp, và nhỏ. Ý 2 tụt: có thể do điểm giám khảo 1 trên đề luyện (oof, học trên 2/3) lệch phân bố với điểm trên valid (học trên cả đề) — chưa kiểm chứng. Chưa chạy 10 thế giới, chưa chấm nửa B.
