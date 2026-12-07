# Báo cáo chạy qua đêm, 2026-11-02 (02:03 đến 06:00)

## Cập nhật: đã chấm test một lần (2026-11-02, sáng)

**Bạn đã chốt bản này làm bản chính của đồ án (2026-11-02).** Bản "Our" cũ (0,3880 / 0,3341 / 0,4919) vẫn còn trên đĩa, không xóa.

Bản gọn một giám khảo, `cat100 la63 ca`, mu 0,2, 26.164 câu hỏi. Giám khảo không học lại, cấu hình giữ nguyên như đã chọn trên nửa A.

| | MRR | H@1 | H@10 |
|---|---|---|---|
| **Bản mới (test)** | **0,4414** | **0,3947** | **0,5289** |
| BGF (test, số trong bài báo) | 0,429 | 0,377 | 0,529 |
| Vòng 1 (test) | 0,3412 | 0,2750 | 0,4704 |

- So với vòng 1: +0,1002, khoảng tin cậy [+0,0966; +0,1037].
- Hơn BGF ở MRR (+0,012) và H@1 (+0,018), hòa ở H@10 (0,5289 so với 0,529).
- Chưa có khoảng tin cậy so với BGF, vì không có hạng từng câu của BGF.
- BGF tính hạng hòa theo `method='min'`, có lợi cho họ. Bản này tính hòa bằng hạng trung bình, chặt hơn.
- Code chấm: `thu_nghiem/dem_test.py`, hạng từng câu: `ket_qua/dem_test_hang.npy`. Script từ chối chấm lại.

Phần dưới là báo cáo viết trước khi chấm test, giữ nguyên.

## Kết luận

Trên nửa B của valid, bản gọn mới đạt **MRR 0,4489 / H@1 0,4032 / H@10 0,5327**. Bản gọn cũ đạt 0,3806, bản đầy đủ cũ đạt 0,3965.

**Chưa chấm test, nên chưa thể nói đã thắng BGF.** BGF trên test là 0,429 / 0,377 / 0,529. Trước đây điểm test thấp hơn nửa B khoảng 0,01. Nếu vẫn lệch như vậy, bản mới có thể hơn BGF ở MRR và H@1, còn H@10 thì khoảng ngang bằng hoặc thua nhẹ. Đây chỉ là ước đoán.

## Bảng số (valid, chưa đụng test)

Hàng ở DisGeNET ghi nửa B, trừ khi có ghi khác.

| Bản | MRR | H@1 | H@10 | Dung lượng |
|---|---|---|---|---|
| Vòng 1 mới (hồ sơ 256 + phiếu theo độ giống) | 0,3493 | 0,2830 | 0,4767 | 67 MB |
| Bản gọn cũ | 0,3806 | 0,3264 | 0,4821 | khoảng 75 MB |
| Bản đầy đủ cũ | 0,3965 | | | hơn 1 GB |
| **Mới, một giám khảo, 500 ứng viên** | **0,4489** | **0,4032** | **0,5327** | **khoảng 72 MB** |
| Mới, hai tầng, 9 cột | 0,4476 | 0,4024 | 0,5334 | khoảng 91 MB |
| Mới, hai tầng, 37 cột (6 hồ sơ thêm) | 0,4523 | 0,4071 | 0,5366 | hơn 1 GB |

So với vòng 1, bản một giám khảo tăng +0,0997, khoảng tin cậy [+0,0959; +0,1030].

Bản 37 cột chỉ hơn bản gọn +0,0034 mà nặng hơn nhiều, nên mình đề xuất dùng **bản gọn một giám khảo**.

**STITCH (nửa B):** bản mới đạt 0,7023 / 0,6516 / 0,8032, vòng 1 đạt 0,7018 (+0,0005 [−0,0013; +0,0024], tức hòa). BGF trên test là 0,702 / 0,657 / 0,795. Vậy phương pháp không làm hỏng STITCH, nhưng cũng không tăng điểm ở đó.

## Ba ý tưởng tạo ra mức tăng

Ví dụ chung: gợi ý câu lạc bộ cho bạn X.

1. **Nhìn từ hai phía** (cột mới, quan trọng nhất).
   - Phía cũ: câu lạc bộ này có giống câu lạc bộ X đang tham gia không.
   - Phía mới: trong câu lạc bộ này có ai rất giống X không.
   - Chỉ riêng hai cột phía mới đưa nửa A từ 0,4117 lên 0,4329 (+0,0213).
   - Với bản cuối, bỏ cột phía mới giảm 0,0143, bỏ phía cũ giảm 0,0199. Các nhóm cột khác gần như không ảnh hưởng (mục dưới).

2. **Sơ tuyển rộng, một giám khảo xem kỹ.** Như tuyển dụng, vòng hồ sơ giữ 500 người thay vì 100, rồi giám khảo đọc kỹ cả 500. Trước đây vòng 1 loại mất người giỏi, giám khảo không còn cơ hội cứu. Trong thử nghiệm này, một giám khảo trên 500 ứng viên ngang bản hai tầng, nên bỏ được một tầng. Đáp án lọt top 100 cũng tăng từ 0,6787 lên 0,6940 (nửa B).

3. **Đưa cả điểm thô lẫn điểm so trong câu hỏi.** Giống điểm thi: 8 điểm ở lớp chấm khó khác 8 điểm ở lớp chấm dễ, nên giám khảo được xem cả điểm thô lẫn vị trí trong lớp.
   - Chỉ điểm thô: STITCH bị giảm (0,7080 so với vòng 1 0,7111).
   - Chỉ điểm chuẩn hóa: DisGeNET giảm mạnh (0,4277).
   - Dùng cả hai: một cấu hình chạy được cả hai đồ thị (DisGeNET 0,4430, STITCH 0,7125, nửa A).

## Cột nào có ích (bản một giám khảo, nửa A, đủ cột 0,4430)

| Bỏ nhóm | MRR |
|---|---|
| Giống đáp án đã biết | 0,4231 |
| Nhìn từ hai phía | 0,4287 |
| Hỏi ngược | 0,4410 |
| Bậc | 0,4428 |
| Hồ sơ, phiếu riêng | 0,4431 |
| Đếm đường | 0,4433 |
| Cos trực tiếp | 0,4444 |

Có thể rút bớt cột nữa. Mình chưa rút, vì nếu chọn thêm nữa thì sẽ chọn theo nhiễu.

## Những gì đã thử mà không đạt

- **Lọc tay 500 → 100 bằng cách cộng thêm một cột:** tốt nhất là cos max, +0,0049 Hit@100 trên nửa A, chưa qua ngưỡng +0,005.
- **Giám khảo "chỉ học phần sửa":** trên STITCH giảm mạnh (−0,0245 đến −0,0375), nên bỏ.
- **Thêm cột cos top 3 và số người giống:** không tăng (+0,0002).
- **Tìm núm theo Hit@100:** không chạy. Cây giám khảo đã vượt xa mức núm có thể đem lại, nên mình dừng hướng này. Đây là việc đã bỏ qua so với kế hoạch.
- **UMLS:** không chạy, vì chưa có hồ sơ 256 của UMLS (cần GPU).

## Độ tin cậy

- **Rò rỉ:** đã kiểm tra cột mới. Cạnh valid không nằm trong đồ thị, không ứng viên nào đã nối sẵn với nút hỏi, và phân bố cột ở hai thế giới gần nhau.
- **Dao động theo hạt ngẫu nhiên:** học lại với hai hạt khác, nửa A đạt 0,4435 và 0,4445 (hạt gốc 0,4430). Gộp 3 hạt đạt 0,4455, chưa chấm nửa B.
- **Quy trình:**
  - Giám khảo chỉ học trên cạnh giấu (train), không học từ nhãn valid.
  - Cấu hình và mu chọn trên nửa A.
  - Nửa B DisGeNET đã chấm 3 bản, STITCH chấm 1 bản, mỗi bản một lần, nhưng không dùng để chọn. Việc mình đề xuất bản gọn dựa trên độ nặng, không dựa trên chênh lệch nửa B.
- **Thêm nhãn có giúp không:** với 7 cột, dùng 1/4, 1/2, toàn bộ câu giấu cho 0,4039 / 0,4067 / 0,4117. Điểm vẫn còn tăng, nên giấu thêm phần khác (cần Kaggle) có thể có ích. Mức tăng chưa đo được.

## Hạn chế

- Điểm trên test chưa có. Khoảng lệch 0,01 chỉ dựa trên hai lần trước.
- Trên STITCH, phương pháp chỉ hòa vòng 1. Chỉ có DisGeNET tăng thật.
- Với H@10, bản mới có thể vẫn thua BGF.
- File tạm mới (cột của 500 ứng viên) chiếm khoảng 5 GB trong `DisGeNET/ket_qua/`. Mình chưa xóa gì, và các file cũ không bị ghi đè.

## Việc tiếp theo mình đề xuất

1. Bạn quyết định có chấm test bản gọn một giám khảo hay không. Cần viết thêm vài dòng để `dem.py` tính cho phần test, chạy khoảng 30 phút trên CPU.
2. Nếu đạt, viết lại đề cương theo ba ý trên và dựng lại `goi_nop/`.
3. Giấu thêm vài phần khác của train trên Kaggle để giám khảo có nhiều nhãn hơn, và thử UMLS.

## Code và log

- Code mới trong `DisGeNET/thu_nghiem/`: `dem.py`, `dem2.py`, `dem_loc.py`, `dem_gk.py`, `dem_cap.py`, `dem3.py`, `dem_du.py`, `dem_mot.py`. Bản đề xuất là `dem_mot.py`, cấu hình `cat100 la63 ca`.
- Log: `DisGeNET/ket_qua/dem_loc.txt` và `STITCH/ket_qua/dem_loc.txt`.
- Giám khảo: `DisGeNET/ket_qua/dem_mot_cat100_la63_ca.txt`.
