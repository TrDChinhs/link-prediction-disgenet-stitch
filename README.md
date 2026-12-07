# Dự đoán liên kết trên DisGeNET và STITCH, so với BGF

Cập nhật 04/12/2026.

**Bài toán.** Cho một nút hỏi, xếp hạng mọi nút ứng viên để tìm cạnh còn thiếu.
- DisGeNET: bệnh ↔ gen (train 91.574, valid 26.164, test 13.082 cạnh).
- STITCH: gen ↔ hóa chất (train 16.151, valid 4.615, test 2.308 cạnh).

Mỗi cạnh test được hỏi theo cả 2 chiều. Đáp án đúng khác đã biết bị loại trước khi xếp hạng. Khi hòa điểm thì lấy hạng trung bình. Chỉ số: MRR, H@1, H@10.

**Ràng buộc.** Chỉ dùng cạnh train của chính đồ thị: không dùng tên, văn bản hay dữ liệu ngoài. BGF dùng thêm 15.418 cạnh ngoài trên DisGeNET và tính hòa kiểu `min`, cách này có lợi cho BGF.

## Kết quả test (MRR / H@1 / H@10)

| Bộ | Bản | MRR | H@1 | H@10 | Chi phí học |
|---|---|---|---|---|---|
| DisGeNET | BGF (bài báo) | 0.429 | 0.377 | 0.529 | |
| DisGeNET | **Bản chính:** 10 thế giới + Jaccard + luật | **0.4709** | **0.4294** | **0.5478** | 11 hồ sơ ≈ 19 h GPU + ≈ 10 h CPU |
| DisGeNET | Bản nhẹ: 1 thế giới + bạn cùng top + luật | 0.4573 | 0.4121 | 0.5392 | 2 hồ sơ ≈ 3,5 h GPU |
| DisGeNET | Không GPU, 10 thế giới | 0.4669 | 0.4264 | 0.5426 | ≈ 10 h CPU |
| DisGeNET | Không GPU, 4 thế giới | 0.4607 | 0.4176 | 0.5403 | ≈ 2 h CPU |
| STITCH | BGF (bài báo) | 0.702 | 0.657 | 0.795 | |
| STITCH | **Bản chính:** 10 thế giới | **0.7149** | **0.6681** | **0.8048** | 11 hồ sơ ≈ 9 h CPU + ≈ 1,7 h CPU |

Bậc thang đầy đủ, chi phí và cách so cho công bằng: [so_sanh_bgf.md](so_sanh_bgf.md).

Quy tắc chọn bản: chọn trên nửa A của valid, chấm nửa B một lần, chấm test một lần cho bản đã chốt.

## Cách làm, nói gọn

1. **Vòng 1:** hồ sơ ComplEx 256 chiều học cùng phiếu bầu theo độ giống. Mỗi câu hỏi lấy ra 500 ứng viên.
2. **Cột đặc trưng** cho từng ứng viên: 16 cột cơ bản (điểm, đếm đường đi, độ giống với đáp án đã biết, bậc…), 4 cột Jaccard, 4 cột luật kết hợp.
3. **"Thế giới luyện tập":** giấu 10% cạnh train (mỗi thế giới giấu một phần khác nhau), rồi học lại hồ sơ và tính cột như thật. Các cạnh bị giấu trở thành đề luyện cho giám khảo.
4. **Giám khảo 1 và 2:** cây xếp hạng LightGBM (LambdaRank). Giám khảo 2 dùng thêm cột "bạn cùng top", tức độ giống với top 5 của giám khảo 1.

## Chạy bản chính bằng một lệnh

Chạy trong thư mục này. Thêm chữ `STITCH` vào cuối lệnh để chạy bộ STITCH, mặc định là DisGeNET.

```bash
python chay_ban_chinh.py              # xem bước nào xong, bước nào thiếu
python chay_ban_chinh.py chay         # chạy các bước còn thiếu; bị ngắt thì chạy lại, nó làm tiếp
python chay_ban_chinh.py kiem         # tính lại test từ giám khảo đã lưu, phải ra đúng hạng đã chấm
python chay_ban_chinh.py chay 4       # cùng công thức nhưng chỉ 4 thế giới (file riêng, không ghi đè)
python chay_ban_chinh.py B            # chấm nửa B, chỉ 1 lần
python chay_ban_chinh.py test         # chấm test, chỉ 1 lần
python chay_ban_chinh.py kiem STITCH
```

Script chỉ gọi lại các script trong `DisGeNET/thu_nghiem/` theo đúng thứ tự, nên điểm giữ nguyên. Chế độ `kiem` đã kiểm tra ra đúng hạng test của cả hai bộ (04/12/2026).

**Hồ sơ:**
- DisGeNET cần GPU, nên học trên Kaggle bằng `../colab/kaggle_gon.ipynb`, `kaggle_giau456.ipynb`, `kaggle_giau789.ipynb`, rồi đặt file vào `DisGeNET/ket_qua_gon/`.
- STITCH thì script tự học trên CPU.

Bản không GPU chạy bằng `DisGeNET/thu_nghiem/khong_gpu.py`; xem đầu file đó để biết các bước.

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `Code/` | Phần dùng chung: đọc dữ liệu, hồ sơ (`ho_so.py`, `hoc_chung.py`), chấm điểm (`truy_vet.py`), mốc sàn (`dem_duong.py`) |
| `DisGeNET/thu_nghiem/` | Các bước của bản chính và các thử nghiệm đã làm. Mỗi file có ghi chú cách chạy ở đầu |
| `DisGeNET/ket_qua/`, `STITCH/ket_qua/` | Cột, giám khảo, hạng, log (`dem_loc.txt`) |
| `*/ket_qua_gon/` | Hồ sơ của thế giới thật và 10 thế giới luyện tập |
| `Test/` | Đồ thị đồ chơi để thử quy trình |
| `../colab/` | Notebook Kaggle/Colab (hồ sơ, chạy lại BGF) |

Trọng số và kết quả trung gian (hàng chục GB) không nằm trong kho. File mô hình cây (`*/ket_qua/*.txt`) có trong kho.

**Dữ liệu** (`DisGeNET/data/`, `STITCH/data/`, `UMLS/data/`) không nằm trong kho: lấy từ kho của BGF (BioGraphFusion) và đặt đúng các thư mục này.

## Còn chờ

- Chạy lại BGF trên Kaggle: xong (DisGeNET 2 seed: test 0,3887 và 0,3940, đều dưới 0,429 của bài báo; STITCH 0,6935). Chi tiết ở [so_sanh_bgf.md](so_sanh_bgf.md).
- BGF DisGeNET chỉ dùng đồ thị (bỏ cạnh ngoài): chưa chạy.

## Đã đo: cần bao nhiêu thế giới (05/12/2026)

Cùng công thức bản chính (luật + Jaccard), nửa A valid, MRR / H@1 / H@10:

| Số thế giới | MRR | H@1 | H@10 |
|---|---|---|---|
| 4 | 0.4651 | 0.4224 | 0.5448 |
| 7 | 0.4687 | 0.4273 | 0.5462 |
| 10 | 0.4705 | 0.4285 | 0.5478 |

Tăng chậm dần (+0.0036 rồi +0.0018). Giữ 10 thế giới làm bản chính; bản 4 và 7 không chấm nửa B / test.
