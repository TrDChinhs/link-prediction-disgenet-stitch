# So sánh với BGF (BioGraphFusion): điểm, thời gian, bộ nhớ

Bản nháp ngày 20/11/2026, cập nhật 06/12/2026 (đã có BGF chạy lại trên STITCH, UMLS và DisGeNET). Ô có dấu ⏳ đang chờ kết quả BGF chạy lại trên Kaggle hoặc chờ đo lại khi máy rảnh.

## 1. So thế nào cho công bằng

| Điểm cần khớp | Cách làm |
|---|---|
| Cùng câu hỏi | DisGeNET: 13.082 cạnh test × 2 chiều = 26.164 câu. STITCH: 2.308 × 2 = 4.616 câu. BGF chấm đúng các cạnh này. Bản chạy lại lưu hạng của từng câu, nên sẽ đối chiếu được từng câu và tính được khoảng tin cậy "mình − BGF". |
| Cách tính khi hòa điểm | BGF dùng `min`: đáp án hòa với nhiều nút khác được xếp lên đầu nhóm hòa, có lợi cho BGF. Mình dùng hạng trung bình trong nhóm hòa. Bản chạy lại in cả hai cách. |
| Dữ liệu được dùng | Mình chỉ dùng cạnh train của chính đồ thị. Trên DisGeNET, BGF dùng thêm 15.418 cạnh ngoài (13.981 hóa chất–gen, 1.437 bệnh–thuốc). Trên STITCH, bản gốc chỉ giữ 2 cạnh ngoài, coi như không có. |
| Phần cứng | Bài báo dùng RTX 3090. BGF chạy lại trên Kaggle T4, cùng loại GPU mình dùng để học hồ sơ. Phần CPU của mình chạy trên laptop i5-12500H (16 luồng), RAM 15,6 GB. |
| Số lần chạy | Bài báo lấy trung bình 5 seed. Bản chạy lại dùng 1 seed vì giới hạn GPU của Kaggle. |

## 2. Bậc thang điểm trên test (MRR / H@1 / H@10)

### DisGeNET

| Mốc | MRR | H@1 | H@10 | Cần học những gì |
|---|---|---|---|---|
| Xếp theo độ phổ biến (POP) | 0,0209 | 0,0067 | 0,0427 | không học |
| Đếm đường đi 3 bước | 0,1090 | 0,0758 | 0,1648 | không học |
| Đi ngẫu nhiên 3 bước | 0,1777 | 0,1150 | 0,2945 | không học |
| Không GPU: EASE + SVD thay hồ sơ, + luật + 2 giám khảo | 0,4522 | 0,4103 | 0,5298 | 0 hồ sơ, ≈ 40 phút CPU; chọn bản có cột SVD ở nửa A (0,4547 so với 0,4518) |
| Không GPU, 4 thế giới luyện tập | 0,4607 | 0,4176 | 0,5403 | 0 hồ sơ, ≈ 2 giờ CPU; thắng bản 1 thế giới ở nửa A (0,4615 so với 0,4547) |
| Không GPU, 10 thế giới luyện tập | 0,4669 | 0,4264 | 0,5426 | 0 hồ sơ, ≈ 10 giờ CPU; thắng bản 4 thế giới ở nửa A (0,4663 so với 0,4615); ngang bản 10 thế giới + Jaccard ở nửa A (0,4663 so với 0,4665) và nửa B (0,4712 so với 0,4717) |
| Vòng 1: hồ sơ 256 + phiếu bầu theo độ giống | 0,3412 | 0,2750 | 0,4704 | 1 hồ sơ |
| + giám khảo 1 (1 thế giới luyện tập) | 0,4414 | 0,3947 | 0,5289 | 2 hồ sơ + 1 giám khảo |
| + "bạn cùng top" (giám khảo 2) | 0,4515 | 0,4052 | 0,5360 | 2 hồ sơ + 2 giám khảo |
| + 4 cột luật (bản nhẹ khuyên dùng) | 0,4573 | 0,4121 | 0,5392 | như trên + vài phút CPU; thắng ở nửa A (0,4586 so với 0,4523); bản 4 thế giới và 2 dòng 10 thế giới đầu tiên dưới đây chưa có cột luật |
| 4 thế giới luyện tập | 0,4585 | 0,4134 | 0,5409 | 5 hồ sơ + 2 giám khảo |
| 10 thế giới | 0,4635 | 0,4208 | 0,5425 | 11 hồ sơ + 2 giám khảo |
| 10 thế giới + Jaccard (bản chính 20–21/11) | 0,4662 | 0,4241 | 0,5441 | như trên + 4 cột Jaccard; thắng ở nửa A (0,4665 so với 0,4646) |
| **10 thế giới + Jaccard + luật (bản chính từ 21/11)** | **0,4709** | **0,4294** | **0,5478** | như trên + 4 cột luật (≈ 6 giờ CPU thêm, dùng lại 11 hồ sơ); thắng bản 10 thế giới + Jaccard ở nửa A (0,4705 so với 0,4665) và nửa B (0,4760 so với 0,4717); test +0,0047 [+0,0033; +0,0061] |
| Trộn bản chính + bản không GPU 10 thế giới (60/40, `tron2.py`) | 0,4738 | 0,4330 | 0,5491 | cả hai bản: 11 hồ sơ (≈ 19 giờ GPU) + ≈ 20 giờ CPU, đoán chậm gấp đôi; tỉ lệ chọn ở nửa A (0,4742 so với 0,4705), nửa B 0,4792 so với 0,4760; test so với bản chính: MRR +0,0029 [+0,0019; +0,0039], H@1 +0,0036 [+0,0020; +0,0052], H@10 +0,0013 [−0,0004; +0,0029] |
| BGF, bài báo (5 seed, hòa = min) | 0,429 | 0,377 | 0,529 | GNN 6 tầng + cạnh ngoài |
| BGF chạy lại, hòa = min (06/12/2026) | 0,3887 | 0,3242 | 0,5149 | Kaggle T4, 1 seed, 46 epoch (tốt nhất epoch 25, dừng vì 20 epoch không tăng), có cạnh ngoài; valid đầy đủ 0,3959 |
| BGF chạy lại, hòa = trung bình (cùng cách tính với mình) | 0,3515 | 0,2873 | 0,4779 | như trên |
| BGF chạy lại seed 42, hòa = min (07/12/2026) | 0,3940 | 0,3352 | 0,5055 | Kaggle T4, 33 epoch (tốt nhất epoch 12, dừng vì 20 epoch không tăng), valid đầy đủ 0,4016; hòa = trung bình 0,3568 / 0,2982 / 0,4685 |
| BGF chạy lại, trung bình 2 seed, hòa = min | 0,3914 | 0,3297 | 0,5102 | seed 42 hơn seed gốc +0,0053 [+0,0023; +0,0085] MRR; hòa = trung bình 0,3542 |
| BGF chỉ dùng đồ thị (bỏ cạnh ngoài) | ⏳ | ⏳ | ⏳ | đợt 2, chưa chạy |

So từng câu (`Test/so_bgf_tung_cau.py`, khớp đủ 26.164 câu), mình − BGF chạy lại (hòa = min), khoảng tin cậy 95%:

| Bản của mình | MRR | H@1 | H@10 |
|---|---|---|---|
| Bản chính (0,4709) | +0,0822 [+0,0780; +0,0865] | +0,1052 [+0,0995; +0,1103] | +0,0329 [+0,0283; +0,0374] |
| Không GPU 10 thế giới (0,4669) | +0,0782 [+0,0738; +0,0825] | +0,1022 [+0,0967; +0,1076] | +0,0277 [+0,0230; +0,0325] |
| Bản nhẹ + luật (0,4573) | +0,0686 [+0,0642; +0,0728] | +0,0879 [+0,0823; +0,0933] | +0,0243 [+0,0200; +0,0289] |
| Không GPU 1 thế giới (0,4522) | +0,0635 [+0,0590; +0,0679] | +0,0861 [+0,0809; +0,0914] | +0,0149 [+0,0102; +0,0195] |

So với BGF seed 42 (hòa = min), khớp đủ 26.164 câu:

| Bản của mình | MRR | H@1 | H@10 |
|---|---|---|---|
| Bản chính (0,4709) | +0,0769 [+0,0726; +0,0814] | +0,0943 [+0,0892; +0,0994] | +0,0423 [+0,0376; +0,0470] |
| Không GPU 10 thế giới (0,4669) | +0,0729 [+0,0685; +0,0774] | +0,0912 [+0,0861; +0,0962] | +0,0371 [+0,0324; +0,0419] |
| Bản nhẹ + luật (0,4573) | +0,0633 [+0,0588; +0,0674] | +0,0769 [+0,0719; +0,0820] | +0,0337 [+0,0292; +0,0382] |
| Không GPU 1 thế giới (0,4522) | +0,0582 [+0,0540; +0,0625] | +0,0752 [+0,0702; +0,0803] | +0,0243 [+0,0198; +0,0289] |

Bản chính so với BGF seed 42 hòa = trung bình: MRR +0,1141 [+0,1106; +0,1177].

Bản chính so với BGF hòa = trung bình: MRR +0,1194 [+0,1160; +0,1231], H@1 +0,1421 [+0,1374; +0,1470], H@10 +0,0699 [+0,0662; +0,0738].

BGF chạy lại thấp hơn bài báo nhiều (0,3887 so với 0,429). Valid dao động mạnh giữa các epoch (0,32–0,38 MRR), giống điều nhóm từng ghi về learning rate 0,003. Bài báo lấy trung bình 5 seed và có thể đã chỉnh trên test, nên mình vẫn giữ số bài báo làm mốc chính khi trình bày, và dùng số chạy lại cho phép so từng câu.

### STITCH

| Mốc | MRR | H@1 | H@10 | Cần học những gì |
|---|---|---|---|---|
| Xếp theo độ phổ biến (POP) | 0,0803 | 0,0279 | 0,1625 | không học |
| Đếm đường đi 3 bước | 0,6306 | 0,5819 | 0,7082 | không học |
| Đi ngẫu nhiên 3 bước | 0,6197 | 0,5264 | 0,7587 | không học |
| Vòng 1 | 0,7004 | 0,6493 | 0,7992 | 1 hồ sơ |
| + giám khảo 1 (1 thế giới) | 0,7017 | 0,6503 | 0,8003 | 2 hồ sơ + 1 giám khảo |
| + "bạn cùng top" | 0,7056 | 0,6566 | 0,8016 | 2 hồ sơ + 2 giám khảo |
| **10 thế giới (bản chính)** | **0,7149** | **0,6681** | **0,8048** | 11 hồ sơ + 2 giám khảo |
| BGF, bài báo (5 seed, hòa = min) | 0,702 | 0,657 | 0,795 | GNN 6 tầng |
| BGF chạy lại, hòa = min (05/12/2026) | 0,6935 | 0,6436 | 0,7870 | Kaggle T4, 1 seed, 34 epoch (tốt nhất epoch 13, dừng vì 20 epoch không tăng) |
| BGF chạy lại, hòa = trung bình (cùng cách tính với mình) | 0,6885 | 0,6386 | 0,7821 | như trên |

So từng câu (`Test/so_bgf_tung_cau.py`, khớp đủ 4.616 câu), bản chính − BGF chạy lại, khoảng tin cậy 95%:

| | MRR | H@1 | H@10 |
|---|---|---|---|
| so với BGF hòa = min | +0,0214 [+0,0157; +0,0269] | +0,0245 [+0,0160; +0,0327] | +0,0178 [+0,0110; +0,0240] |
| so với BGF hòa = trung bình | +0,0264 [+0,0208; +0,0318] | +0,0295 [+0,0219; +0,0373] | +0,0227 [+0,0162; +0,0292] |

BGF chạy lại thấp hơn số bài báo (0,6935 so với 0,702), có thể vì chỉ chạy 1 seed, còn bài báo lấy trung bình 5 seed và có dấu hiệu chỉnh tham số trên test.

Nhận xét từ các mốc sàn:
- Trên STITCH, chỉ đếm đường đi 3 bước (không học gì) đã được MRR 0,631. Các mô hình học được chỉ thêm khoảng 0,07–0,08 so với mốc này. Đồ thị này "dễ" nhờ cấu trúc cục bộ.
- Trên DisGeNET, mốc sàn tốt nhất chỉ có 0,178, nên phần học đóng góp nhiều hơn hẳn: +0,29 MRR.

## 3. Chi phí

| | Mình, DisGeNET | Mình, STITCH | BGF, DisGeNET | BGF, STITCH |
|---|---|---|---|---|
| Phần cứng khi học | Kaggle T4 (hồ sơ) + laptop CPU | chỉ laptop CPU | Kaggle T4 | Kaggle T4 |
| Thời gian học | 11 hồ sơ × ~105 phút ≈ 19 giờ GPU, cộng ≈ 10 giờ CPU | 11 hồ sơ × ~48 phút ≈ 9 giờ CPU, cộng ≈ 1,7 giờ CPU giám khảo | 10,9 giờ GPU T4 (mỗi epoch 796 s học + 58 s chấm valid; bài báo không công bố) | 1,18 giờ GPU T4 (mỗi epoch 109 s học + 16 s chấm valid) |
| Số epoch | hồ sơ 40 epoch / lần | hồ sơ 40 epoch / lần | 46 (tốt nhất epoch 25) | 34 (tốt nhất epoch 13) |
| Số tham số | hồ sơ 16,9 triệu + cây | hồ sơ 12,8 triệu + cây | 2,14 triệu (8,2 MB) | 3,31 triệu (12,6 MB) |
| File cần để đoán | khoảng 70–90 MB | khoảng 70–90 MB | checkpoint 24,6 MB | checkpoint 37,8 MB |
| Thời gian đoán / câu | ≈ 80 ms trên CPU (đo lúc máy bận, nên là cận trên) | ≤ 75 ms trên CPU | 20,7 ms mỗi truy vấn trên GPU T4 (7.727 truy vấn = 26.164 câu trong 160 s, ≈ 6 ms mỗi câu); trên cùng CPU với mình ≈ 2,1 s mỗi truy vấn = ≈ 0,63 s mỗi câu (200 truy vấn test, 660 câu, 06/12/2026), cả test ≈ 4,6 giờ | 17,6 ms trên GPU T4 (lô 10 câu); trên cùng CPU với mình ≈ 1,6 s mỗi truy vấn = ≈ 0,25 s mỗi câu (200 truy vấn, 1.287 câu, 05/12/2026), cả test ≈ 20 phút |
| Bộ nhớ lớn nhất | tính lại test từ giám khảo đã lưu: 4,2 GB RAM (8 phút cho 26.164 câu); cả quy trình 1 thế giới không GPU: 5,5 GB | tính lại test: 1,1 GB RAM (1,2 phút cho 4.616 câu) | GPU 10,5 GB khi học, 3,6 GB khi chấm test; đoán trên CPU 3,0 GB RAM | GPU 6,2 GB khi học, RAM 1,9 GB; đoán trên CPU 1,5 GB |
| Dữ liệu ngoài | không | không | 15.418 cạnh | 2 cạnh |

Đo trên CPU, máy rảnh, 05/12/2026 (`Test/do_cpu.py`, log `Test/do_cpu.log`): BGF một "truy vấn" gom mọi đáp án của cùng (nút, quan hệ), nên so theo câu (= đáp án) mới cùng đơn vị với mình. UMLS: BGF 0,67 s mỗi truy vấn trên CPU, RAM 0,7 GB.

Thời gian theo kích cỡ đồ thị (`Test/do_kich_co.py`, cắt DisGeNET còn 25/50/75/100% nút): 1 vòng hồ sơ trên CPU 2 / 13 / 46 / 117 s, tăng gần theo số nút × số cạnh. Bản không GPU 1 thế giới 3,8 / 7,2 / – / 33 phút (dg75 đo lúc máy bận, bỏ), gần tuyến tính theo số cạnh. RAM lớn nhất 0,7 / 1,6 / 2,9 / 5,5 GB.

Số liệu BGF đã có từ lần chạy thử trên máy: mỗi epoch học 17.120 câu hỏi (1.427 lô × 12 câu). Đồ thị dùng để lan truyền có 229.817 cạnh, đã tính cả chiều ngược và cạnh tự nối. Valid có 10.674 truy vấn, test có 7.727 truy vấn.

## 4. Bản chạy lại BGF làm gì, khác bản gốc ở đâu

Bản chạy lại dùng đúng tham số trong README của BGF: DisGeNET `--topk 800 --layers 6 --fact_ratio 0.92`, STITCH `--topk 300 --layers 6`, UMLS `--topk 100 --layers 5 --fact_ratio 0.90`. Learning rate để mặc định. Lỗi đọc cạnh ngoài của bản gốc được giữ nguyên bằng cờ `--legacy_bkg`.

Những chỗ khác bản gốc, và ảnh hưởng của từng chỗ:
1. `--fast_neighbors`: tìm hàng xóm trên GPU thay vì scipy. Tập cạnh tìm được giống hệt, đã có test kiểm tra. Cách này nhanh hơn bản gốc, nên thời gian đo được của BGF nếu lệch thì lệch có lợi cho BGF.
2. Sau mỗi epoch, chỉ chấm 3.000 câu valid để chọn epoch tốt nhất. Bản gốc chấm cả valid lẫn test sau mỗi epoch, tốn giờ mà không giúp chọn. Lần chấm cuối vẫn chấm toàn bộ valid và test.
3. Học tối đa 100 epoch như bài báo. Dừng sớm nếu 20 epoch liền valid không tăng, hoặc khi không còn đủ giờ cho một epoch nữa cộng lần chấm cuối, vì Kaggle cắt phiên ở 12 giờ.
4. Chỉ chạy 1 seed.

Nhóm (README_v2) từng ghi lại rằng learning rate mặc định 0,003 làm điểm sụp ở epoch thứ hai. Nếu bản gốc sụp, đợt 2 sẽ chạy thêm bản lr 0,001 + clip 1, và lấy bản tốt hơn theo valid làm điểm của BGF.

## 5. Có đáng dùng không? (đánh giá ngày 20/11/2026, trước khi có số BGF chạy lại)

**Kết luận:** có đáng dùng. Nhưng bản nên dùng thật là bản nhẹ (1 thế giới + bạn cùng top + cột luật), không phải bản 10 thế giới.

**Hơn BGF bao nhiêu, tính trên 100 câu hỏi** (bản chính so với số trong bài báo BGF):
- DisGeNET: đúng ngay vị trí số 1 nhiều hơn khoảng 5 câu (H@1 0,4294 so với 0,377). Đáp án nằm trong top 10 nhiều hơn khoảng 2 câu (0,5478 so với 0,529). MRR hơn 0,0419.
- STITCH: hơn khoảng 1 câu ở cả H@1 (0,6681 so với 0,657) lẫn H@10 (0,8048 so với 0,795). MRR hơn 0,0129.
- Khoảng cách thật có thể lớn hơn. Điểm BGF tính hòa kiểu `min`, có lợi cho họ, và trên DisGeNET họ dùng thêm 15.418 cạnh ngoài.

**Điểm mạnh khi dùng thật:**
- Chỉ cần chính đồ thị, không cần dữ liệu ngoài.
- Đoán nhanh trên máy thường: khoảng 0,08 giây/câu trên CPU laptop, không cần GPU. Số này đo lúc máy đang bận nên là cận trên.
- BGF chạy trên CPU chậm hơn hàng chục lần. Lần chạy thử lúc máy bận đo được khoảng 2–9 giây/câu, nên cần đo lại trên CPU rảnh.
- Giải thích được: giám khảo chấm bằng các cột người hiểu được, như số đường đi hay độ giống với các đáp án đã biết.
- Điểm đáng tin: chọn bản trên nửa A valid, nửa B và test mỗi bản chỉ chấm một lần. Trong bài báo BGF, bảng thử tham số đạt đỉnh trùng đúng số test, nên có thể họ đã chỉnh khi nhìn test.

**Điểm yếu:**
- Học nặng và nhiều bước. Đồ thị có thêm cạnh hay nút là phải học lại.
- Lợi ích giảm dần rất nhanh. Bảng dưới là DisGeNET, mỗi hồ sơ mất khoảng 105 phút trên T4:

| Bản | Số lần học hồ sơ | GPU cho hồ sơ | MRR test | So với BGF (0,429) |
|---|---|---|---|---|
| Không GPU (EASE + luật + SVD) | 0 | 0 (≈ 40 phút CPU) | 0,4522 | hơn MRR, H@1; ngang H@10 (0,5298 so với 0,529) |
| Không GPU, 4 thế giới | 0 | 0 (≈ 2 giờ CPU) | 0,4607 | hơn cả 3 chỉ số |
| Không GPU, 10 thế giới | 0 | 0 (≈ 10 giờ CPU) | 0,4669 | hơn cả 3 chỉ số; ngang bản 10 thế giới + Jaccard, kém bản chính 0,0040 |
| Vòng 1 | 1 | ≈ 1,75 giờ | 0,3412 | thua |
| 1 thế giới + bạn cùng top | 2 | ≈ 3,5 giờ | 0,4515 | hơn cả 3 chỉ số |
| 1 thế giới + bạn cùng top + luật | 2 | ≈ 3,5 giờ | 0,4573 | hơn cả 3 chỉ số |
| 4 thế giới | 5 | ≈ 8,75 giờ | 0,4585 | hơn |
| 10 thế giới (+ Jaccard) | 11 | ≈ 19 giờ | 0,4635 (0,4662) | hơn |
| **10 thế giới + Jaccard + luật (bản chính)** | 11 | ≈ 19 giờ | **0,4709** | hơn cả 3 chỉ số |
| Trộn bản chính + không GPU 10 thế giới | 11 | ≈ 19 giờ (+ ≈ 10 giờ CPU của bản không GPU) | 0,4738 | hơn cả 3 chỉ số; hơn bản chính 0,0029 |

  Đi từ 2 lên 11 hồ sơ tốn GPU gấp khoảng 5 lần, mà MRR chỉ thêm 0,012. Giống ôn thi: làm 1 đề thi thử đã vượt BGF, làm thêm 9 đề chỉ được thêm chút ít. Bản nhẹ + luật kém bản chính 0,0136 (0,4573 so với 0,4709).
- STITCH là đồ thị dễ. Chỉ đếm đường đi, không học gì, đã được 0,631. Vòng 1 với 1 hồ sơ đã ngang BGF (0,7004 so với 0,702).
- Bệnh hay gen hoàn toàn mới (chưa có cạnh nào) thì không đoán được. BGF cũng vậy.

**Khuyên dùng:**
- **Dùng thật:** bản 1 thế giới + bạn cùng top + cột luật, chỉ cần 2 lần học hồ sơ. Cột luật chỉ tốn thêm vài phút CPU.
  - DisGeNET hơn BGF cả 3 chỉ số: 0,4573 / 0,4121 / 0,5392 (chưa có luật: 0,4515 / 0,4052 / 0,5360).
  - STITCH (0,7056 / 0,6566 / 0,8016) hơn ở MRR và H@10, ngang ở H@1. Trên STITCH cột luật không giúp ở valid (−0,0001), nên giữ bản không luật.
- **Không có GPU:** bản không GPU (EASE + luật + SVD, ≈ 40 phút CPU) được DisGeNET 0,4522 / 0,4103 / 0,5298, hơn BGF ở MRR và H@1, ngang ở H@10. So với bản nhẹ + luật thì kém 0,005 MRR và 0,009 H@10, vì hồ sơ học trên GPU kéo đáp án từ hạng 11–50 lên top 10 tốt hơn.
  - Cho giám khảo luyện trên 4 thế giới (≈ 2 giờ CPU, vẫn không GPU) thì được 0,4607 / 0,4176 / 0,5403: hơn BGF cả 3 chỉ số, hơn bản nhẹ + luật 0,0034 MRR (H@10 ngang), nhỉnh hơn bản có GPU 4 thế giới 0,002 MRR (H@10 ngang). Phần H@10 bị hụt ở bản 1 thế giới đã được bù. Vẫn kém bản 10 thế giới + Jaccard 0,0056 MRR.
  - Luyện trên 10 thế giới (≈ 10 giờ CPU, vẫn không GPU) thì được 0,4669 / 0,4264 / 0,5426, ngang bản 10 thế giới + Jaccard (bản chính cũ, 0,4662 / 0,4241 / 0,5441): MRR +0,0007 [−0,0012; +0,0026], H@10 −0,0015 [−0,0042; +0,0011], cả hai khoảng tin cậy đều chứa 0. Nghĩa là không cần GPU vẫn đạt mức của bản chính cũ, chỉ đổi 19 giờ GPU lấy thời gian CPU. Ở valid, H@10 vẫn kém bản đó một chút (nửa B −0,0034).
  - Nhưng bản không GPU có sẵn cột luật, còn bản chính cũ thì chưa. So công bằng (cả hai cùng có luật) thì bản chính mới, hồ sơ 10 thế giới + Jaccard + luật (0,4709 / 0,4294 / 0,5478) hơn bản không GPU 10 thế giới: MRR +0,0040 [+0,0023; +0,0057], H@1 +0,0030 [+0,0005; +0,0054], H@10 +0,0052 [+0,0026; +0,0078]. Vậy hồ sơ GPU vẫn đáng khoảng 0,004–0,005 điểm. Bản không GPU đổi chừng đó điểm lấy việc không cần 19 giờ GPU.
- **Luận văn:** trình bày cả bậc thang chi phí và điểm. Bản 10 thế giới là "bản điểm cao nhất", bản nhẹ là "bản khuyên dùng", bản không GPU là phương án khi không có GPU. Bảng trên trả lời luôn câu hỏi "tốn thêm bao nhiêu để được thêm bao nhiêu".
- **Khi nào cần xem lại:** khi có số BGF chạy lại. Nếu BGF học nhanh hơn mình nhiều mà điểm tính hòa công bằng sát mình, thì lợi thế của mình chủ yếu nằm ở tốc độ đoán trên CPU và việc không cần dữ liệu ngoài.
  - Đã xem lại 06/12/2026: BGF DisGeNET học 10,9 giờ GPU (bản chính của mình ≈ 19 giờ GPU + 10 giờ CPU, bản không GPU 10 thế giới ≈ 10 giờ CPU, bản nhẹ ≈ 3,5 giờ GPU), nhưng điểm hòa công bằng kém xa mình (0,3515 so với 0,4709). Cả 4 bản của mình đều hơn BGF chạy lại ở cả 3 chỉ số, khoảng tin cậy không chứa 0.

## 6. Còn chờ

- Đợt 1 trên Kaggle: xong (DisGeNET 06/12, UMLS + STITCH 05/12). DisGeNET seed 42 xong 07/12 (`colab/ket_qua_bgf_dg_s42/`): 2 seed đều thấp hơn bài báo (0,3887 và 0,3940 so với 0,429), nên khoảng cách không phải do xui một seed. Kết quả lưu ở `colab/ket_qua_bgf_dg_goc/` và `colab/ket_qua_bgf_st_um/`.
- Đợt 2: DisGeNET chỉ dùng đồ thị, để biết BGF còn bao nhiêu điểm khi không có cạnh ngoài. Thêm bản lr 0,001 nếu bản gốc bị sụp.
- Đo lại khi máy rảnh, trên cùng CPU: thời gian đoán mỗi câu và RAM lớn nhất của mình, và thời gian đoán của BGF bằng checkpoint tải về từ Kaggle.
