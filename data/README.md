# Dữ liệu

Ảnh và video chỉ nằm trên máy, không đưa lên Git.

| Vị trí | Nội dung |
|---|---|
| `processed/b0_s960_hardneg_v1/dataset/` | Bộ ảnh YOLO đang dùng: 2.261 train, 307 validation, 112 test |
| Kaggle, dataset riêng tư `laqun0211/dacn-b0-full-trainval-v1` | Cùng validation, train mở rộng thành 2.681 ảnh, không có test |
| `download_catalog.json` | Nguồn tải, vị trí lưu và trạng thái kiểm của từng bộ dữ liệu |
| `../data_raw/` | Dữ liệu gốc ACCIDENT, TAD, UA-DETRAC, CADP, STTAD, SO-TAD |
| `../data_samples/` | Video ngắn để thử |

Các thư mục khác trong `processed/` thuộc giai đoạn trước.

## Cấu trúc một bộ ảnh

```text
dataset/
  images/{train,val,test}/   ảnh
  labels/{train,val,test}/   mỗi dòng `0 cx cy w h`; file rỗng nghĩa là ảnh bình thường
  provenance.csv             nguồn, split, nhãn và mã hash của từng ảnh
```

- **Ảnh dương:** hộp bao vùng va chạm, tại đúng frame va chạm.
- **Ảnh âm:** có căn cứ là không có va chạm. Ảnh chưa rõ thì không dùng, không tự coi là ảnh âm.
- Các frame cùng video hoặc cùng cảnh chỉ nằm trong một split.

Kiểm bộ ảnh: `python src/check_data.py --data <thư mục dataset>`.
