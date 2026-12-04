# RemiCare PtosisCheck — Backend API Engine (v2.0.0)

[![Version](https://img.shields.io/badge/Version-2.0.0-indigo)]()
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20ConvNeXtV2-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Pytest](https://img.shields.io/badge/Tests-257%20Passing-brightgreen?logo=pytest)](https://pytest.org/)
[![Security & Privacy](https://img.shields.io/badge/Privacy-Zero--Retention%20In--Memory-success)]()

Hệ thống API Backend hiệu năng cao phục vụ **Sàng lọc Hình thái Mi mắt (Ptosis Morphology Screening)** trên kiến trúc **Deep Learning-Centric 7 Chặng** kết hợp thuật toán phân tầng ưu tiên bất đối xứng hai bên (**Asymmetry-First Triage Engine**). Phiên bản **v2.0.0** nâng cấp bộ mô hình định vị mống mắt và phân đoạn bờ mi lên `ConvNeXtV2-Atto` huấn luyện trên `717` ảnh đa sắc tộc đã xác minh thủ công (`1.434` mắt).

> [!IMPORTANT]
> **THÔNG CÁO AN TOÀN PHI Y KHOA (NON-DIAGNOSTIC NOTICE):**
> Hệ thống chỉ phục vụ mục đích sàng lọc hình thái học ban đầu và hỗ trợ nhận biết sớm bất đối xứng độ mở mi mắt. Kết quả không mang giá trị kết luận y khoa và không thay thế thăm khám trực tiếp của chuyên gia nhãn khoa.

---

## 1. Kiến trúc Đường ống Suy luận 7 Chặng (Deep Learning-Centric)

```
[ Upload Image Bytes (RAM) ]
       │
       ▼
 [ Chặng 1: Image Input & Auto-Orientation ] ──► Kiểm tra dung lượng (50KB/10KB–15MB), sửa xoay EXIF / 4 hướng
       │
       ▼
 [ Chặng 2: Preprocessing & Quality Gate ]
       │   ├── Input Routing: FACEMESH_DIRECT / CANVAS_INJECTION / HAAR_PAIRED_EYES
       │   ├── Quality Gate: Yaw/Pitch ≤ 10°, Roll ≤ 5° (7° crop), Sharpness, Brightness, Glare, Openness
       │   └── ROI Seed Refiner: EyeCropSeedLocalizer (192×192) -> Vi phạm trả HTTP 422
       │
       ▼
 [ Chặng 3: Bilateral Deep Learning Inference (OD & OS trên CPU) ]
       │   ├── IrisCoordNet v2.0.0 (256×256)     ──► 4 cực mống mắt, HVID_px, S_iris = 11.71 / HVID_px
       │   ├── EyelidCurveUNet v2.0.0 (256×256)  ──► Mask khe mi + Sub-pixel bờ mi trên/dưới + PCHIP
       │   └── LocalizerFCN (256×256 + Gauss Prior) ──► Phản quang Purkinje I (Chính sách 1B+2A) & Đồng tử
       │       (Mất phản quang / cụm đèn kép cạnh tranh ──► Chặn HTTP 422, không fallback đồng tử)
       │
       ▼
 [ Chặng 4 & 5: Geometric Measurement & Biological Validation ]
       │   └── MRD1_mm, PFH_mm tại x = x_ref, hiệu chuẩn HVID đối bên, C_MRD1 ≥ 0.70
       │
       ▼
 [ Chặng 6: Asymmetry-First Triage Engine ] ──► Phân tầng TIER_A / TIER_B / TIER_C
       │
       ▼
 [ Chặng 7: MeasurementPayload JSON (G5) ] + purge_image_data() (G2 Zero-Retention)
```

---

## 2. Bộ Mô hình Học sâu Production (`v2.0.0`)

| Tệp trọng số (`app/models/weights/`) | Kiến trúc | Đầu vào | Nhiệm vụ chính | Ghi chú phiên bản |
| :--- | :--- | :---: | :--- | :--- |
| `eye_crop_seed.pt` | `EyeCropSeedLocalizer` | `192×192` | Tinh chỉnh hộp bao ROI vùng mắt | Production v1 |
| `iris_convnextv2_v2.pt` | `IrisCoordNet` (`ConvNeXtV2-Atto`) | `256×256` | Định vị 4 cực mống mắt & `HVID` | **v2.0.0** (`Test_v2 HVID rel MAE = 1.99%`) |
| `eyelid_convnextv2_v2.pt` | `EyelidCurveUNet` (`ConvNeXtV2-Atto + SCSE UNet`) | `256×256` | Phân đoạn khe mi & đường cong bờ mi sub-pixel | **v2.0.0** (`Test_v2 Dice = 0.9630`) |
| `reflex_localizer.pt` | `LocalizerFCN(5ch)` | `256×256` | Đề xuất vùng neo phản quang giác mạc Purkinje I | Chính sách 1B + 2A |
| `pupil_direct.pt` | `LocalizerFCN(6ch)` | `256×256` | Định vị tâm đồng tử (hiển thị overlay & trục nhìn) | Không thay thế `x_ref` tính MRD1 |

- **Hiệu năng suy luận CPU (`backend/.venv` trên 47 fixtures thực tế):** Trung bình **`0.542s/ảnh`** (mục tiêu `≤ 1.8s`), cực đại **`0.920s`** (`≤ 3.0s`), tỷ lệ pass **`30/30`** ca hợp lệ & **`17/17`** ca lỗi bị chặn HTTP 422.
- **Rollback nhanh sang v1:** Bản v1 gốc được lưu trữ cục bộ tại `app/models/weights/backup_v1/`. Có thể quay lại v1 tức thì bằng cách đặt `IRIS_WEIGHTS_FILENAME=backup_v1/iris_convnextv2.pt` và `EYELID_WEIGHTS_FILENAME=backup_v1/eyelid_convnextv2.pt` trong `.env`.

---

## 3. Phương pháp Đo đạc & Cây Quyết định Triage

- **Thước đo giải phẫu quy chuẩn:** Đường kính ngang mống mắt chuẩn quần thể $D_{\text{iris}} = 11.71\text{ mm}$, suy ra hệ số quy đổi $S_{\text{iris}} = 11.71 / \text{HVID}_{\text{px}}$ ($\text{mm/px}$).
- **Khoảng cách phản quang – mi trên (`MRD1`):** Chiếu dọc theo kinh tuyến phản quang Purkinje I $x = x_{\text{ref}}$ qua đường spline PCHIP:
  $$\text{MRD1}_{\text{mm}} = (y_{\text{ref}} - y_{\text{margin}}) \cdot S_{\text{iris}}, \qquad \Delta\text{MRD1} = \lvert \text{MRD1}_{\text{OS}} - \text{MRD1}_{\text{OD}} \rvert$$
- **Chốt chặn Chính sách 1B:** Chỉ công bố `MRD1` khi có phản quang giác mạc Purkinje I xác thực (`CORNEAL_LIGHT_REFLEX`, `has_fallback = false`). Tuyệt đối không lấy tâm đồng tử hoặc tâm mống mắt làm mốc thay thế.
- **3 mức phân tầng (`Asymmetry-First`):**
  - **`TIER_C`:** $\min(\text{MRD1}) \le 0\text{ mm}$, $\min(\text{MRD1}) < 1.0\text{ mm}$, cả 2 mắt $< 1.5\text{ mm}$ ($\Delta \le 1.5\text{ mm}$), hoặc $\Delta\text{MRD1} \ge 2.0\text{ mm}$.
  - **`TIER_B`:** $1.5 \le \Delta\text{MRD1} < 2.0\text{ mm}$, cả 2 mắt mở thấp ranh giới ($< 1.8\text{ mm}$ với $\min < 1.6\text{ mm}$), hoặc $\min(\text{MRD1}) < 2.0\text{ mm}$ kèm nhướng cung mày bù trừ ($\Delta\text{Brow} > 8.0\text{ px}$).
  - **`TIER_A`:** Đối xứng sinh lý bình thường.

---

## 4. Nguyên tắc An toàn Cốt lõi (Guardrails G1–G5)

- **[G1] Client-Server Separation:** Backend chịu trách nhiệm 100% logic đo đạc hình học và phân tầng.
- **[G2] Zero-Retention In-Memory:** Toàn bộ ảnh xử lý 100% trong RAM và được giải phóng ngay qua `purge_image_data()`; tuyệt đối không ghi tệp ảnh xuống đĩa.
- **[G3] Asymmetry-First & Bilateral Fail-Safe:** Luôn đo song phương cả 2 mắt `OD` và `OS`, ưu tiên bất đối xứng trước ngưỡng tuyệt đối.
- **[G4] Non-Diagnostic Safety Ban:** Kiểm toán tự động 100% mã nguồn và payload JSON qua `test_diagnostic_language_ban.py` & `test_audit_g4.py`.
- **[G5] Strict API Contract:** Mọi phản hồi hợp lệ tuân thủ schema Pydantic `MeasurementPayload` cho React Canvas.

---

## 5. Cài đặt, Khởi chạy & Kiểm thử

### Chạy cục bộ (Python 3.10–3.12)
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Chạy bằng Docker Compose
```bash
# Môi trường phát triển
docker compose up -d --build

# Môi trường production
docker compose -f docker-compose.prod.yml up -d --build
```

### Danh sách Endpoint chính
| Phương thức | Đường dẫn | Chức năng | Output |
| :---: | :--- | :--- | :--- |
| `POST` | `/api/v1/screening/analyze` | Phân tích ảnh (`fullface` / `eye_crop`) | `MeasurementPayload` (JSON) |
| `GET` | `/api/v1/config/thresholds` | Trả về bộ ngưỡng cấu hình hệ thống | JSON |
| `GET` | `/health` | Kiểm tra sức khỏe container | `{"status": "healthy"}` |
| `GET` | `/docs` | Swagger UI tương tác | HTML |

### Bộ kiểm thử tự động (`257 tests`)
```bash
cd backend
pytest -v
pytest tests/regression/test_47_fixtures_suite.py -v
pytest tests/audit/test_diagnostic_language_ban.py tests/audit/test_zero_retention_audit.py -v
```
