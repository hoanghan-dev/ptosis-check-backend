# PtosisCheck — kết quả sửa safety gates

## Trạng thái

Backend đã triển khai routing fail-closed, provenance, MRD1 eligibility và triage
theo các quyết định trong chat. **Chưa đủ điều kiện release.** Không có commit,
push hoặc deploy. PHASE 5 đã triển khai trong module frontend ptosis;
PHASE 6 đã chạy đánh giá nhưng chưa đạt release gate.

Baseline Git: `f78cd2c11144d26c1e9a3e1c4ee0df201abed428`, ban đầu working tree sạch.
Torch `2.15.0+cpu` được cài theo approval vào container đang có; việc cài này không
thay đổi requirements và không bảo đảm tồn tại khi container được tạo lại.

## Thay đổi đã thực hiện

- `UNSUPPORTED` không được nâng thành crop nhờ mode hoặc aspect ratio.
- Router trả candidate; không tuyên bố đã xác thực suitability lâm sàng.
- Bilateral split giữ ROI hypothesis nhưng `is_valid=False`.
- Iris và eyelid ghi nguồn; dark-component/geometry dựng không là iris detection.
- Segmentation thiếu trả rejection, không thay bằng aperture ratio mặc định.
- Endpoint chặn missing/ambiguous/glare reflex trước measurement và triage.
- Pupil/iris center không thay corneal reflex để công bố MRD1.
- Measurement thiếu/non-finite đầu vào, invalid scale hoặc HVID không nhất quán
  không tạo số đo hợp lệ. Low-confidence không công bố MRD1/comparison.
- Khoảng cách âm không chứng minh occlusion; internal visibility là indeterminate.
- Missing MRD1 cho comparison `UNKNOWN`; missing eyebrow là `null`.
- Triage trả `None` khi thiếu bilateral MRD1, visibility không visible hoặc dùng
  fallback/legacy occlusion flag. Không đưa `None` này vào success response.
- So sánh delta từ giá trị chưa rounding: <1.5 A; [1.5,2.0) B; >=2.0 C.
- Giữ các rule tuyệt đối/bilateral đang có, bao gồm ưu tiên giá trị không dương;
  reason không còn mô tả đó là occlusion confirmed.
- HVID 11.71 mm vẫn là mốc population-average được chấp nhận cho sản phẩm;
  không phải đường kính cá nhân được đo độc lập.
- Private raw MRD1 dùng cho triage không xuất hiện trong JSON/schema public.
- Success audit có provenance từng mắt và nhãn confidence là heuristic score,
  không phải probability đã hiệu chuẩn.

Không thêm ngưỡng số, model weights hoặc dependency dự án trong phần sửa source.
Provenance gates không chứng minh khả năng phân biệt hoàn hảo người thật/minh họa.
Chưa có capability tự xác nhận độc lập occlusion.

## Correction đối với regression tight crop

Helper cũ trong `tests/unit/test_eye_crop_mode.py` cắt sample_face tại y=38%–51%,
làm mất phần dưới của vùng mắt. Không có căn cứ gọi crop này là đủ điều kiện đo.

Trace trên crop 266×921:

| Dữ liệu | Router | ROI | Iris OS | PFH OS | Quality cũ |
|---|---|---|---|---:|---|
| Raw | UNSUPPORTED | bilateral split + seed | dark-component recenter | 130 px | passed |
| JPEG | UNSUPPORTED | bilateral split + seed | IrisFour | 222 px | passed |

Crop cũ được giữ thành test âm riêng. Crop y=44%–57% giữ đầy đủ vùng mắt hơn,
được kiểm tra trực quan và có đường canvas routing ở cả raw/JPEG. Ca dương không
được dùng để khẳng định clinical validity hoặc accuracy của model.

## Test commands và kết quả

Tất cả chạy trong container `ptosischeck-backend`, working directory `/app`,
không cài package tự động ngoài Torch đã được phê duyệt. Không chạy tests của
backend lác/lé. Pytest dùng `-B` và tắt cache provider.

### Baseline trước sửa

```text
docker exec -w /app ptosischeck-backend python -B -m pytest -p no:cacheprovider tests/unit/test_phase_d_router_periocular.py tests/unit/test_eye_crop_mode.py -q
```

22 passed. Đây không phải baseline thực thi của toàn bộ corpus 47 ảnh.

### Unit regression cuối

```text
docker exec -w /app ptosischeck-backend python -B -m pytest -p no:cacheprovider tests/unit --ignore=tests/unit/test_strabismus_integration.py -q --tb=short
```

**272 passed**, 95 warnings. Bao gồm tests mới về routing, provenance, scale,
missing reflex, non-finite data, raw boundaries và ba đầu vào âm qua router thật:
texture không có mặt, sơ đồ không có mặt và crop một mắt.

Kết quả trên được ghi trước bổ sung metadata orientation cho PHASE 5. Lượt
rerun sau đó chưa hoàn tất; một assertion PROBE đã được đặt nhầm vào EXIF test,
được sửa lại đúng test nhưng chưa xác minh lại. Docker Engine trả HTTP 500 khi
khởi chạy orientation tests riêng. Không công bố bản cập nhật cuối đã pass
toàn bộ unit suite; cần chạy lại sau khi Docker hoạt động ổn định.

Tests kỳ vọng policy cũ đã được cập nhật có chủ đích cho missing/fallback,
boundary 1.5/2.0 và unknown semantics. Không skip để làm xanh.

### Integration và regression cũ

```text
docker exec -w /app ptosischeck-backend python -B -m pytest -p no:cacheprovider tests/integration tests/regression/test_47_fixtures_suite.py -q --tb=short
```

**39 passed, 15 failed**, 84 warnings. Các files của tập integration/regression
này được giữ nguyên để thể hiện khác biệt và chặn release.

13 fixture cases không còn thỏa kỳ vọng HTTP 200:

| Fixture | Trạng thái/nguồn từ chối quan sát được |
|---|---|
| patient_09_image.jpg | INSUFFICIENT_MEASUREMENT_EVIDENCE; geometry OS |
| patient_06_image.jpg | INSUFFICIENT_MEASUREMENT_EVIDENCE; geometry OS |
| patient_10_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| patient_22_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| crop_eye_normal_sample.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| patient_05_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| patient_20_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| patient_23_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OS |
| patient_34_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OD |
| patient_35_image.jpg | REFLEX_UNDETERMINED; elongated/large glare OS |
| patient_36_image.jpg | REFLEX_UNDETERMINED; ambiguous multi-reflection OD |
| corneal_reflex_fully_occluded_sample.png | REFLEX_UNDETERMINED; no reflex OD |
| ptosis_crop_eyes_one_side_sample.png | REFLEX_UNDETERMINED; no reflex OD |

Hai lỗi còn lại là integration dual-eye crop (glare) và benchmark pass-rate cũ:
**17/47 ảnh trả 200**, thấp hơn kỳ vọng cũ >=31. Đây là HTTP acceptance rate,
không phải clinical accuracy/sensitivity.

Không tự kết luận mọi rejection là đúng hoặc mọi ảnh bị reject đều hợp lệ.
Cần nhãn reflex/margin đáng tin cậy để phân biệt false rejection với việc
loại bỏ các ca trước đây chỉ thành công nhờ fallback. Không hạ benchmark hoặc
nới detector để làm xanh.

## API và frontend compatibility

Giữ route và success envelope. Trường hợp không đủ evidence trả HTTP 422 theo
`QualityRejection`; response này không chứa measurements, triage hoặc overlay.
Các reasons bổ sung gồm `REFLEX_UNDETERMINED`,
`INSUFFICIENT_ANATOMICAL_EVIDENCE`, `EYELID_MARGIN_UNAVAILABLE`,
`INSUFFICIENT_MEASUREMENT_EVIDENCE`.

Frontend mới kiểm tra response trước khi render; nullable eyebrow/comparison
hiển thị unknown, labels boundary được đồng bộ, confidence không hiển thị như
probability, abort/version guards ngăn stale response. Reason asymmetry mới:
`SIGNIFICANT_ASYMMETRY_AT_LEAST_2MM`.

Frontend baseline HEAD `daef3fc5c4a981673c3bb2af50839caf643fb27f`, working tree
được xác nhận sạch trước sửa bằng explicit `--git-dir`/`--work-tree`.
Chỉ sửa `src/features/screening/ptosis/`; không sửa shared manifest/routes/client.

### PHASE 5/6 — frontend checks

- `node --experimental-strip-types --test src/features/screening/ptosis/tests/screening-eligibility.node.test.ts`:
  **19 passed**, dùng Node stdlib, không cài dependency.
- TypeScript noEmit scoped 17 production files của module: **0 diagnostics**.
- UI local qua `npm run dev -- --host 127.0.0.1 --port 5173 --strictPort` và
  trang QA giả lập trong feature: quan sát payload hợp lệ, MRD1 null + Tier C
  bị chặn, missing eyebrow/comparison hiển thị unknown, HTTP 422 và HTTP 200
  sai schema bị chặn, request overlap chỉ giữ `fast.png` mới nhất.
  Đây là kiểm tra UI có mock bằng browser, không phải automated component tests.
- Một response HTTP 200 thật từ TestClient/backend với fixture local được đưa
  qua `isEligiblePayload`: **accepted**, tier backend là B; xử lý trong RAM.
- Backend audit bổ sung `probe_rotation_deg`; canvas chỉ xoay thêm PROBE vì
  browser đã áp EXIF. Cleanup image/canvas ngăn dùng ảnh cũ. Chưa nghiệm thu
  trực quan đầy đủ ma trận EXIF/PROBE và coordinate mapping.
- Vitest/testing-library component tests: **NOT RUN**, tooling chưa có.
  Full shared frontend build/smoke: **NOT RUN**. Không cài tooling/sửa manifest.
- Trang QA chỉ dùng dev, dữ liệu giả lập và intercept trong tab; không gửi ảnh
  tới backend. Đã bổ sung cleanup khi hot reload; chưa kiểm tra lại cleanup này.

## Điểm còn thiếu để release

1. Review 13 fixture cases nêu trên với annotations reflex/margin; chốt lại
   expectation theo policy, không theo HTTP status mong muốn.
2. Bổ sung ảnh người sói gốc và bộ ảnh âm có nhãn; không dùng screenshot kết quả
   làm input thay thế. Chưa xác nhận reproduction trên đúng ảnh incident.
3. Đánh giá false rejection trên bộ dữ liệu được duyệt và validation độc lập
   cho anatomy/reflex confidence. Không có ngưỡng mới được tự chọn.
4. Hoàn tất automated component tests với tooling được duyệt và shared smoke.
5. Review coordinate mapping khi auto-orientation/probe xoay ảnh; chưa sửa phần
   renderer frontend đã được cập nhật nhưng chưa tuyên bố mọi orientation đúng.
6. Tests độc lập/audit ngoài các commands trên chưa chạy trong lượt nghiệm thu
   này; không tuyên bố toàn bộ test suite passed.

## Rollback

Giữ diff chưa commit. Chỉ hoàn tác đúng phần thay đổi của tác vụ này sau khi
được duyệt; không reset/stash/revert toàn commit và không đụng thay đổi người
dùng. Không deploy hoặc tự sửa cấu hình triển khai.
