# Task: types.py

- [ ] 建立 `lane_detect/types.py` 檔案
- [ ] 匯入必要的模組 (`dataclasses`, `typing`, `numpy`)
- [ ] 定義 `FrameContext` dataclass (`frozen=True`)，包含 `bgr`, `timestamp`, `frame_idx`, `width`, `height` 欄位
- [ ] 定義 `PreprocessResult` dataclass (`frozen=True`)，包含 `gray`, `binary`, `roi_mask`, `masked_binary` 欄位
- [ ] 定義 `RawDetection` dataclass (`frozen=True`)，包含 `contours`, `areas` 欄位
- [ ] 定義 `LaneObservation` dataclass (`frozen=True`)，包含 `left_points`, `right_points`, `left_source`, `right_source`, `frames_left_missing`, `frames_right_missing` 欄位
- [ ] 定義 `FitResult` dataclass (`frozen=True`)，包含 `left_poly`, `right_poly`, `left_valid`, `right_valid`, `left_y_span`, `right_y_span`, `left_reject_reason`, `right_reject_reason`, `left_poly_lo`, `left_poly_hi`, `right_poly_lo`, `right_poly_hi` 欄位（`*_poly_lo/hi` 為車道線標記的低 x / 高 x 邊界多項式，供 visualize 填色用；無效時為 None）
- [ ] 定義 `MeasureResult` dataclass (`frozen=True`)，包含 `offset_px`, `yaw_deg`, `status`, `lane_width_used`, `anchor_y`, `car_x` 欄位
- [ ] 定義 `SmoothResult` dataclass (`frozen=True`)，包含 `offset_px`, `yaw_deg`, `status`, `predicted`, `predict_streak` 欄位
- [ ] 定義 `RenderInputs` dataclass (`frozen=True`)，包含上述各階段的 result 欄位加上 `fps`
- [ ] 宣告常數 `REJECT_NO_POINTS`, `REJECT_Y_SPAN_TOO_SMALL`, `REJECT_CURVATURE_TOO_LARGE` 及 `REJECT_REASONS` 集合
