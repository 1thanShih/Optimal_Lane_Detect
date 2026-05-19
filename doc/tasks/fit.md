# Task: fit.py

- [ ] 建立 `lane_detect/fit.py` 檔案
- [ ] 建立 `tests/test_fit.py` 檔案
- [ ] 實作 `evaluate_poly(coeffs, y)` 與 `evaluate_slope(coeffs, y)` 輔助函式
- [ ] 實作 `fit_lanes(obs: LaneObservation, cfg: Config) -> FitResult` 函式
- [ ] 從左側 / 右側 `points` 中取出 x, y 進行 `numpy.polyfit(y, x, 2)` 擬合（中心線，用於量測）
- [ ] 檢查擬合合法性：y 方向跨度是否大於 `cfg.MIN_Y_SPAN`
- [ ] 檢查擬合合法性：多項式曲率項 a 的絕對值是否小於 `cfg.MAX_ABS_A`
- [ ] 根據合法性標記 `valid` 並帶上對應的 `reject_reason` (參考 `types.py` 中的列舉)
- [ ] 確保若上游傳入 `None`，對應側直接標示 `valid = False` 及 `reason = "no_points"`
- [ ] 實作 `_fit_lane_edges(points: np.ndarray, y_bins: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]` 輔助函式：
  - 將 points 按 y 值分成 `y_bins` 個等距區間（建議 `y_bins = cfg.EDGE_Y_BINS`，預設 20）
  - 在每個非空 bin 中取 `min_x` 與 `max_x`
  - 分別對 `(min_x, y_center_of_bin)` 與 `(max_x, y_center_of_bin)` 跑 `numpy.polyfit(y, x, 2)` → 回傳 `(poly_lo, poly_hi)`
  - 若有效 bin 數量 < 3（點太少），回傳 `(None, None)`
- [ ] 在 `fit_lanes` 中對有效的側呼叫 `_fit_lane_edges`，將結果填入 `FitResult.{left,right}_poly_lo/hi`；無效側則填 `None`
- [ ] 撰寫單元測試：輸入已知曲線點集，驗證中心係數正確性及錯誤拒絕邏輯
- [ ] 撰寫單元測試：驗證 `_fit_lane_edges` 對已知矩形車道線點集回傳的 `poly_lo`/`poly_hi` 係數正確（lo < hi 於所有 y）
