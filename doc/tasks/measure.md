# Task: measure.py

- [ ] 建立 `lane_detect/measure.py` 檔案
- [ ] 建立 `tests/test_measure.py` 檔案
- [ ] 實作 `measure_at_anchor(fit: FitResult, cfg: Config, lane_width_history: List[float]) -> MeasureResult`
- [ ] 根據 `cfg.ANCHOR_RATIO` 與 frame height 計算 `car_y` 與 `car_x`
- [ ] 處理雙邊有效的情況：計算兩側車道中點、offset、平均 slope 並轉換為 yaw 角度，狀態設為 "ok"
- [ ] 處理單邊缺失情況：透過 `lane_width_history` 平均值補償缺失側位置，計算 offset 與 yaw，狀態標示 "left_only_estimated" 或 "right_only_estimated"
- [ ] 處理雙邊缺失情況：回傳 offset=None, yaw=None，狀態標示為 "none"
- [ ] 確保無歷史記錄時單側有效會自動 fallback 至狀態 "none"
- [ ] 撰寫單元測試：測試正常計算、單側估計及完全缺失時的輸出
