# Task: smooth.py

- [ ] 建立 `lane_detect/smooth.py` 檔案
- [ ] 建立 `tests/test_smooth.py` 檔案
- [ ] 實作 `LaneSmoother` 類別，設計介面支援 Kalman 濾波 (1D 針對 offset 與 yaw 分開處理)
- [ ] 加入 EMA (Exponential Moving Average) backend 作為 `filterpy` 在 Pi 上無法運作的 fallback
- [ ] 實作 `update(meas: MeasureResult) -> SmoothResult` 方法
- [ ] 實作狀態機邏輯：Uninitialized -> Tracking -> Predicting -> Uninitialized
- [ ] 當收到 valid 觀測時，更新濾波器並重置預測計數
- [ ] 當收到狀態 "none" 時，若在 `MAX_PREDICT_FRAMES` 內則進入 predict 模式，標記 `status = "predicted"`
- [ ] 若連續 predict 幀數超過限制，自動觸發 reset()，回傳狀態 "none"
- [ ] 撰寫單元測試驗證平滑演算法使輸出 variance 下降，並正確在預測超時時重置狀態
