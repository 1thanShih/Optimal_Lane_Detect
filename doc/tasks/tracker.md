# Task: tracker.py

- [ ] 建立 `lane_detect/tracker.py` 檔案
- [ ] 建立 `tests/test_tracker.py` 檔案
- [ ] 實作 `LaneTracker` 類別與 `__init__`，初始化內部狀態 (左/右遺失幀數、記憶點集)
- [ ] 實作 `update(detection: RawDetection, frame_width: int) -> LaneObservation` 方法
- [ ] 實作輪廓左右分類邏輯 (例如依據輪廓重心 x 座標區分左右)
- [ ] 實作狀態機邏輯：判斷目前各側狀態是 "Detected"、"Memory" 還是 "Missing"
- [ ] 如果當前偵測無效，但遺失幀數小於 `cfg.MAX_MEMORY_FRAMES`，回傳記憶點集 (`source = "memory"`)
- [ ] 若超過記憶幀數，則標示為 "missing" 並將 `points` 設為 `None`
- [ ] 實作 `reset()` 以重設追蹤狀態 (供完全丟失時呼叫)
- [ ] 撰寫單元測試以序列化假的 `RawDetection` 驗證狀態機切換與遺失計數邏輯
