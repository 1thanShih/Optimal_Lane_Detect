# Task: detect.py

- [ ] 建立 `lane_detect/detect.py` 檔案
- [ ] 建立 `tests/test_detect.py` 檔案
- [ ] 實作 `find_lane_contours(pre: PreprocessResult, cfg: Config) -> RawDetection` 函式
- [ ] 呼叫 `cv2.findContours` 從 `pre.masked_binary` 中尋找輪廓
- [ ] 計算每個輪廓面積，並過濾掉 `< cfg.MIN_CONTOUR_AREA` 的雜訊
- [ ] 將通過過濾的 contours 及其 areas 包裝為 `RawDetection` 回傳
- [ ] 確保若無任何輪廓時回傳空的 list，不應 raise 錯誤或回傳 None
- [ ] 撰寫單元測試以模擬二值化圖陣列來驗證面積過濾邏輯是否正確
