# Task: preprocess.py

- [ ] 建立 `lane_detect/preprocess.py` 檔案
- [ ] 建立 `tests/test_preprocess.py` 檔案並備妥 fixtures
- [ ] 實作 `process(frame: FrameContext, cfg: Config) -> PreprocessResult` 函式
- [ ] 步驟 1: 將 BGR 轉為 Grayscale
- [ ] 步驟 2: 進行 Gaussian Blur
- [ ] 步驟 3: 套用 Adaptive Thresholding，若 `cfg.USE_OTSU_FALLBACK` 啟用則實作 Otsu 的 fallback
- [ ] 步驟 4: 使用 `cv2.morphologyEx` 執行 MORPH_OPEN 和 MORPH_CLOSE 清除雜訊
- [ ] 步驟 5: 根據 `cfg.ROI_POLYGON_RATIOS` 計算並繪製 ROI mask
- [ ] 步驟 6: 將二值化圖與 ROI mask 做 AND 運算產生 `masked_binary`
- [ ] 確認所有輸出皆為 `0` 與 `255` 的二值陣列
- [ ] 撰寫單元測試驗證給定已知影像是否能產生預期的 `PreprocessResult`
