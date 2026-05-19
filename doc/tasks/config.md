# Task: config.py

- [ ] 建立 `lane_detect/config.py` 檔案
- [ ] 建立 `Config` dataclass 以封裝所有可調整的參數
- [ ] 新增 Capture 群組參數 (`CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT`, `TARGET_FPS`)
- [ ] 新增 Preprocess 群組參數 (`BLUR_KERNEL`, `ADAPTIVE_BLOCK_SIZE`, `ADAPTIVE_C`, `USE_OTSU_FALLBACK`, `MORPH_OPEN_KERNEL`, `MORPH_CLOSE_KERNEL`, `ROI_POLYGON_RATIOS`)
- [ ] 新增 Detect 群組參數 (`MIN_CONTOUR_AREA`)
- [ ] 新增 Tracker 群組參數 (`MAX_MEMORY_FRAMES`, `OVERLAP_IOU_THRESHOLD`)
- [ ] 新增 Fit 群組參數 (`POLY_DEGREE`, `MIN_Y_SPAN`, `MAX_ABS_A`, `EDGE_Y_BINS`（預設 20，用於邊界多項式擬合的 y 分 bin 數）)
- [ ] 新增 Measure 群組參數 (`ANCHOR_RATIO`, `LANE_WIDTH_HISTORY_LEN`)
- [ ] 新增 Smooth 群組參數 (`KALMAN_Q_OFFSET`, `KALMAN_R_OFFSET`, `KALMAN_Q_YAW`, `KALMAN_R_YAW`, `MAX_PREDICT_FRAMES`)
- [ ] 新增 Visualize 群組參數 (`COLOR_LEFT_BGR`, `COLOR_RIGHT_BGR`, `COLOR_CENTER_BGR`, `FONT_SCALE`)
- [ ] 設定合理的預設值，並確保只依賴標準函式庫 (無 OpenCV 副作用)
