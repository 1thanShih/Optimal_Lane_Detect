# Task: visualize.py

- [ ] 建立 `lane_detect/visualize.py` 檔案
- [ ] 實作 `render(inputs: RenderInputs, cfg: Config) -> np.ndarray` 函式
- [ ] 建立原始 `frame.bgr` 的副本以避免直接修改輸入資料
- [ ] 繪製 ROI 多邊形框 (半透明填充或線條)
- [ ] 若車道線有效或預測中，繪製車道線標記區域：
  - 優先路徑：若 `fit.{left,right}_poly_lo` 與 `fit.{left,right}_poly_hi` 皆不為 None，從 `y_span` 的 `y_min` 到 `y_max` 取 ~30 點，組成封閉多邊形（沿 lo 邊向下 → 沿 hi 邊向上），以 `cv2.fillPoly` 填半透明色並以 `cv2.polylines` 描邊（左紅、右藍）
  - 退回路徑：若邊界多項式為 None（例如邊界擬合失敗），改用中心線 `left_poly`/`right_poly` 以 `cv2.polylines` 繪製單條線
- [ ] 繪製車道中心點、anchor 點 (`car_x`, `car_y`)，並劃出對應的 offset 連線
- [ ] 在畫面適當位置疊印文字資訊：`offset`, `yaw`, `fps`
- [ ] 根據 `smooth` 的 status 決定文字顯示狀態：
      - `"predicted"` 時文字變為黃色
      - `"none"` 時中央顯示大字 `"no lane detected"`
- [ ] 確保模組內不呼叫 `cv2.imshow` 等副作用函式
