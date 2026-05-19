# Plan: Lane Detection Implementation Plan

> 本檔對應 `spec.md`。任何超出 spec 範圍的工作都需要先更新 spec。

## 0. 流程總覽

```
[Camera] → capture → preprocess → detect (contours)
        → tracker (L/R split, memory) → fit (poly2)
        → measure (offset, yaw) → smooth (Kalman)
        → visualize → cv2.imshow
                    → stdout (per-frame line)
```

每一階段是一個 module，互相之間以 `dataclass` 傳遞中間結果，方便單元測試與後續替換。

---

## 1. 階段拆解（Phases）

### Phase A — 環境建置（venv + requirements）

**目標**：建立 `.venv` 並安裝相依，確認 OpenCV 可開啟 USB 相機。

- A1. 建立 `requirements.txt`：`opencv-python>=4.8`、`numpy>=1.24`、`filterpy>=1.4.5`、`pytest>=7`
- A2. 建立 `.venv` 並 `pip install -r requirements.txt`
- A3. 寫 `tools/check_camera.py`（一次性腳本，非套件成員）— 開啟 camera index 0，imshow 3 秒，確認硬體沒問題。

**Verify**：A3 能跑出畫面、`pytest --collect-only` 不報錯。

---

### Phase B — Pipeline 骨架（不做 CV，先打通流程）

**目標**：先建立 module 與 main loop 骨架，每個 module 回傳 placeholder，整條 pipeline 跑通才填內容。這樣可以早期暴露介面問題。

- B1. `config.py`：集中所有預設參數（解析度、ROI、anchor_ratio、min_contour_area、Kalman 參數、camera index）。
- B2. `capture.py`：`class FrameSource`，支援 `--camera N` 與 `--video path`。回傳 `(ok, frame_bgr)`。
- B3. `main.py`：CLI 解析 → 建立各 module → while loop（讀幀、丟給 pipeline、imshow、按 `q` 跳出）。
- B4. 各 module 寫成「直接 return None 或 passthrough」的 stub。
- B5. `dataclass` 定義：`Frame`, `LaneObservation`, `FitResult`, `MeasureResult`。

**Verify**：`python -m lane_detect.main` 能開窗顯示原始相機畫面、按 `q` 結束，沒有錯誤。

---

### Phase C — Preprocess（前處理穩定性，針對舊痛點 1）

**目標**：解決「車道線常常偵測不到 / 斷裂」。舊版單純 Otsu 在光線不均下容易斷。

- C1. 灰階。
- C2. 高斯模糊 `5×5`（去高頻雜訊）。
- C3. **自適應二值化**（`cv2.adaptiveThreshold`，`THRESH_BINARY_INV`，block_size ~ 25）— 比 Otsu 更耐光照不均。若實測 Otsu 效果更穩，可在 config 切換。
- C4. 形態學：`MORPH_OPEN` 去點狀雜訊 → `MORPH_CLOSE` 補小縫。
- C5. ROI 遮罩（先沿用舊版「下半部全寬」，預留梯形 ROI 介面）。
- C6. 單元測試：`test_preprocess.py` 用 fixture 圖（淺底深線）驗證輸出為預期非零 mask。

**Verify**：
- 在 video 模式下對 `src.mp4` 跑，產出的二值圖肉眼確認線段比舊版完整、斷裂減少。
- `pytest tests/test_preprocess.py` 全綠。

**風險**：自適應二值化 block_size 對效能與結果敏感 — 需在 PC 與樹莓派各跑一次比較。

---

### Phase D — Detect + Tracker（左右分類，沿用舊版好處）

**目標**：把 ROI 內的輪廓分成 left / right 兩組。

- D1. `findContours` + 過濾 `cv2.contourArea > min_area`。
- D2. `tracker.py` 沿用舊版 `LaneTracker` 的核心邏輯（前一幀 mask 重疊度比對 + 中心線左右分），但精簡：
   - 移除舊版的「浮動線三規則」（v4 的 `resolve_floating_v4`），在新版 ROI 內就解決，外面浮動線丟掉。
   - 保留 `no_left_count` / `no_right_count` 與 `max_memory_frames` 概念，作為「短暫遺失補償」。
- D3. 單元測試：以人造輪廓（兩條斜線）驗證分類正確。

**Verify**：video 模式下左右分類在連續 10 秒內無 L/R 互換。

**風險**：彎道時若一邊線壓到中線會被分錯 — 由 Phase E 多項式擬合後的「合理性檢查」回饋給 tracker 糾正。

---

### Phase E — Fit (poly2)（彎道處理，核心新功能）

**目標**：對左右輪廓內的點集擬合二次多項式 `x = a·y² + b·y + c`，提供曲線描述與 anchor 處切線。

- E1. 從 contour 點集取出 `(x, y)`。
- E2. `np.polyfit(y, x, deg=2)`，回傳 `coeffs = [a, b, c]`。
- E3. 計算 `x(y)` 與 `dx/dy(y)`（解析導數 `2ay + b`）。
- E4. 合理性檢查：擬合後在 ROI 上下邊界 `x` 不可超出畫面寬太多；曲率過大（|a| > a_max）視為失敗。
- E5. 單元測試：餵入已知拋物線取樣點 + 雜訊，驗證 `a, b, c` 誤差 < 閾值。

**Verify**：直線時 `|a|` 應 ≈ 0；用 fixture 的彎道圖測 `|a|` 落在合理範圍。

**風險**：點集集中在 y 的小區間時，擬合會病態 — 加入「點集 y 跨度 > min_span」檢查。

---

### Phase F — Measure（offset / yaw 計算）

**目標**：實作 spec §9 的公式，輸出 `MeasureResult`。

- F1. 計算 `x_left(car_y)`, `x_right(car_y)`。
- F2. `x_center = (x_left + x_right) / 2`，`offset_px = car_x - x_center`。
- F3. `slope = 0.5 * (dx_left/dy + dx_right/dy)`，`yaw_deg = degrees(atan(slope))`。
- F4. 單邊缺失：用最近 N 幀 lane width 估計另一邊。
- F5. 雙邊缺失：回傳 `status="none"`。
- F6. 單元測試：餵兩條已知多項式，驗證輸出。

**Verify**：`pytest tests/test_measure.py` 全綠，覆蓋四種 status 分支。

---

### Phase G — Smooth (Kalman / EMA)（穩定性，針對舊痛點 2）

**目標**：解決「偏移/角度數值跳動劇烈」。

- G1. 對 `offset_px` 與 `yaw_deg` 各跑一條 1D Kalman（位置-only 模型）。
- G2. Kalman 在 `status="none"` 時**不更新**，但 `predict` 仍輸出，並標 `predicted=True`，**最多沿用 0.5 秒**（預設 `max_predict_frames = 15 @ 30FPS`），超過則 reset。
- G3. EMA 作為備援，若 filterpy 在樹莓派裝不上可切換。
- G4. 單元測試：餵入有雜訊的合成序列，驗證平滑後 std 降低。

**Verify**：30 幀直線 std ≤ 5 px、彎道 std ≤ 10 px（spec 成功標準 4）。

---

### Phase H — Visualize（畫面註記）

**目標**：把 `MeasureResult` + 擬合曲線疊印到 frame 上。

- H1. 繪製左（紅）右（藍）擬合曲線（用 `cv2.polylines`，從 ROI 上邊到下邊取多點）。
- H2. ROI 框、anchor 點、車道中心點、量測線、修正箭頭（沿用舊版繪法）。
- H3. 文字疊印：`offset`, `yaw`, `status`，狀態為 `predicted` 時顏色變黃。
- H4. 「no lane detected」字串置於畫面中央偏下。

**Verify**：肉眼檢查每種 status 下畫面顯示是否符合 spec §8。

---

### Phase I — Main + CLI + stdout 輸出

**目標**：組裝所有 module，提供 CLI 與 per-frame stdout。

- I1. `argparse`：`--camera`, `--video`, `--log`, `--width`, `--height`。
- I2. main loop 每幀組裝 pipeline、imshow、按 `q` 退出。
- I3. `--log` 開啟時，每幀印一行 `JSON Lines` 到 stdout（`{"t": 1234.56, "offset_px": -3.2, "yaw_deg": 1.5, "status": "ok"}`）。
- I4. FPS 計數疊在畫面右上。

**Verify**：在 PC 連 webcam 跑 60 秒不崩、FPS ≥ 30、按 `q` 乾淨退出。

---

### Phase J — 樹莓派移植（規劃，不在本階段實作）

**目標**：保留可移植性，但實作可延後到使用者拿到 Pi 後再做。

- J1. 在 Pi 上建 venv、安裝 `requirements.txt`（注意 `opencv-python` 在 Pi 可能要改 `opencv-python-headless` + 系統包）。
- J2. 量測實機 FPS；若 < 15 FPS，降解析度到 480×360 或減小 block_size。
- J3. `filterpy` 若無法安裝 → 切到 EMA fallback。

---

## 2. 階段依賴圖

```
A ──→ B ──→ C ──→ D ──→ E ──→ F ──→ G ──→ H ──→ I ──→ J
                                  └─→ (D 的合理性回饋)
```

C 與 D 在 Phase B 骨架打通後可並行（不同檔案）。但建議仍按順序，因為 D 需要 C 的 binary 輸出。

---

## 3. 風險與緩解

| 風險 | 影響 | 緩解 |
|---|---|---|
| 自適應二值化在不同光線下 block_size 需重調 | 中（影響辨識） | `config.py` 暴露；在 spec §10 列為 open question；提供 `--otsu` fallback |
| 樹莓派上 30 FPS 達不到 | 中（影響成功標準） | spec §8 已設「最低 15 FPS」；可降解析度、改 EMA |
| Kalman 在偵測短暫失效時過度信任預測 → 撞牆 | 高（控制端安全） | 最多預測 15 幀（0.5 秒）就 reset，status 明示 `predicted` |
| 二次擬合在點集 y 跨度太小時病態 | 中 | 加 min_span 檢查；不通過就回傳擬合失敗 |
| 舊版 `LaneTracker` 在新 ROI 形態下表現不同 | 中 | 保留 `tests/fixtures/` 對照圖；任何 tracker 改動要過 regression |

---

## 4. 驗證檢查點（每階段做完都要過）

每個 Phase 完成後，依下列順序驗證：

1. **單元測試**：該階段對應的 `tests/test_*.py` 全綠。
2. **整合冒煙**：`python -m lane_detect.main --video src.mp4` 跑 10 秒不崩。
3. **目視**：開啟 `cv2.imshow` 視窗，畫面顯示符合該 Phase 的階段目標。
4. **效能抽樣**：在 PC 上看 FPS 是否仍 ≥ 30。

---

## 5. Spec → Plan Coverage 對照表

| Spec §8 Success Criteria | 在 Plan 中由哪一 Phase 完成 |
|---|---|
| 1. 基本功能（imshow 60 秒不崩） | Phase I |
| 2. 效能 PC ≥ 30 FPS、Pi ≥ 15 FPS | Phase I（PC）、Phase J（Pi） |
| 3. 彎道處理 二次擬合 | Phase E |
| 4. 穩定性（std 限制 + N/A 行為） | Phase G + Phase F |
| 5. 可移植性（`python -m`、跨平台 requirements） | Phase A + Phase I |
| 6. 可測試性（pytest 覆蓋率 ≥ 80%） | Phase C, E, F, G 的 test_*.py |

每一條 spec 成功標準都有對應 Phase；plan 沒有引入超出 spec 的新功能。

---

## 6. 下一步

待使用者**核可本 spec 與 plan**之後，從 Phase A 開始實作：

1. 建立 `.venv` + `requirements.txt`
2. 建立 `lane_detect/` 套件骨架
3. 依 Phase B → I 順序推進，每 Phase 完都先過驗證再進下一階段

⚠️ 若有任何項目（特別是 spec §10 Open Questions）需要在實作前先確認，請告知。
