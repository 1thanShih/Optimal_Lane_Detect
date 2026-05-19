# Spec: Lane Detection for TurtleBot (Lane_Detect)

> 本文件為「需求文件」(Specification)。撰寫先於程式碼。任何實作前若需求變動，先修改本文件再修改程式碼。

---

## 1. Objective（目標）

打造一個基於 Python + OpenCV 的**即時車道線辨識**程式，輸入為「USB 外接相機的即時畫面」，輸出為「疊印車道線標註的即時顯示視窗」並計算下列量測值：

1. **Offset (px)** — 車輛 anchor 點（畫面中央下方）與車道中心線的水平像素距離。正值代表車輛偏右、負值代表車輛偏左。
2. **Yaw (deg)** — 車輛前進方向相對於車道中線在 anchor 處之切線方向的偏航角。正值代表車頭偏右、負值代表車頭偏左。

本專案**僅實作辨識與量測**，不實作任何馬達控制或運動規劃。本階段量測結果以 `stdout` 與畫面註記輸出，後續若要對接控制端可在 `output` 模組擴充 socket / ROS。

### 使用者背景

- 使用者目標：在小型 TurtleBot 上實作良好的車道置中效果。
- 使用者自評：不了解車道辨識相關理論，需要文件與程式同步推進。
- 既有素材：舊版單檔 `lane_detection_HGL_v2.py`（影片版本），主要邏輯包含 ROI、Otsu 二值化、輪廓追蹤、左右分類、offset 量測。實際使用時主要痛點為：
  - 車道線常常偵測不到 / 斷裂
  - 偏移 / 角度數值跳動劇烈或不準

新版必須直接針對上述兩類痛點改善。

---

## 2. Tech Stack（技術選型）

- **語言**：Python 3.11
- **環境**：`.venv`（隨專案根目錄建立）
- **核心套件**：
  - `opencv-python` 4.x — 影像 I/O、預處理、繪圖
  - `numpy` — 數值運算
  - `filterpy`（或自寫 1D Kalman）— 時間平滑
- **不使用**：
  - 任何深度學習框架（torch / tensorflow）
  - 任何僅在 PC 可用、無樹莓派支援的套件（例如桌面化 IDE 工具）

### 平台與移植

- **第一階段（PC, Windows）**：開發、調參、視覺化 debug。
- **第二階段（樹莓派, Linux ARM）**：移植部署。本 spec 的選型已避免 PC-only 套件。

---

## 3. Commands（執行命令）

> 假設 `cwd` 為專案根目錄 `Lane_Detect/`。

```
# 建立 venv（首次）
python -m venv .venv

# 啟用 venv (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 啟用 venv (Linux / 樹莓派)
source .venv/bin/activate

# 安裝相依
pip install -r requirements.txt

# 執行（預設 camera index 0）
python -m lane_detect.main

# 執行（指定 camera index、輸出 log 開啟）
python -m lane_detect.main --camera 0 --log

# 執行（離線測試用：以影片代替相機）
python -m lane_detect.main --video src.mp4
```

---

## 4. Project Structure（目錄結構）

```
Lane_Detect/
├── .venv/                       # 本機 venv（不進版控）
├── requirements.txt             # pip 相依清單
├── spec.md                      # 本文件
├── plan.md                      # 實作計畫
├── lane_detect/                 # 主程式套件
│   ├── __init__.py
│   ├── main.py                  # CLI 入口；組裝 pipeline、主迴圈
│   ├── config.py                # 所有可調參數（單一來源）
│   ├── capture.py               # USB camera / video file 讀取
│   ├── preprocess.py            # 灰階、模糊、二值化、形態學、ROI
│   ├── detect.py                # 輪廓 → 左右分類（沿用 tracker 概念）
│   ├── fit.py                   # 二次多項式擬合 x = a·y² + b·y + c
│   ├── measure.py               # offset / yaw 計算
│   ├── smooth.py                # Kalman / EMA 濾波
│   ├── visualize.py             # 在 frame 上繪製結果
│   └── tracker.py               # 跨幀記憶（左右一致性、遺失計數）
├── tests/                       # 單元測試
│   ├── __init__.py
│   ├── test_preprocess.py
│   ├── test_fit.py
│   ├── test_measure.py
│   └── fixtures/                # 測試用 frame 圖片
└── lane_detection_HGL_v2.py     # 舊版（保留作為參考，未來可移除）
```

---

## 5. Code Style（程式碼風格）

- **註解、docstring、變數命名一律使用英文**。
- **模組職責單一**：每個模組只負責 pipeline 的一個階段，不直接讀寫 OpenCV display / camera（測試時可被替換）。
- **型別註記**：所有 public function 加上 `typing` 標註。
- **資料容器**：使用 `dataclass` 表示一個 frame 的中間結果（如 `LaneObservation`、`MeasureResult`），避免散落的字典。

範例風格片段：

```python
# lane_detect/measure.py
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class MeasureResult:
    """Per-frame measurement at the car anchor point.

    Attributes:
        offset_px: horizontal pixel offset; positive = car right of lane center.
        yaw_deg:   yaw angle in degrees; positive = car heading right of lane.
        status:    one of {"ok", "left_only", "right_only", "none"}.
    """
    offset_px: Optional[float]
    yaw_deg: Optional[float]
    status: str


def measure_at_anchor(left_poly, right_poly, anchor_y: int, car_x: int) -> MeasureResult:
    """Compute offset and yaw at the car anchor row.

    The lane center at row y is (left(y) + right(y)) / 2.
    Yaw is derived from the average tangent slope dx/dy of the two polynomials
    evaluated at anchor_y.
    """
    ...
```

---

## 6. Testing Strategy（測試策略）

- **框架**：`pytest`
- **存放位置**：`tests/`，與套件 `lane_detect/` 同層。
- **必要單元測試**（針對純運算函式，不需相機）：
  - `test_preprocess.py` — 餵入固定圖片，驗證二值化、ROI、形態學結果為預期遮罩。
  - `test_fit.py` — 餵入已知拋物線點集，驗證 `fit_poly2` 回傳係數誤差在閾值內。
  - `test_measure.py` — 餵入兩條已知多項式，驗證 offset / yaw 公式正確（含邊界：單邊缺失、完全缺失）。
- **整合測試**：以 `--video <已知檔>` 方式跑舊版的 `src.mp4`（若使用者提供），目視確認軌跡平滑且不跳動。
- **覆蓋率**：純運算模組（`preprocess`, `fit`, `measure`, `smooth`）目標 ≥ 80%。`capture`, `visualize` 模組不要求覆蓋率（含硬體 / GUI 副作用）。

---

## 7. Boundaries（邊界）

### Always（必做）

- 在進入主迴圈前先確認 venv 已啟用、`requirements.txt` 已安裝。
- 每幀都記錄 `status` 欄位（`ok` / `left_only` / `right_only` / `none`），不可以靜默地輸出錯誤值。
- 所有 magic number（ROI 比例、最小面積、Kalman Q/R 等）都放在 `config.py`。
- 「車道完全不見」時，畫面顯示 `"no lane detected"`，offset / yaw 為 `N/A`，不沿用上一幀（明確策略，避免錯誤的平滑外推）。
- 程式碼註解 / 變數 / docstring 必須為英文。

### Ask First（事先詢問）

- 加入任何**新外部相依**（不在 `requirements.txt` 中的套件）。
- 修改 ROI 預設值、anchor 位置、Kalman 狀態維度等會改變量測語意的設定。
- 加入「輸出協定」（socket / ROS / 檔案），目前 spec 僅要求 stdout + 畫面。
- 啟用任何形式的深度學習模型。

### Never（禁止）

- 將相機 / GUI 副作用混在 `preprocess` / `fit` / `measure` / `smooth` 模組內。
- 在無偵測時擅自輸出「猜測值」而不標註 `status`。
- 為了通過測試而修改 fixture 影像（測試應該揭露問題、不是配合實作）。
- 直接編輯 `lane_detection_HGL_v2.py`（舊版為參考用，鎖定不動）。

---

## 8. Success Criteria（成功標準）

可量測、可驗收的條件：

1. **基本功能**
   - 在 PC（Windows）上以一般 USB webcam 為輸入，可開啟 `cv2.imshow` 視窗並穩定運行 ≥ 60 秒不崩潰。
   - 視窗中可見：左車道線標記區域（紅色填色）、右車道線標記區域（藍色填色）、ROI 框、車輛 anchor 點、車道中心點、量測線、文字疊印（含 offset、yaw、status）。若邊界多項式無效則退回繪製單條中心線。

2. **效能**
   - 解析度 640×480 時，PC 平均處理 FPS ≥ 30。
   - 樹莓派 4B（Linux ARM）部署後，平均處理 FPS ≥ 30（如不可達須回頭調整解析度或預處理，本標準視實機而定，**最低不可低於 15**）。

3. **彎道處理**
   - 對於曲率半徑 ≥ 50 cm 的彎道，左右車道線可成功擬合為二次曲線並繪製。
   - 在彎道中 anchor 處的 yaw 角度定義為「車頭方向（畫面垂直軸）」與「車道中線在 anchor 處切線方向」的夾角。

4. **穩定性（針對舊版痛點）**
   - 接續 30 幀的 offset 標準差 ≤ 5 px（直線時）、≤ 10 px（彎道時）。
   - 偵測失敗（單邊或雙邊）時，畫面**不顯示亂跳的數值**，而是進入 `N/A` 並顯示對應狀態文字。
   - 在連續 ≤ 0.5 秒的短暫遮蔽下，Kalman 平滑後的數值仍維持合理（但 status 仍須標示 `predicted`）。

5. **可移植性**
   - 程式碼以 `python -m lane_detect.main` 形式入口，不依賴 IDE。
   - `requirements.txt` 在 Windows 與 Linux ARM (樹莓派 OS bookworm 以後) 皆可 `pip install`。

6. **可測試性**
   - `pytest` 可在 venv 下一鍵跑完所有單元測試。
   - 純運算模組單元測試覆蓋率 ≥ 80%。

---

## 9. Measurement Definitions（量測定義）

> 這一節是新增的，避免後續對 anchor / offset / yaw 出現歧義。

- 取畫面寬 `W`、高 `H`。
- **Anchor 點**：`(car_x, car_y) = (W/2, H * anchor_ratio)`，`anchor_ratio` 預設 0.85（畫面下方靠近車頭處）；於 `config.py` 暴露。
- **車道擬合**：對左右車道輪廓在 ROI 內的點集，使用 `numpy.polyfit(y, x, 2)` 擬合成 `x_left(y) = aL·y² + bL·y + cL`，`x_right(y)` 同理。
- **車道中心線**：`x_center(y) = (x_left(y) + x_right(y)) / 2`。
- **Offset**：`offset_px = car_x - x_center(car_y)`。
- **Yaw**：以 `dx/dy` 為斜率，於 `y = car_y` 處計算 `slope = 0.5 * (dx_left/dy + dx_right/dy)`；`yaw_deg = degrees(arctan(slope))`。
- **單邊缺失**：使用前 N（預設 30）幀觀測到的有效 lane width 估計另一邊；status 標 `left_only_estimated` / `right_only_estimated`。
- **雙邊缺失**：output 為 `N/A`，status = `none`，畫面文字 `"no lane detected"`。

---

## 10. Open Questions（未決問題）

下列項目目前以**預設值**進入 plan，若使用者後續有具體需求需在 plan 階段或實作前再確認：

1. 相機解析度預設：目前定 `640×480 @ 30 FPS`。若實際相機支援的最低解析度不同需調整。
2. `anchor_ratio` 預設 0.85；是否要根據實際 TurtleBot 上相機俯角調整，需實機後再校。
3. ROI 多邊形目前沿用舊版「畫面下半部全寬」；待實際畫面確定後可改為梯形 ROI 以排除側邊雜訊。
4. Kalman 維度：本 spec 預設 1D Kalman 對 `offset` 與 `yaw` 各跑一條。若實機後仍跳動可升級為 2D（位置 + 速率）。
5. 是否需要 record video 同步存檔（debug 用）— 目前 spec 不要求；可作為將來 `--record` 旗標延伸。

---

## 11. References（參考）

- 舊版程式：`lane_detection_HGL_v2.py`（影片版本，contour-based）— 用作 baseline 與 regression 對比。
