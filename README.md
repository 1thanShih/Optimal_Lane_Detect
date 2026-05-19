# Optimal Lane Detect

這是一個為了處理複雜環境（如反光、斑駁路面、虛線）所設計的強健車道線辨識與追蹤系統。本專案整合了基於全域形態學修補的「浮動線合併算法 (Floating Line Resolution)」，並具備跨幀短暫記憶與卡爾曼濾波 (Kalman Filter) 平滑處理，以提供穩定的車輛中心偏移量 (Offset) 測量。

## 專案架構與檔案說明

核心的辨識管線 (Pipeline) 均位於 `lane_detect/` 目錄中，秉持高度模組化與資料不可變性 (Immutable Dataclasses) 的設計原則。

### 核心模組

* **`main.py`**
  系統的進入點 (Entry-point)。負責解析命令列參數 (CLI)、組裝管線元件、初始化攝影機或影片來源，並執行每一幀的迴圈。
* **`config.py`**
  存放所有可調整參數（Hyperparameters）的單一真相來源 (Single Source of Truth)。包含攝影機解析度、ROI 比例、形態學 Kernel 大小、追蹤器記憶幀數等。
* **`types.py`**
  定義整個管線中流通的所有資料結構 (Data Classes) 以及常數狀態碼。模組之間只能透過這些唯讀的資料結構溝通。

### 管線階段 (Pipeline Stages)

1. **`capture.py`**
   封裝 `cv2.VideoCapture`，提供即時影像 (`FrameSource`) 或靜態測試影像 (`FakeFrameSource`) 的擷取介面。
2. **`preprocess.py`**
   影像前處理模組。執行灰階轉換、高斯模糊、Otsu 自適應二值化以及形態學操作 (Open / Close)，產生未經破壞的全圖二值化遮罩。
3. **`detect.py`**
   輪廓尋找與修復模組。執行 `findContours` 並內建 **`resolve_floating_v4`** 演算法，能利用距離與擬合線交點將破碎的虛線與反光斷點「縫合」回主車道線上，最後再視面積進行 ROI 裁切。
4. **`tracker.py`**
   具備短暫記憶的車道線追蹤器。負責將偵測到的多條線段分類為「左車道」與「右車道」，在短暫遮蔽時會輸出記憶中上一幀的結果，確保輸出穩定。
5. **`measure.py`**
   車距與角度測量模組。在指定的測量基準線 (Anchor y) 附近取一帶狀區間，直接針對 Contour 遮罩內的像素點做 X 座標的平均 (`avg_x_in_band`)，計算出左、右車道線的位置以及車輛的中心偏移量 (Offset_px)。
6. **`smooth.py`**
   時間序列平滑器。提供卡爾曼濾波 (Kalman Filter) 或指數移動平均 (EMA)，用以消除單幀測量的抖動，並在沒有車道線時提供短暫的預測值。
7. **`visualize.py`**
   視覺化渲染模組。將原圖、ROI 框、左右車道色塊 (Contour polygons)、測量點、偏移箭頭與文字狀態疊合，產生最終的輸出影像。
8. **`fit.py`** *(目前已停用/備用)*
   提供二次曲線 (Quadratic Polynomial) 的擬合功能，目前為求對碎線段有極限的容錯率，主線已改為直接依賴 Contour 原生像素，此檔案保留作未來平滑曲線之擴充。

---

## ROI 裁切與車道線保留機制

本系統在處理車道線時，為避免畫面邊緣的綠色 ROI 框將轉彎或延伸至遠處的車道線硬生生切斷，預設採用了「**智慧拼接全圖輪廓**」的機制。您可以在 `config.py` 中透過調整參數來改變此行為：

* **`STRICT_ROI`**：
  * **`False`**：系統會保留全圖的實體連續性，不會提早套用 ROI 遮罩。`detect.py` 會掃描全圖輪廓，只要該輪廓有觸碰到 ROI 區域（下半部主輪廓），或是能透過演算法與主輪廓接合的「懸空輪廓」（ROI 框外的斷線），系統都會自動將其合併並**完整保留**。這也是為什麼您可能會在畫面上看到綠色 ROI 框「外面」的車道線也被抓取出來。此設計能大幅提升急轉彎時偏移量計算的穩定度。
  * **`True`**：啟用**嚴格 ROI 裁切**。在影像前處理 (`preprocess.py`) 階段就會立刻套用 ROI 遮罩，所有在綠色 ROI 多邊形框以外的像素都會被強制濾除（抹黑）。這適合嚴格限制系統視野的場景，但缺點是轉彎時車道線容易在 ROI 邊緣產生斷裂。

* **`ROI_POLYGON_RATIOS`**：
  定義 ROI 綠色框的形狀與範圍。採用 `(x_比例, y_比例)` 的座標點集合（逆時針方向）。預設為畫面的下半部（Y 軸從 `0.45` 延伸至 `1.0`）。

---


## 安裝方式

1. 確保系統已安裝 Python 3.8+。
2. 安裝依賴套件（強烈建議使用虛擬環境）：
   ```bash
   pip install -r requirements.txt
   ```

---

## 命令列使用方式 (CLI)

執行 `main.py` 作為 CLI 工具，支援攝影機直連、影片處理以及單張圖片測試等多種模式。

### 1. 攝影機模式 (Live Camera)
使用預設或指定的 USB 攝影機進行即時辨識。
```bash
python -m lane_detect.main --camera 0
```
*按 `q` 鍵可離開視窗。*

### 2. 影片模式 (Video File)
讀取本地端的影片檔並執行辨識管線。
```bash
python -m lane_detect.main --video ref/src.mp4
```

### 3. 單張圖片測試模式 (Image Verification)
用於精確調校演算法。會將同一張圖片重複送入管線多次（使 Smoother 脫離未初始化狀態），並可將最終結果存檔，不開啟 GUI 視窗。
```bash
python -m lane_detect.main --image tools/test_frame.png --save tools/output.png
```

### 其他通用參數
* `--log`: 在標準輸出 (stdout) 印出每一幀的 JSON Lines 日誌，包含時間戳記、偏移量與追蹤狀態，方便進行外部數據收集或串接 ROS。
* `--width` / `--height`: 強制覆寫攝影機的擷取解析度。
* `--image-frames`: 在圖片模式下，指定同一張圖片要被模擬送入管線的次數（預設為 5 次）。

## 運作架構圖

```text
FrameSource ─> Preprocess ─> Detect ─> Tracker ─> Measure ─> Smoother ─> Visualize
 (Capture)     (Binary)     (Merge)    (L/R)      (Offset)   (Filter)    (Render)
```
