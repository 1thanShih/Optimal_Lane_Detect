# Design: Lane Detection Module Design (Lane_Detect)

> 本文件對應 `doc/spec.md` 與 `doc/plan.md`，描述 **模組設計層級** 的決策：dataclass 結構、模組之間的介面契約、錯誤處理與邊界情境。
> 任何違反本文件的實作要先回頭修文件，再修程式碼（與 spec/plan 同規則）。

---

## 0. 文件目的與閱讀方式

本文件回答三個問題：

1. **資料怎麼在 pipeline 中流動？** → §1 系統總覽 + §2 Dataclass 結構定義
2. **每個 module 對外暴露什麼、不暴露什麼？** → §3 模組介面契約
3. **失敗、邊界、跨幀狀態怎麼處理？** → §4 錯誤處理與邊界

閱讀順序建議：§1 → §2 → §3（挑要實作的 module 看）→ §4。撰寫單元測試前必讀對應模組的 §3 與 §4。

文件中所有 *識別字（identifier）*、*欄位名稱*、*status 列舉值* 一律英文，與 spec §5 一致。

---

## 1. 系統總覽

### 1.1 Pipeline 資料流

```mermaid
flowchart LR
    Cam([USB Camera / Video File])
    Cam --> Cap[capture.FrameSource]
    Cap -- FrameContext --> Pre[preprocess.process]
    Pre -- PreprocessResult --> Det[detect.find_lane_contours]
    Det -- RawDetection --> Trk[tracker.LaneTracker.update]
    Trk -- LaneObservation --> Fit[fit.fit_lanes]
    Fit -- FitResult --> Mea[measure.measure_at_anchor]
    Mea -- MeasureResult --> Smo[smooth.LaneSmoother.update]
    Smo -- SmoothResult --> Viz[visualize.render]
    Viz --> Show([cv2.imshow])
    Smo --> Log([stdout JSON Lines])
```

每一個箭頭都是「一個 dataclass」。不允許在箭頭之外用全域變數或 module-level mutable 狀態傳遞資訊。

### 1.2 模組依賴圖

```mermaid
flowchart TD
    main[main.py]
    cfg[config.py]
    cap[capture.py]
    pre[preprocess.py]
    det[detect.py]
    trk[tracker.py]
    fit[fit.py]
    mea[measure.py]
    smo[smooth.py]
    viz[visualize.py]

    main --> cap
    main --> pre
    main --> det
    main --> trk
    main --> fit
    main --> mea
    main --> smo
    main --> viz
    main --> cfg

    cap --> cfg
    pre --> cfg
    det --> cfg
    trk --> cfg
    fit --> cfg
    mea --> cfg
    smo --> cfg
    viz --> cfg
```

**唯一被允許跨模組 import 的對象是 `config`**。所有 pipeline 階段模組（capture/preprocess/detect/tracker/fit/measure/smooth/visualize）**彼此不互相 import**；它們只透過 dataclass 互通。`main.py` 是唯一的組裝者。

這條規則使得：

- 任一階段都可以單獨被 mock 或被替換（例如把 `fit` 換成不同擬合演算法）。
- 單元測試可以只匯入 `lane_detect.fit` 而不會把 OpenCV camera 副作用一起拉進來。

### 1.3 模組獨立性原則

| 原則 | 含義 | 違反的代價 |
|---|---|---|
| **單向依賴** | 資料流是 capture → … → visualize，沒有反向依賴 | 反向依賴會讓上游模組無法獨立測試 |
| **Dataclass-only 介面** | 模組之間只用 §2 定義的 dataclass 傳遞資料 | 隱性 dict / tuple 介面會在重構時靜默崩壞 |
| **無共享可變狀態** | 跨幀狀態（tracker / smooth）封裝在 class instance 內，由 `main.py` 持有 | module-level 變數會讓多執行緒、多相機部署不可行 |
| **OpenCV 副作用集中** | `cv2.VideoCapture` 只在 `capture`，`cv2.imshow` 只在 `main`，繪圖只在 `visualize` | 副作用分散會讓無頭環境（樹莓派、CI）測試失敗 |

---

## 2. Dataclass 結構定義

所有 dataclass 集中放在 `lane_detect/types.py`（**新增**，spec §4 結構樹中沒列；此處明確收斂）。所有模組從 `lane_detect.types` 匯入；不重複定義。

```python
# lane_detect/types.py
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np
```

### 2.1 FrameContext

由 `capture` 產生，是 pipeline 中所有後續模組的「上下文錨點」：每一幀都帶有相同的 `frame_idx` 與 `timestamp`，方便 log 對齊。

```python
@dataclass(frozen=True)
class FrameContext:
    bgr: np.ndarray          # shape (H, W, 3), dtype uint8
    timestamp: float         # monotonic seconds since pipeline start
    frame_idx: int           # 0-based, monotonically increasing
    width: int               # == bgr.shape[1]
    height: int              # == bgr.shape[0]
```

**不變式**：

- `bgr.shape == (height, width, 3)` 且 `bgr.dtype == np.uint8`
- `frame_idx >= 0`，且在一條 pipeline 中嚴格遞增
- `frozen=True`：FrameContext 一旦建立就不可改（防止下游模組偷偷修改像素）

### 2.2 PreprocessResult

由 `preprocess` 產生。包含中間影像供 visualize debug 使用。

```python
@dataclass(frozen=True)
class PreprocessResult:
    gray: np.ndarray         # shape (H, W), dtype uint8 (after blur)
    binary: np.ndarray       # shape (H, W), dtype uint8, values in {0, 255}
    roi_mask: np.ndarray     # shape (H, W), dtype uint8, values in {0, 255}
    masked_binary: np.ndarray  # binary AND roi_mask, same shape/dtype
```

**不變式**：

- 四個欄位 shape 都等於來源 `FrameContext.bgr` 的 `(H, W)`
- `binary`、`roi_mask`、`masked_binary` 只有 0 與 255 兩種值（不是 0/1，避免後續 cv2 binary 操作誤解）

### 2.3 RawDetection

由 `detect` 產生，是 `tracker` 的輸入。**未分左右**，只是「ROI 內所有通過面積過濾的輪廓」。

```python
@dataclass(frozen=True)
class RawDetection:
    contours: List[np.ndarray]  # each contour: shape (N_i, 1, 2), dtype int32 (OpenCV format)
    areas: List[float]          # parallel list; areas[i] == cv2.contourArea(contours[i])
```

**不變式**：

- `len(contours) == len(areas)`
- 所有 `areas[i] >= config.MIN_CONTOUR_AREA`（過濾已在 detect 內完成）
- 若無任何 contour 通過過濾，兩個 list 都為空（不是 None）

### 2.4 LaneObservation

由 `tracker` 產生。左右已分類，並帶有「跨幀記憶」狀態。

```python
@dataclass(frozen=True)
class LaneObservation:
    left_points: Optional[np.ndarray]   # shape (N_L, 2), dtype int32, columns = (x, y), or None
    right_points: Optional[np.ndarray]  # shape (N_R, 2), dtype int32, or None
    left_source: str                     # one of {"detected", "memory", "missing"}
    right_source: str                    # same
    frames_left_missing: int             # consecutive frames left was not detected (>=0)
    frames_right_missing: int            # same for right
```

**`*_source` 列舉語意**：

| 值 | 意義 | 對應條件 |
|---|---|---|
| `"detected"` | 本幀直接偵測到 | tracker 從 `RawDetection` 找到對應 contour |
| `"memory"` | 本幀沒看到，但仍在 `max_memory_frames` 內，使用上一次的 contour 點集 | `frames_*_missing > 0 AND <= max_memory_frames` |
| `"missing"` | 完全失去；對應 `*_points = None` | `frames_*_missing > max_memory_frames` 或從未偵測 |

**不變式**：

- `left_source == "missing"` ⇔ `left_points is None`（右側同理）
- `frames_left_missing == 0` ⇔ `left_source == "detected"`

### 2.5 FitResult

由 `fit` 產生。對左右各嘗試擬合 `x = a·y² + b·y + c`。

```python
@dataclass(frozen=True)
class FitResult:
    left_poly: Optional[np.ndarray]    # shape (3,), dtype float64, [a, b, c] for x = a*y**2 + b*y + c
    right_poly: Optional[np.ndarray]   # same
    left_valid: bool
    right_valid: bool
    left_y_span: Optional[Tuple[int, int]]    # (y_min, y_max) of source points used
    right_y_span: Optional[Tuple[int, int]]
    left_reject_reason: Optional[str]         # None if valid; else one of REJECT_REASONS (see §4.2)
    right_reject_reason: Optional[str]
    # Lane-marking boundary polys (for filled-region visualization).
    # Derived from per-y-bin min_x / max_x of the contour points.
    # None when the corresponding side is invalid or bins are insufficient.
    left_poly_lo: Optional[np.ndarray]   # shape (3,), lower-x edge of left lane marking
    left_poly_hi: Optional[np.ndarray]   # shape (3,), higher-x edge of left lane marking
    right_poly_lo: Optional[np.ndarray]  # shape (3,), lower-x edge of right lane marking
    right_poly_hi: Optional[np.ndarray]  # shape (3,), higher-x edge of right lane marking
```

**不變式**：

- `left_valid == True` ⇔ `left_poly is not None AND left_reject_reason is None`
- 若上游 `LaneObservation.left_points is None`，則 `left_valid = False AND left_reject_reason = "no_points"`
- `left_poly_lo is None` ⇔ `left_poly_hi is None`（兩者一起有或一起無）
- `left_poly_lo` 與 `left_poly_hi` 僅供 visualize 填色，不用於 measure/smooth；`left_valid == False` 時兩者均為 `None`
- 對所有 y ∈ `left_y_span`：`left_poly_lo(y) ≤ left_poly(y) ≤ left_poly_hi(y)`（軟性約束，可能因擬合誤差略有偏差）

### 2.6 MeasureResult

由 `measure` 產生。是「人類關心的數值」第一次出現的地方。

```python
@dataclass(frozen=True)
class MeasureResult:
    offset_px: Optional[float]   # signed pixels; positive = car right of lane center
    yaw_deg: Optional[float]     # signed degrees; positive = car heading right
    status: str                  # see §4.1
    lane_width_used: Optional[float]   # px; only set when single-side estimation kicked in
    anchor_y: int                # echo of config; for visualize convenience
    car_x: int                   # echo of config
```

### 2.7 SmoothResult

由 `smooth` 產生。把 `MeasureResult` 經過 Kalman / EMA 後再對外。

```python
@dataclass(frozen=True)
class SmoothResult:
    offset_px: Optional[float]
    yaw_deg: Optional[float]
    status: str                  # same enum as MeasureResult, possibly upgraded (see §4.1)
    predicted: bool              # True if filter is in "predict-only" mode this frame
    predict_streak: int          # consecutive predicted frames (0 if not predicted this frame)
```

**status 升級規則**（詳見 §4.1）：

- 上游 `MeasureResult.status == "none"` 且 smoother 仍在 predict 容忍範圍內 → `SmoothResult.status = "predicted"`, `predicted = True`
- 上游 `status == "none"` 且超過 `max_predict_frames` → `SmoothResult.status = "none"`, `predicted = False`（filter 已 reset）

### 2.8 RenderInputs

由 `main.py` 在 visualize 前組裝。**這是 visualize 唯一的入口參數**，避免 visualize 函數簽章爆炸。

```python
@dataclass(frozen=True)
class RenderInputs:
    frame: FrameContext
    preprocess: PreprocessResult
    observation: LaneObservation
    fit: FitResult
    measure: MeasureResult
    smooth: SmoothResult
    fps: float
```

visualize 可以從中取得它要畫的所有資訊；測試 visualize 時也可以餵入假的 dataclass 而不需要真的 pipeline。

---

## 3. 模組介面契約

每個 module 的子章節結構統一為：

> **職責** / **輸入** / **輸出** / **前置條件** / **後置條件** / **允許依賴** / **禁止依賴** / **測試替身策略**

### 3.1 `config`

- **職責**：集中所有可調參數（spec §7「Always」要求）。是唯一被允許跨模組 import 的模組。
- **輸入**：無（或環境變數 / CLI 旗標，後者由 `main` 解析後改寫 config 屬性）。
- **輸出**：module-level 常數或 `@dataclass(frozen=True)` 形式的 `Config` 物件。
- **前置條件**：在任何 pipeline 模組被使用前必須完成載入。
- **後置條件**：載入後其值在一個 pipeline run 內不變（CLI 覆寫只在啟動時發生一次）。
- **允許依賴**：標準函式庫。
- **禁止依賴**：`numpy`、`cv2` 以外的重型套件；任何 pipeline 模組。
- **測試替身策略**：測試可建立一個臨時 `Config` 實例傳入，**不要** monkey-patch module attribute（會跨測試污染）。

預期參數至少涵蓋（與 plan.md 對應）：

| 群組 | 參數 | 用途 |
|---|---|---|
| Capture | `CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT`, `TARGET_FPS` | 相機開啟與目標解析度 |
| Preprocess | `BLUR_KERNEL`, `ADAPTIVE_BLOCK_SIZE`, `ADAPTIVE_C`, `USE_OTSU_FALLBACK`, `MORPH_OPEN_KERNEL`, `MORPH_CLOSE_KERNEL`, `ROI_POLYGON_RATIOS` | 二值化、形態學、ROI |
| Detect | `MIN_CONTOUR_AREA` | 輪廓過濾 |
| Tracker | `MAX_MEMORY_FRAMES`, `OVERLAP_IOU_THRESHOLD` | 跨幀記憶 |
| Fit | `POLY_DEGREE` (=2), `MIN_Y_SPAN`, `MAX_ABS_A`, `EDGE_Y_BINS` (=20) | 擬合合理性；EDGE_Y_BINS 為邊界多項式的 y 分 bin 數 |
| Measure | `ANCHOR_RATIO` (=0.85), `LANE_WIDTH_HISTORY_LEN` (=30) | offset/yaw 與單邊補償 |
| Smooth | `KALMAN_Q_OFFSET`, `KALMAN_R_OFFSET`, `KALMAN_Q_YAW`, `KALMAN_R_YAW`, `MAX_PREDICT_FRAMES` (=15) | 平滑與預測容忍 |
| Visualize | `COLOR_LEFT_BGR`, `COLOR_RIGHT_BGR`, `COLOR_CENTER_BGR`, `FONT_SCALE` | 顏色與字型 |

### 3.2 `capture`

- **職責**：抽象「畫面來源」，無論是 USB 相機或影片檔。
- **輸入**：`Config` + 啟動參數（camera index 或 video path）。
- **輸出**：`Iterator[FrameContext]`（建議用 generator）。
- **前置條件**：來源可開啟；若失敗，**在 `__init__` 階段** raise `RuntimeError`，不要在第一次 `next()` 才報。
- **後置條件**：每次產出一個 `FrameContext`，`frame_idx` 嚴格 +1，`timestamp` 單調遞增。
- **允許依賴**：`cv2`、`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組。
- **測試替身策略**：提供一個 `FakeFrameSource`（測試用，餵入預先準備的圖片 list）滿足相同介面，讓 `main` 在離線模式也能被驅動。

API 形式：

```python
class FrameSource:
    def __init__(self, source: int | str, cfg: Config) -> None: ...
    def __iter__(self) -> "FrameSource": ...
    def __next__(self) -> FrameContext: ...     # raises StopIteration when ended
    def close(self) -> None: ...                # release cv2.VideoCapture
```

### 3.3 `preprocess`

- **職責**：把彩色影像轉為「乾淨的左/右車道線二值遮罩」。
- **輸入**：`FrameContext`、`Config`。
- **輸出**：`PreprocessResult`。
- **前置條件**：`FrameContext` 不變式成立（§2.1）。
- **後置條件**：`PreprocessResult` 不變式成立（§2.2）；不修改輸入 `bgr`。
- **允許依賴**：`cv2`、`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組。
- **測試替身策略**：純函式，無狀態 → 直接以 fixture 圖（`tests/fixtures/*.png`）測 input/output 對應關係。

API 形式（一個 public 函式）：

```python
def process(frame: FrameContext, cfg: Config) -> PreprocessResult: ...
```

子步驟（plan §C）：grayscale → Gaussian blur → adaptive threshold（fallback 到 Otsu，由 `cfg.USE_OTSU_FALLBACK` 控制） → MORPH_OPEN → MORPH_CLOSE → ROI mask AND。

### 3.4 `detect`

- **職責**：從二值遮罩中抓出所有候選輪廓並做面積過濾。**不分左右**。
- **輸入**：`PreprocessResult`、`Config`。
- **輸出**：`RawDetection`。
- **前置條件**：`PreprocessResult.masked_binary` 非空。
- **後置條件**：`RawDetection` 不變式成立（§2.3）。
- **允許依賴**：`cv2`、`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組（特別是不要直接呼叫 tracker）。
- **測試替身策略**：純函式 → 用人造二值圖（兩條斜線）測能否抓到正確數量的 contour。

API 形式：

```python
def find_lane_contours(pre: PreprocessResult, cfg: Config) -> RawDetection: ...
```

### 3.5 `tracker`

- **職責**：把 `RawDetection` 內的輪廓**分成左 / 右**，並維護「短暫遺失補償」狀態。詳細狀態機見 §4.3。
- **輸入**：`RawDetection`（本幀）、`Config`、**內部狀態**（class instance fields）。
- **輸出**：`LaneObservation`。
- **前置條件**：第一次呼叫前 instance 應為 fresh（fields 預設）。
- **後置條件**：`LaneObservation` 不變式成立（§2.4）；instance 內部狀態已更新到「本幀為新基準」。
- **允許依賴**：`numpy`、`config`、`types`。**注意不依賴 `cv2`**：tracker 只處理已抽出的點集，影像操作留在 detect。
- **禁止依賴**：其他 pipeline 模組。
- **測試替身策略**：以一個假的 `RawDetection` 序列（用 numpy 直接建構 contour-shape 陣列）驅動 `LaneTracker`，斷言輸出序列。

API 形式（**class**，因為要存跨幀狀態）：

```python
class LaneTracker:
    def __init__(self, cfg: Config) -> None: ...
    def update(self, detection: RawDetection, frame_width: int) -> LaneObservation: ...
    def reset(self) -> None: ...    # called when smooth signals "fully lost" recovery
```

`frame_width` 從 FrameContext 取，由 `main` 傳入；tracker 自己不從任何地方取畫面尺寸，以維持「無影像副作用」原則。

### 3.6 `fit`

- **職責**：對左右 `*_points` 各擬合一條二次多項式，並做合理性檢查。
- **輸入**：`LaneObservation`、`Config`。
- **輸出**：`FitResult`。
- **前置條件**：`LaneObservation` 不變式成立。
- **後置條件**：`FitResult` 不變式成立（§2.5）；對任一邊：點集 y 跨度 < `MIN_Y_SPAN` 或 |a| > `MAX_ABS_A` 時，標 `*_valid = False` 並填 `reject_reason`。
- **允許依賴**：`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組；**特別不要回呼 tracker**（合理性回饋只能透過 `main` 在下一幀調整 tracker 行為）。
- **測試替身策略**：純函式 → 用 `numpy` 取樣已知拋物線 + 加雜訊，驗證係數誤差。

API 形式：

```python
def fit_lanes(obs: LaneObservation, cfg: Config) -> FitResult: ...
def evaluate_poly(coeffs: np.ndarray, y: float | np.ndarray) -> float | np.ndarray: ...
def evaluate_slope(coeffs: np.ndarray, y: float) -> float: ...   # dx/dy = 2*a*y + b
```

### 3.7 `measure`

- **職責**：在 anchor 點計算 offset / yaw（spec §9 公式）。處理單邊缺失、雙邊缺失分支。
- **輸入**：`FitResult`、`Config`、`lane_width_history`（由 `main` 提供，是一個 deque）。
- **輸出**：`MeasureResult`。
- **前置條件**：`FitResult` 不變式成立。
- **後置條件**：`MeasureResult.status` 必為 §4.1 列舉之一；若 status 不是 `"none"` 則 `offset_px is not None AND yaw_deg is not None`。
- **允許依賴**：`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組。
- **測試替身策略**：純函式 → 餵入兩條已知 poly + 假的 width history。

API 形式：

```python
def measure_at_anchor(
    fit: FitResult,
    cfg: Config,
    lane_width_history: List[float],   # last N measured widths, oldest first
) -> MeasureResult: ...
```

**lane_width_history 的維護由 `main` 負責**，因為 measure 是 stateless；main 在每幀拿到 `MeasureResult` 後，若 `status == "ok"`，把當幀的 `(x_right(car_y) - x_left(car_y))` 加入 deque。

### 3.8 `smooth`

- **職責**：對 offset/yaw 做時間平滑，並管理「短暫遮蔽預測」（spec §8.4、§9）。
- **輸入**：`MeasureResult`、`Config`、**內部狀態**。
- **輸出**：`SmoothResult`。
- **前置條件**：第一次呼叫前 instance 應為 fresh。
- **後置條件**：詳見 §4.1 status 升級、§4.4 狀態機。
- **允許依賴**：`numpy`、`filterpy`（或自寫 1D Kalman）、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組。
- **測試替身策略**：以合成有雜訊序列驗證平滑後 std 降低；單獨驗證 `predicted` 狀態切換、reset 行為。

API 形式：

```python
class LaneSmoother:
    def __init__(self, cfg: Config) -> None: ...
    def update(self, meas: MeasureResult) -> SmoothResult: ...
    def reset(self) -> None: ...
```

**filterpy 是否硬性依賴**：spec §10 提到 Pi 上若裝不上 filterpy 可降為 EMA。本設計建議：`smooth.py` 內定義 `_KalmanBackend` 與 `_EMABackend` 兩個 backend，由 `cfg.SMOOTH_BACKEND` 切換。Phase G 預設使用 Kalman，Phase J 在 Pi 上若失敗切換到 EMA。**注意：兩個 backend 必須吐出同一份 `SmoothResult` schema**，否則違反介面契約。

### 3.9 `visualize`

- **職責**：在 BGR frame 上繪製所有偵測與量測結果。**不呼叫 `cv2.imshow`**（那是 `main` 的責任）。
- **輸入**：`RenderInputs`、`Config`。
- **輸出**：`np.ndarray`（已標註的 BGR 影像，與輸入同 shape）。
- **前置條件**：`RenderInputs` 各欄位皆已填妥。
- **後置條件**：不修改輸入 `frame.bgr`（內部 `copy()`），回傳新 array。
- **允許依賴**：`cv2`、`numpy`、`config`、`types`。
- **禁止依賴**：其他 pipeline 模組；`cv2.imshow`、`cv2.waitKey`、`cv2.VideoCapture`。
- **測試替身策略**：硬要測 → 給定 RenderInputs，把輸出 array 存檔肉眼比對；不要求自動斷言（spec §6 已豁免覆蓋率）。

API 形式：

```python
def render(inputs: RenderInputs, cfg: Config) -> np.ndarray: ...
```

繪製內容（plan §H）：

1. ROI 多邊形框（半透明）
2. 左（紅）、右（藍）車道線標記區域：
   - **優先路徑**：若 `fit.{left,right}_poly_lo/hi` 皆非 None，取 y_span 內 ~30 個 y 值，組成封閉多邊形（lo 邊由上至下 → hi 邊由下至上），以 `cv2.fillPoly` 填半透明色 + `cv2.polylines` 描邊
   - **退回路徑**：邊界多項式為 None 時，退為以 `cv2.polylines` 繪製單條中心線
3. anchor 點、車道中心點、offset 連線
4. 文字疊印：`offset`, `yaw`, `status`, `fps`
5. status 為 `"predicted"` → 文字顏色變黃；`"none"` → 中央顯示 `"no lane detected"`

### 3.10 `main`

- **職責**：唯一的組裝者。解析 CLI、建立各 module instance（含 tracker 與 smoother）、跑主迴圈、處理 `cv2.imshow` 與 `cv2.waitKey`、視需要輸出 JSON Lines。
- **輸入**：CLI 旗標。
- **輸出**：side effects（畫面 + stdout）。
- **前置條件**：venv 啟用、requirements 已裝。
- **後置條件**：按 `q` 或 source 結束時乾淨釋放 `FrameSource` 與 `cv2` 視窗。
- **允許依賴**：以上所有 module。
- **禁止依賴**：無（它就是組裝層）。
- **測試替身策略**：`main.run(source: FrameSource, cfg: Config)` 把實際 main loop 抽出，方便用 `FakeFrameSource` 對整條 pipeline 跑「3 幀 smoke test」。`if __name__ == "__main__"` 區塊只負責 CLI 解析與呼叫 `run`，不放任何邏輯。

API 形式（建議）：

```python
def parse_args(argv: List[str]) -> argparse.Namespace: ...
def build_pipeline(cfg: Config) -> "Pipeline": ...
def run(source: FrameSource, pipeline: "Pipeline", cfg: Config, log: bool) -> None: ...

@dataclass
class Pipeline:
    tracker: LaneTracker
    smoother: LaneSmoother
    lane_width_history: deque  # bounded by cfg.LANE_WIDTH_HISTORY_LEN
```

---

## 4. 錯誤處理與邊界情境

### 4.1 status 列舉

所有 status 字串集中在 `types.py` 內以 `Final[str]` 常數或 `Literal` 型別宣告，**禁止散落字面值**。

| 階段 | status 值 | 觸發條件 | 下游語意 |
|---|---|---|---|
| MeasureResult | `"ok"` | 左右皆 valid | offset/yaw 皆 float |
| MeasureResult | `"left_only_estimated"` | 僅左 valid，用 lane_width_history 估右 | offset/yaw 皆 float；`lane_width_used` 有值 |
| MeasureResult | `"right_only_estimated"` | 僅右 valid，用 lane_width_history 估左 | 同上 |
| MeasureResult | `"none"` | 兩邊皆無 valid fit | offset/yaw 皆 None |
| SmoothResult | `"ok"` | 上游 `"ok"`、`"left_only_estimated"`、`"right_only_estimated"`（皆視為有觀測） | 平滑後值 |
| SmoothResult | `"predicted"` | 上游 `"none"` 但 smoother 仍在 `predict_streak <= MAX_PREDICT_FRAMES` 內 | offset/yaw 為預測值；畫面顯示為黃色 |
| SmoothResult | `"none"` | 上游 `"none"` 且 `predict_streak > MAX_PREDICT_FRAMES`（filter 已 reset） | offset/yaw 為 None；畫面顯示 `"no lane detected"` |

**禁止狀態**：

- 不存在「上游 `"ok"` 但 SmoothResult `"none"`」這種情況
- 不存在 `MeasureResult.status == "none"` 但 `offset_px is not None`

### 4.2 失敗模式 / 拋例外 vs 回傳 status

| 情境 | 處理方式 | 理由 |
|---|---|---|
| `capture` 開不到相機 / 影片 | `__init__` 內 `raise RuntimeError` | 屬於「環境錯誤」，不該進主迴圈才發現 |
| `capture` 中途斷線（USB 拔掉） | `__next__` raise `StopIteration` 並 log warning | 主迴圈視為 source 自然結束 |
| `preprocess` 收到全黑或全白 frame | 正常回傳 PreprocessResult（mask 可能全 0） | 由下游 detect 自然處理為「無 contour」 |
| `detect` 沒找到任何 contour | 回傳 `RawDetection(contours=[], areas=[])` | 不 raise；下游 tracker 進入 `"missing"` 路徑 |
| `tracker` 失去某一邊 | 標 `*_source = "memory"` 或 `"missing"`，內部 `frames_*_missing++` | 由 max_memory_frames 控制 |
| `fit` 點集太少 / y 跨度太小 / |a| 過大 | `*_valid = False`，`reject_reason` 填如 `"no_points"`, `"y_span_too_small"`, `"curvature_too_large"` | 由下游 measure 處理 |
| `measure` 兩邊皆 invalid 且無 history | `status = "none"`，offset/yaw = None | 不 fallback 上一幀值 |
| `measure` 兩邊皆 invalid 但有 history | 仍回傳 `"none"`（**不在這裡做 predict**） | predict 是 smooth 的責任；measure 只看當下幀 |
| `smooth` 連續 N 幀 `"none"` 超過 `MAX_PREDICT_FRAMES` | 自動 reset 內部 filter，回傳 `"none"` | spec §8.4 安全考量：避免 stale prediction 撞牆 |
| `visualize` 收到 `MeasureResult.status == "none"` | 仍繪製 ROI 框與 anchor，但不畫車道線；中央寫 `"no lane detected"` | 維持使用者對畫面是否「活著」的判讀 |

`fit` 的 `reject_reason` 列舉建議集中於 `types.py`：

```python
# types.py
REJECT_NO_POINTS = "no_points"
REJECT_Y_SPAN_TOO_SMALL = "y_span_too_small"
REJECT_CURVATURE_TOO_LARGE = "curvature_too_large"
REJECT_REASONS = {REJECT_NO_POINTS, REJECT_Y_SPAN_TOO_SMALL, REJECT_CURVATURE_TOO_LARGE}
```

### 4.3 tracker 狀態機（每一側獨立）

```mermaid
stateDiagram-v2
    [*] --> Missing
    Missing --> Detected: contour found and side-classified
    Detected --> Detected: contour found AND overlaps previous (IoU >= threshold)
    Detected --> Memory: contour not found this frame (frames_missing = 1)
    Memory --> Detected: contour found again AND overlaps memory
    Memory --> Memory: still missing AND frames_missing <= MAX_MEMORY_FRAMES
    Memory --> Missing: frames_missing > MAX_MEMORY_FRAMES
    Detected --> Missing: classifier rejects all contours for this side (rare)
```

**重要：** `Memory` 狀態下回傳的 `*_points` 是「上一幀偵測到的 contour 點集」，而 **不是** 重新取樣的點。fit 階段拿到這份點集仍會嘗試擬合；若擬合失敗 fit 階段會自然標 invalid，不需要 tracker 知道擬合結果。

### 4.4 smooth 狀態機（offset / yaw 各跑一條，共用同一狀態）

```mermaid
stateDiagram-v2
    [*] --> Uninitialized
    Uninitialized --> Tracking: first MeasureResult with status != "none"
    Tracking --> Tracking: MeasureResult.status != "none" → Kalman predict + update
    Tracking --> Predicting: MeasureResult.status == "none" → predict only, predict_streak = 1
    Predicting --> Predicting: still "none" AND predict_streak < MAX_PREDICT_FRAMES → predict_streak++
    Predicting --> Tracking: MeasureResult.status != "none" → resume update, predict_streak = 0
    Predicting --> Uninitialized: predict_streak >= MAX_PREDICT_FRAMES → reset(), output status="none"
```

`Uninitialized` 狀態下回傳 `SmoothResult(offset_px=None, yaw_deg=None, status="none", predicted=False, predict_streak=0)`，即使上游 measure 給的是 `"ok"` 也一樣 —— 等到 `update` 把 filter 初始化後下一幀才轉為 `Tracking`。**這個一幀延遲在 main loop 啟動的第一幀會看到 `"none"`，是正常行為**。

### 4.5 跨模組錯誤傳播原則

1. **上游 dataclass 是不可變的**（`frozen=True`）：下游不能修改，只能讀。
2. **status 是單調的下游覆寫**：MeasureResult.status 可被 SmoothResult.status 升級（如 `"none"` → `"predicted"`），但不存在 SmoothResult 把 `"ok"` 降為其他狀態。
3. **None 值傳播**：上游回傳 `None`（例如 `FitResult.left_poly`），下游必須顯式檢查；不允許 `None` 被當成 0 或預設值靜默使用。
4. **不丟例外給 main loop**：所有 pipeline 模組以 status 表達錯誤；只有「環境性錯誤」（capture 開不到、config 載入失敗）才 raise。

### 4.6 Phase J（樹莓派移植）邊界備註

本文件不展開 Phase J 設計，但設計時已預留以下開關以利移植：

- `cfg.USE_OTSU_FALLBACK`：自適應二值化在 Pi 上若 block_size 太大效能不行，可切回 Otsu
- `cfg.SMOOTH_BACKEND in {"kalman", "ema"}`：filterpy 在 Pi 上裝不上時可切換
- `capture` 不直接 import GUI（`cv2.imshow` 留在 main），讓 headless Pi 也能跑 pipeline，只是不顯示視窗

---

## 5. 測試替身策略總結

| 模組 | 測試方式 | 是否需要替身 |
|---|---|---|
| `config` | 建立臨時 `Config` 實例 | 否 |
| `capture` | 提供 `FakeFrameSource` 由 fixture 影像 list 驅動 | 是（FakeFrameSource） |
| `preprocess` | 純函式，餵 fixture 圖 | 否 |
| `detect` | 純函式，餵人造二值圖 | 否 |
| `tracker` | 建立 `LaneTracker` instance，餵 `RawDetection` 序列 | 否（直接構造 RawDetection） |
| `fit` | 純函式，餵 `LaneObservation`（點集由 numpy 直接造） | 否 |
| `measure` | 純函式，餵 `FitResult` + 假 lane_width_history | 否 |
| `smooth` | 建立 `LaneSmoother`，餵 `MeasureResult` 序列 | 否 |
| `visualize` | 餵 `RenderInputs`，輸出存檔肉眼比對 | 否（spec §6 豁免自動覆蓋率） |
| `main.run` | 用 `FakeFrameSource` 跑 3 幀 smoke test | 是（FakeFrameSource + tiny Config） |

**反向約束**：任一單元測試**不應該** import 整個 `lane_detect.main`（除了 main 自己的 smoke test）。違反這條代表模組獨立性已破壞。
