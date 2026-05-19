# 車道線辨識演算法差異與成效分析 (Reference vs. Current)

經過對比參考演算法 `ref/file/lane_detection_HGL_v2.py` 與目前專案 `lane_detect/` 目錄下的實作（主要為 `preprocess.py`, `detect.py`, `tracker.py` 與 `config.py`），可以發現當前專案為了架構模組化與執行效能，省略或簡化了一些關鍵邏輯。這些差異是導致目前成效（`tools/verify_output.png`）不如預期（`ref/result.png`）的主要原因。

以下為四個核心差異點以及對應的解決方法：

## 1. ROI 遮罩的套用時機 (最關鍵差異)
- **參考版本 (`lane_detection_HGL_v2.py`)**：在**全圖（未套用 ROI）**上執行 `cv2.findContours`。這麼做可以保留跨越 ROI 邊界的車道線整體的連續性。然後根據輪廓是否碰到 ROI 上邊界（`y = h * 0.45`），將其分類為「主線 (main)」或「浮動線 (floating)」。
- **目前專案 (`preprocess.py` & `detect.py`)**：在 `preprocess.py` 中直接使用 `cv2.bitwise_and(cleaned, roi_mask)` 把影像截斷，接著在 `detect.py` 對被截斷的影像尋找輪廓。
- **問題點**：提早套用 ROI 會在像素層級把車道線「切斷」。這使得原本在畫面遠處連續的車道線，在 ROI 內部只剩下零碎的小片段，接著很容易被 `MIN_CONTOUR_AREA` 濾除，導致辨識長度變短或完全遺失。
- **💡 解決方法**：修改 `preprocess.py`，不要在輸出前執行 bitwise_and 截斷。將 `findContours` 的對象改為全圖，在 `detect.py` 找到輪廓後，再透過座標判斷是否保留，或延遲到最後才進行 ROI 面積裁切。

## 2. 缺乏「浮動線」合併機制 (處理虛線與斷裂的關鍵)
- **參考版本 (`lane_detection_HGL_v2.py`)**：實作了 `resolve_floating_v4` 函數，使用：
  1. **規則 A**：實體輪廓距離小於 `merge_dist=10` px。
  2. **規則 B**：輪廓擬合直線的延伸交點，距離端點小於 `ix_thresh=30` px。
  若符合上述規則，會利用 Morphology Closing 把零碎的浮動線（如虛線或因反光斷裂的線）與主線邏輯上合併成一條大輪廓。
- **目前專案 (`detect.py`)**：僅單純使用 `cfg.MIN_CONTOUR_AREA` (500.0) 進行過濾，**完全沒有**修復斷裂線段的機制。
- **問題點**：當遇到虛線或斑駁路面時，當前演算法只會看到一堆不相連的碎塊，Tracker 無法將其視為同一條車道。
- **💡 解決方法**：在 `detect.py` 中移植 `resolve_floating_v4` 的邏輯。在輸出給 tracker 之前，先計算輪廓間的距離與擬合線交點，把屬於同一條車道的碎塊透過 mask closing 合併。

## 3. Tracker 重疊度計算與防呆機制的簡化
- **參考版本 (`lane_detection_HGL_v2.py`)**：
  - 使用像素級的遮罩重疊比例（Mask Overlap）來與前一幀匹配。
  - 在無法匹配時，會依據「是否碰觸畫面左右邊界」、「輪廓傾斜角度」來輔助判斷該線屬於左側還是右側，能有效排除地板反光雜訊。
- **目前專案 (`tracker.py`)**：
  - 為了效能，改用「外接矩形交集比 (Bounding Box IoU)」作為重疊度判斷。
  - 單純依靠中心點 `cx` 和畫面中線 `mid_x` 切半來分配左右車道。
- **問題點**：Bounding Box 在車道線彎曲或傾斜時，包覆範圍會變大很多，容易導致左右車道的 Bounding Box 發生錯誤重疊。單純依靠 `mid_x` 切半也容易在車輛偏離中心時把右車道誤認為左車道。
- **💡 解決方法**：將 Tracker 的 IoU 判斷改回（或作為後備）像素級別的 Mask Overlap。此外，在 `_match_by_bisection` 中加入**角度 (Angle)**的判斷（如參考程式碼的 `get_contour_angle`），避免錯誤匹配。

## 4. 形態學 (Morphology) 參數的差異
- **參考版本**：使用 `(3, 3)` 的 kernel，並且對 `MORPH_OPEN` 與 `MORPH_CLOSE` 皆執行 **2 次迭代** (`iterations=2`)。
- **目前專案**：`config.py` 中 `MORPH_OPEN_KERNEL=3`，`MORPH_CLOSE_KERNEL=9`，且只有 **1 次迭代**。
- **問題點**：一次性的巨大 Close Kernel (9x9) 跟兩次小的 Close Kernel (3x3) 產生的形狀邊緣不同，可能導致邊緣平滑度不如參考版本。
- **💡 解決方法**：在 `config.py` 中新增迭代次數的設定，並將形態學參數調校至與 `lane_detection_HGL_v2.py` 一致，以重現相同的二值化品質。

## 總結行動建議
要將成效提升至 `ref/result.png` 的水準，**最優先需要修改的是第一與第二點**：請重構 `preprocess.py` 與 `detect.py`，**移除提早套用的 ROI bitwise_and**，並**移植 `resolve_floating_v4` 演算法**來重新連接斷裂的車道線。
