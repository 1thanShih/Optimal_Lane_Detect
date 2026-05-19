# Task: capture.py

- [ ] 建立 `lane_detect/capture.py` 檔案
- [ ] 定義 `FrameSource` 類別
- [ ] 實作 `__init__`：根據 `source` 開啟相機 (`cv2.VideoCapture`) 或影片檔案，開啟失敗時直接 `raise RuntimeError`
- [ ] 實作 `__iter__` 回傳自身
- [ ] 實作 `__next__`：讀取下一幀，若是影片結束或斷線則 `raise StopIteration`
- [ ] 在 `__next__` 內建立並回傳 `FrameContext`，確保 `frame_idx` 遞增，且 `timestamp` 正確對齊
- [ ] 實作 `close` 方法以安全釋放 `cv2.VideoCapture`
- [ ] 實作 `FakeFrameSource` (作為測試用替身)，用來在沒相機的情況下，從影像 list 中產生 `FrameContext`
