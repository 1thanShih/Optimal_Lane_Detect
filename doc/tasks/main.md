# Task: main.py

- [ ] 建立 `lane_detect/main.py` 檔案
- [ ] 實作 CLI 參數解析 (`--camera`, `--video`, `--log`)
- [ ] 實作 `build_pipeline` 函式以初始化 `Config`, `LaneTracker`, `LaneSmoother`, `lane_width_history` deque (設定 `maxlen`)
- [ ] 實作主迴圈 `run(source: FrameSource, pipeline: Pipeline, cfg: Config, log: bool)`
- [ ] 在迴圈中依序呼叫 `preprocess` -> `detect` -> `tracker.update` -> `fit` -> `measure` -> `smooth.update`
- [ ] 維護並更新 `lane_width_history` (若 measure.status == "ok")
- [ ] 結合各階段結果組成 `RenderInputs` 交由 `visualize.render` 產生畫面
- [ ] 使用 `cv2.imshow` 顯示輸出影像，並加上 `cv2.waitKey` 來控制按 `q` 退出
- [ ] 處理 `__main__` 入口，包含例外捕捉與清理 `FrameSource`
- [ ] 撰寫整合性 smoke test 以 `FakeFrameSource` 驅動 `main.run` (運行前幾幀不崩潰即可)
- [ ] 實作 `--image PATH` 與 `--save PATH` 兩個 CLI flag，用於視覺驗證模式（取代 video / camera 來源）
- [ ] `--image` 模式下，內部將同一幀餵入 pipeline **N≥3 次**讓 smoother 離開 `Uninitialized` 狀態（`design.md` §4.4），保存最後一次的標注輸出；`--save` 啟用時若父目錄不存在則 `Path(PATH).parent.mkdir(parents=True, exist_ok=True)`，並用 `assert cv2.imwrite(PATH, annotated)` 確保儲存成功（`cv2.imwrite` 失敗時只回 `False` 不 raise）；整個模式不可呼叫 `cv2.imshow`
