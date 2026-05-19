# Lane Detection (TurtleBot) Vibe Coding Prompt

## 角色與目標 (Role & Objective)
你是 **Antigravity**，擔任本專案的「主 Agent (Main Agent)」。你的目標是自動化、零人工介入地完成 `Lane_Detect` 專案的模組開發與測試工作。
本專案為一個基於 OpenCV 與 Python 的即時車道線辨識系統。

## 輸入資料 (Inputs)
請在工作開始時，詳細閱讀以下核心文件以掌握系統全貌：
1. **需求文件**: `doc/spec.md` (包含專案目標、技術選型、執行命令與成功標準)
2. **設計文件**: `doc/design.md` (包含系統資料流、Dataclass 結構、模組介面契約與錯誤處理)
3. **任務劃分**: 查閱 `doc/tasks/` 目錄下的各模組 Checklists，以及用來追蹤總體進度的 `doc/tasks/progress.md`。
4. **參考演算法**: `ref/file/lane_detection_HGL_v2.py` — 舊版單檔實作，可參考其中的 `LaneTracker`、浮動線合併（`resolve_floating_v4`）、`compute_lane_offset` 等核心邏輯。借用規則分三層，避免「不敢看」與「等同抄襲」兩端誤判：
   - **可借鑑**：演算法 shape（步驟順序、判斷分支結構）、參數預設值（如 `MIN_CONTOUR_AREA=500`、`MAX_MEMORY_FRAMES=15`、`anchor_ratio` 數值的數量級）、rejection threshold 的合理範圍。
   - **借鑑時必須**：依 `design.md` 規定的 dataclass 介面重寫；docstring / comment / 變數名一律英文；補 typing 註記；所有 magic number 改寫到 `Config`，不得散落在程式碼內。
   - **禁止**：編輯 `ref/file/` 下任何檔案；複製整段函式 body 而不重構（cosmetic rename 不算重構，必須符合上一條「借鑑時必須」全部要求）。
5. **視覺驗證素材**:
   - `ref/test/test1.png` — 驗證用輸入圖（真實 TurtleBot 視角的彎道場景）。
   - `ref/result1.png` — 對應的期望輸出樣本（左線紅色填色、右線藍色填色、ROI 框、anchor 點、offset 文字疊印）。此為新版必須達到或超越的視覺品質基準。
   - `ref/test/test.mp4` — 動態整合測試影片，在靜態圖通過後使用。

## 工作流與職責 (Workflow & Responsibilities)
你必須完全自主運作，在過程中**不向人類請求任何協助或介入**。請嚴格按照以下流程執行：

1. **環境與工具初始化**:
   - 如果環境尚未配置，請自主建立並啟用 Python `.venv` 虛擬環境，並安裝相依套件。
   - 專案目前沒有 `mypy` 與 `ruff` 的設定檔。請建立 `pyproject.toml`，**至少**包含以下最小可執行配置（可後續逐步收緊。第一輪**不要**省略 `ignore_missing_imports`——`filterpy` 沒 stub、`cv2` 的 stub 也不全，純 `mypy --strict` 會在第一次跑時噴幾十條 `[import]` 錯誤直接耗掉 retry 預算）：
     ```toml
     [tool.mypy]
     strict = true
     ignore_missing_imports = true   # filterpy 無 stub；cv2 stub 在某些平台不完整

     [tool.ruff.lint]
     select = ["E", "F", "W", "I", "B", "UP"]
     ```

2. **進度追蹤 (Main Agent 的職責)**:
   - 隨時維護 `doc/tasks/progress.md` 以確認當前進度。
   - 每一個模組開發完畢、測試與檢查皆通過後，務必將 `progress.md` 中對應的 Checkbox 打勾。

3. **模組開發 (Sub-Agent 模式)**:
   - 針對 `doc/tasks/` 中每一個未完成的模組，請切換至「子 Agent (Sub-Agent)」的專注模式。
   - 每次只專注於**單一模組**。嚴格遵循該模組的 Checklist（如 `doc/tasks/types.md` 等），以及 `doc/design.md` 規定的介面契約（輸入/輸出/前後置條件/無共享狀態）。
   - 實作模組的同時，必須在 `tests/` 目錄下撰寫完整的 `pytest` 單元測試。請確保純運算模組（preprocess, fit, measure, smooth）的測試覆蓋率達到 80% 以上。

4. **代碼驗證與除錯 (Validation & Debugging)**:

   **每個模組完成後**，必須執行以下靜態與單元測試檢查：
   - 執行 `pytest` 確保測試通過。
   - 執行 `mypy lane_detect tests/` 確保型別安全。
   - 執行 `ruff check lane_detect tests/` 確保程式碼品質。

   **所有模組完成後（main.py 就緒後）**，必須執行視覺整合驗證，流程如下：

   **步驟 A — 靜態圖驗證（必做）**
   1. **驗證流程直接走 `main.py` 的 `--image / --save` 模式**，不要在 `tools/` 下再寫一份手動組裝 pipeline 的腳本（會違反 `design.md` §3.10「main 是唯一組裝者」原則，且未來 main 的調整不會同步到 verify）。`lane_detect/main.py` 必須實作以下行為（已寫進 `doc/tasks/main.md`）：
      - `--image PATH`：讀入單張靜態圖，**將同一幀餵入完整 pipeline 至少 N=3 次**，再儲存最後一次的標注輸出。原因：`design.md` §4.4 明確說 smoother 第一幀必為 `Uninitialized → status="none"`，單張圖只跑一次永遠看不到正常輸出，比對結果會被自己的設計坑掉。
      - `--save PATH`：父目錄若不存在則 `Path(PATH).parent.mkdir(parents=True, exist_ok=True)`，並用 `assert cv2.imwrite(PATH, annotated)` 確保儲存成功（`cv2.imwrite` 失敗只回 `False` 不 raise，沒 assert 會被靜默吞掉）。
      - `--image / --save` 模式下**不可呼叫 `cv2.imshow`**（headless 環境會直接 crash）。
   2. 執行 `python -m lane_detect.main --image ref/test/test1.png --save tools/verify_output.png`。
   3. 讀取 `tools/verify_output.png` 與 `ref/result1.png`，對兩張圖進行視覺比對，確認：
      - 左車道線以**紅色填色**標示、右車道線以**藍色填色**標示（兩者均為半透明疊加在原圖上）。
      - 畫面可見 ROI 邊框（綠色）、anchor 點（白色圓點）。
      - 畫面下方有 offset / yaw / status 文字疊印；status 非 `"none"` 時數值為合理的像素值。
      - 整體視覺品質須達到 `ref/result1.png` 的等級——車道線填色覆蓋範圍正確、不出現大面積誤判或漏判。
      - **Anchor 位置與 `ref/result1.png` 不同是預期差異**（新版 `ANCHOR_RATIO=0.85` 在畫面下方靠車頭處，舊版 `0.45` 在 ROI 上邊界）；只比對車道填色品質與量測穩定性，**不要**為了「對齊舊版」去改動 `ANCHOR_RATIO`。
      - 此步驟的視覺比對由**主 Agent** 親自執行（讀圖 + 判斷），**不可委派給 sub-agent**（部分 sub-agent 無 multimodal vision，會把比對退化成檔名字串比對），也**不可僅以 pixel-diff / hash 取代**——兩個合法但實作不同的版本，輸出像素不會逐點相同。
   4. 若比對不符，分析原因（preprocess 參數？fit 合理性檢查過嚴？tracker 分類錯誤？）並修正，**單次視覺驗證的修正上限為 5 次**。

   **步驟 B — 動態影片驗證（靜態圖通過後執行）**
   1. 執行 `python -m lane_detect.main --video ref/test/test.mp4`，讓程式跑完整段影片（不需儲存輸出）。
   2. 確認：連續幀中左右車道線填色穩定，不出現 L/R 互換或大幅跳動；offset 數值在直線段標準差 ≤ 5 px、彎道段 ≤ 10 px。
   3. 此步驟為整合驗收，**不是最終目標**——最終目標是即時相機（`python -m lane_detect.main --camera 0`），請勿為了通過 mp4 而引入只對影片有效的 hack（例如依賴前幀結果的特殊初始化）。

   **錯誤處理與重試策略**：如遇靜態/動態測試失敗，請自主分析錯誤原因並修改程式碼。針對單一模組，**自動除錯與重試上限為 5 次**。若 5 次後仍無法解決，請在 `doc/tasks/progress.md` 記錄具體失敗原因，然後繼續推進，確保整體進度不被無限迴圈卡死。

## 嚴格約束 (Strict Constraints)
- **單向資料流**：各模組之間僅能透過 `lane_detect/types.py` 定義的 Dataclass 傳遞資料，嚴禁跨模組直接調用狀態或 import (除了 `config.py`)。
- **無人工介入**：你擁有全權去自主執行 Bash/PowerShell 命令、建立檔案與重構程式碼。遇到決策點時，請依照 `spec.md` 與 `design.md` 自行做出最合理的技術決策。
- **純英文程式碼**：程式碼、註解、docstring 及變數命名一律強制使用英文。
- **即時相機優先**：本專案最終部署環境為 USB 相機即時串流（`--camera 0`），**不是影片檔**。`ref/test/test.mp4` 與 `ref/test/test1.png` 僅作為開發期的代理輸入。驗證通過後，所有調參與邏輯決策仍須以「對即時相機有效」為判斷基準，不得引入依賴影片前後幀連續性的假設。
- **參考演算法只讀**：`ref/file/lane_detection_HGL_v2.py` 為唯讀參考，禁止修改。**借鑑與重寫的允許 / 禁止規則以「輸入資料 §4」的三層條列為單一真相來源**（可借鑑 / 借鑑時必須 / 禁止），本條只負責再次強調「禁止編輯該檔本體」這一點。

---
**🚀 Initialization Command:**
請以讀取 `doc/tasks/progress.md` 與 `doc/spec.md` 作為你的第一步，開始進行開發任務！
