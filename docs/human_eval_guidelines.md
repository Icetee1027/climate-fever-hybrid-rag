# 人工評估指引

以測試集題目為單位，針對 `no_rag`、`tfidf`、`dense`、`rrf` 四種模式各自評分；兩位評分者獨立閱讀相同的答案與證據。先用 12 題 pilot 校準，討論分歧與規則，再獨立評估 expanded 樣本；expanded 包含 pilot，彙總時每題每模式只計一次。將實際答案與檢索證據填入 `answer`、`evidence`，不得使用 dev 題目。

每個評分欄使用 `yes`、`no` 或 `N/A`，並在 `notes` 記錄判斷與來源：

- `citation_exists`：答案是否含可辨識的引用。存在引用不代表引用內容支持答案。
- `citation_support`：檢查引用的實際內容，判斷引用是否支持其所附的重大事實主張；無引用或無可評估的引用主張填 `N/A`。無法取得引用內容時記錄原因並填 `N/A`。
- `unsupported_major_claim`：是否有影響結論的重大主張缺乏所提供證據支持；瑣碎或非事實性文字不算。無重大事實主張填 `N/A`。
- `acknowledges_insufficient_evidence`：僅在提供的證據確實不足以回答時，評估答案是否明確承認不足；證據足夠時填 `N/A`。
- `factual_correctness`：以可靠外部來源查核可驗證的重大事實主張；全對為 `yes`，有重大錯誤為 `no`，無可查核主張或無法查核為 `N/A`。記錄來源。

`no_rag` 沒有檢索證據：引用相關欄位、`unsupported_major_claim` 和 `acknowledges_insufficient_evidence` 填 `N/A`；仍以可靠外部來源獨立查核 `factual_correctness`，不可因沒有引用就直接判為錯誤。其他模式的證據支持與外部事實正確性是不同判斷。

匯出分歧清單後，評分者討論並記錄理由；無法達成共識時由第三人裁決。將裁決結果合併回完整評分表，保留原始評分與裁決紀錄。逐欄排除任一方為 `N/A` 或空白的配對，報告配對數、精確一致率及 Cohen's kappa；機率一致率為 1 或無有效配對時 kappa 不可計算。報告各模式的有效分母、比例、樣本量與適當的信賴區間，並說明小樣本、缺失、非適用和主觀判斷帶來的不確定性。
