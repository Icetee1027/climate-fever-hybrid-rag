# HW1/HW2/HW3 and Climate-RAG

Compared with the original `/Users/ipad/Downloads/115598053_HW3/` coursework, the Climate-RAG design preserves lowercase `[A-Za-z0-9]+` tokenization, with no stopword removal, stemming, or lemmatization by default. It retains `(1 + ln(tf)) * ln(N / df)` weighting for documents and queries, cosine similarity, and `(-score, doc_id)` tie-breaking. The RAG design retains Ollama `llama3.1:8b` at temperature 0.1 and a no-RAG comparison mode.

The planned changes disable the case-insensitive `re.I` auto-Boolean trigger, which treated ordinary English claims containing `and`, `or`, or `not` as Boolean queries and bypassed `[:top_k]`. They replace sequential WARC scans, which broke retrieval rank order, with SQLite `doc_id` lookups that preserve it, and replace text postings with a scalable sparse index for Climate-FEVER. The RAG design adds a context budget and truncation notice, prompt-injection delimiters, and programmatic citation ID validation, while removing the HW3 student-ID rule.

This initial skeleton specifies these behaviors; retrieval and RAG implementations are still to be built.
