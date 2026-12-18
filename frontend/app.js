(() => {
    const API_BASE = "/api";
    const PAGE_SIZE = 50;

    const state = {
        sessionId: null,
        schema: null,
        semanticModel: null,
        lastResult: null,
        lastViz: null,
        currentPage: 1,
        chartInstance: null,
    };

    const $ = (id) => document.getElementById(id);

    function showLoading(visible, text = "Processing...") {
        $("loadingText").textContent = text;
        $("loadingOverlay").classList.toggle("hidden", !visible);
    }

    function showBanner(message, isError = false) {
        const banner = $("statusBanner");
        banner.textContent = message;
        banner.classList.remove("hidden", "error");
        if (isError) banner.classList.add("error");
    }

    function clearBanner() {
        $("statusBanner").classList.add("hidden");
    }

    function clearElement(el) {
        while (el.firstChild) el.removeChild(el.firstChild);
    }

    async function apiFetch(path, options = {}) {
        const resp = await fetch(`${API_BASE}${path}`, options);
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
            throw new Error(data.detail || `Request failed (${resp.status})`);
        }
        return data;
    }

    async function ensureSession() {
        if (state.sessionId) return state.sessionId;
        const created = await apiFetch("/sessions", { method: "POST" });
        state.sessionId = created.session_id;
        return state.sessionId;
    }

    function renderSchema(schemaInfo) {
        state.schema = schemaInfo;
        const container = $("schemaContainer");
        clearElement(container);

        const tables = schemaInfo?.tables || [];
        $("tableCountBadge").textContent = `${tables.length} table${tables.length === 1 ? "" : "s"}`;

        if (tables.length === 0) {
            const empty = document.createElement("p");
            empty.className = "muted";
            empty.textContent = "No tables loaded yet.";
            container.appendChild(empty);
            return;
        }

        tables.forEach((table) => {
            const item = document.createElement("div");
            item.className = "schema-item";

            const header = document.createElement("div");
            header.className = "section-header";

            const title = document.createElement("strong");
            title.textContent = `${table.name} (${table.row_count.toLocaleString()} rows)`;
            header.appendChild(title);

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-secondary";
            delBtn.textContent = "Drop";
            delBtn.addEventListener("click", () => deleteTable(table.name));
            header.appendChild(delBtn);

            item.appendChild(header);

            const ul = document.createElement("ul");
            ul.className = "schema-cols";
            table.columns.forEach((col) => {
                const li = document.createElement("li");
                li.textContent = `${col.name}: ${col.data_type} (${col.unique_count} unique)`;
                ul.appendChild(li);
            });
            item.appendChild(ul);
            container.appendChild(item);
        });
    }

    function renderSemantic(model) {
        state.semanticModel = model;
        const container = $("semanticContainer");
        clearElement(container);

        if (!model) {
            $("semanticBadge").textContent = "None";
            const empty = document.createElement("p");
            empty.className = "muted";
            empty.textContent = "No semantic model attached.";
            container.appendChild(empty);
            return;
        }

        const metrics = Object.entries(model.metrics || {});
        $("semanticBadge").textContent = `${metrics.length} metrics`;

        const title = document.createElement("strong");
        title.textContent = model.name;
        container.appendChild(title);

        if (model.description) {
            const desc = document.createElement("p");
            desc.className = "muted";
            desc.textContent = model.description;
            container.appendChild(desc);
        }

        metrics.forEach(([name, def]) => {
            const row = document.createElement("div");
            row.className = "schema-item";
            const mName = document.createElement("strong");
            mName.textContent = name;
            const mDesc = document.createElement("div");
            mDesc.className = "muted";
            mDesc.textContent = def.description;
            row.appendChild(mName);
            row.appendChild(mDesc);
            container.appendChild(row);
        });
    }

    async function loadSample(sampleName) {
        clearBanner();
        showLoading(true, `Loading ${sampleName} sample...`);
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/load-sample/${sampleName}`, {
                method: "POST",
            });
            renderSchema(data.schema_info);
            renderSemantic(data.semantic_model);
            showBanner(`Loaded '${sampleName}' dataset and attached semantic model.`);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function uploadFiles() {
        const files = $("fileInput").files;
        if (!files || files.length === 0) {
            showBanner("Select at least one file to upload.", true);
            return;
        }
        clearBanner();
        showLoading(true, "Uploading and profiling files...");
        try {
            const sid = await ensureSession();
            const formData = new FormData();
            for (const f of files) formData.append("files", f);
            const data = await apiFetch(`/sessions/${sid}/datasets/upload`, {
                method: "POST",
                body: formData,
            });
            renderSchema(data.schema_info);
            showBanner(`Loaded ${data.tables_loaded.length} table(s).`);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function loadFromUrl() {
        const url = $("urlInput").value.trim();
        if (!url) {
            showBanner("Enter a public http/https dataset URL.", true);
            return;
        }
        clearBanner();
        showLoading(true, "Validating and downloading URL...");
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/datasets/url`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ urls: [url] }),
            });
            renderSchema(data.schema_info);
            showBanner(`Loaded ${data.tables_loaded.length} table(s) from URL.`);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function deleteTable(tableName) {
        if (!state.sessionId) return;
        showLoading(true, `Dropping ${tableName}...`);
        try {
            await apiFetch(`/sessions/${state.sessionId}/datasets/${encodeURIComponent(tableName)}`, {
                method: "DELETE",
            });
            const info = await apiFetch(`/sessions/${state.sessionId}`);
            renderSchema(info.schema_info);
            showBanner(`Dropped table '${tableName}'.`);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function attachSemanticYaml() {
        const yamlText = $("semanticYamlInput").value.trim();
        if (!yamlText) {
            showBanner("Paste YAML semantic model content first.", true);
            return;
        }
        showLoading(true, "Validating semantic YAML...");
        try {
            const sid = await ensureSession();
            const model = await apiFetch(`/sessions/${sid}/semantic`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ yaml_content: yamlText }),
            });
            renderSemantic(model);
            showBanner(`Attached semantic model '${model.name}'.`);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function resetSession() {
        if (!state.sessionId) return;
        showLoading(true, "Deleting session data...");
        try {
            await apiFetch(`/sessions/${state.sessionId}`, { method: "DELETE" });
        } catch (_) {
            // Ignore if already expired
        } finally {
            state.sessionId = null;
            state.lastResult = null;
            state.lastViz = null;
            renderSchema({ tables: [] });
            renderSemantic(null);
            $("sqlEditor").value = "";
            $("insightCard").classList.add("hidden");
            $("resultsCard").classList.add("hidden");
            $("sqlAuxOutput").classList.add("hidden");
            showBanner("Session and all uploaded DuckDB data deleted.");
            showLoading(false);
        }
    }

    function renderTelemetry(data) {
        $("insightCard").classList.remove("hidden");
        $("explanationText").textContent = data.explanation || data.error || "";

        const badges = $("telemetryBadges");
        clearElement(badges);
        const items = [
            `intent: ${data.intent}`,
            `repairs: ${data.repair_attempts}`,
        ];
        if (data.usage?.estimated_cost_usd !== undefined) {
            items.push(`cost: $${data.usage.estimated_cost_usd.toFixed(5)}`);
        }
        if (data.usage?.cache_hits) {
            items.push(`cache hits: ${data.usage.cache_hits}`);
        }
        items.forEach((label) => {
            const pill = document.createElement("span");
            pill.className = "pill";
            pill.textContent = label;
            badges.appendChild(pill);
        });

        const traceRow = $("traceBadges");
        clearElement(traceRow);
        (data.trace || []).forEach((step) => {
            const pill = document.createElement("span");
            pill.className = "pill";
            pill.textContent = step;
            traceRow.appendChild(pill);
        });
    }

    function renderTablePage() {
        const result = state.lastResult;
        const wrapper = $("tableWrapper");
        clearElement(wrapper);

        if (!result || result.rows.length === 0) {
            const p = document.createElement("p");
            p.className = "muted";
            p.textContent = "Query returned 0 rows.";
            wrapper.appendChild(p);
            $("paginationBar").classList.add("hidden");
            return;
        }

        const totalPages = Math.max(1, Math.ceil(result.rows.length / PAGE_SIZE));
        state.currentPage = Math.min(Math.max(1, state.currentPage), totalPages);
        const start = (state.currentPage - 1) * PAGE_SIZE;
        const pageRows = result.rows.slice(start, start + PAGE_SIZE);

        const table = document.createElement("table");
        const thead = document.createElement("thead");
        const headerRow = document.createElement("tr");
        result.columns.forEach((col) => {
            const th = document.createElement("th");
            th.textContent = col;
            headerRow.appendChild(th);
        });
        thead.appendChild(headerRow);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        pageRows.forEach((row) => {
            const tr = document.createElement("tr");
            result.columns.forEach((col) => {
                const td = document.createElement("td");
                const val = row[col];
                td.textContent =
                    typeof val === "number" ? val.toLocaleString() : val === null || val === undefined ? "" : String(val);
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        wrapper.appendChild(table);

        const pagination = $("paginationBar");
        if (totalPages > 1) {
            pagination.classList.remove("hidden");
            $("pageIndicator").textContent = `Page ${state.currentPage} of ${totalPages}`;
            $("prevPageBtn").disabled = state.currentPage <= 1;
            $("nextPageBtn").disabled = state.currentPage >= totalPages;
        } else {
            pagination.classList.add("hidden");
        }
    }

    function renderChart() {
        const result = state.lastResult;
        const viz = state.lastViz;
        if (!result || !result.rows.length || !viz || viz.chart_type === "table") {
            showBanner("No chartable numeric columns in the current result.", true);
            setResultView("table");
            return;
        }

        if (state.chartInstance) {
            state.chartInstance.destroy();
            state.chartInstance = null;
        }

        const ctx = $("resultsChart").getContext("2d");
        const labels = result.rows.map((r, i) =>
            viz.x_column && r[viz.x_column] !== undefined ? String(r[viz.x_column]) : `Row ${i + 1}`
        );
        const datasets = viz.y_columns.map((col, idx) => ({
            label: col,
            data: result.rows.map((r) => Number(r[col] ?? 0)),
            backgroundColor:
                viz.chart_type === "pie"
                    ? result.rows.map((_, i) => `hsl(${(i * 360) / result.rows.length}, 65%, 55%)`)
                    : `hsla(${215 + idx * 55}, 75%, 52%, 0.65)`,
            borderColor: `hsl(${215 + idx * 55}, 75%, 45%)`,
            borderWidth: 2,
        }));

        state.chartInstance = new Chart(ctx, {
            type: viz.chart_type,
            data: { labels, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { title: { display: true, text: viz.title || "Query Results" } },
            },
        });
    }

    function setResultView(view) {
        const isTable = view === "table";
        $("tableView").classList.toggle("hidden", !isTable);
        $("chartView").classList.toggle("hidden", isTable);
        $("viewTableBtn").className = isTable ? "btn btn-primary" : "btn btn-secondary";
        $("viewChartBtn").className = !isTable ? "btn btn-primary" : "btn btn-secondary";
        if (!isTable) renderChart();
    }

    function displayResult(result, viz) {
        state.lastResult = result;
        state.lastViz = viz;
        state.currentPage = 1;
        $("resultsCard").classList.remove("hidden");
        $("resultStatsBadge").textContent = `${result.row_count} rows · ${result.execution_time_ms} ms`;

        const trunc = $("truncationNote");
        if (result.truncated) {
            trunc.textContent = `Results were capped at ${result.row_count} rows for safety.`;
            trunc.classList.remove("hidden");
        } else {
            trunc.classList.add("hidden");
        }

        renderTablePage();
        setResultView("table");
    }

    async function askQuestion() {
        const question = $("questionInput").value.trim();
        if (!question) {
            showBanner("Enter a business question first.", true);
            return;
        }
        clearBanner();
        showLoading(true, "Running LangGraph Text-to-SQL workflow...");
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/ask`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    question,
                    model: $("modelSelect").value,
                }),
            });
            renderTelemetry(data);
            if (data.sql) $("sqlEditor").value = data.sql;
            if (data.error) showBanner(data.error, true);
            if (data.result) displayResult(data.result, data.visualization);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function executeSql() {
        const sql = $("sqlEditor").value.trim();
        if (!sql) {
            showBanner("Enter a read-only SELECT query first.", true);
            return;
        }
        clearBanner();
        showLoading(true, "Executing in DuckDB sandbox...");
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/execute`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sql }),
            });
            displayResult(data.result, data.visualization);
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function explainSql() {
        const sql = $("sqlEditor").value.trim();
        if (!sql) return;
        showLoading(true, "Generating SQL explanation...");
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/explain`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sql, model: $("modelSelect").value }),
            });
            const box = $("sqlAuxOutput");
            box.textContent = `${data.summary}\n\nSteps:\n- ${(data.steps || []).join("\n- ")}`;
            box.classList.remove("hidden");
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    async function optimizeSql() {
        const sql = $("sqlEditor").value.trim();
        if (!sql) return;
        showLoading(true, "Analyzing query optimization...");
        try {
            const sid = await ensureSession();
            const data = await apiFetch(`/sessions/${sid}/optimize`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sql, model: $("modelSelect").value }),
            });
            const box = $("sqlAuxOutput");
            box.textContent = `Optimization Suggestions:\n- ${(data.suggestions || []).join("\n- ")}\n\nOptimized SQL:\n${data.optimized_sql}`;
            box.classList.remove("hidden");
        } catch (err) {
            showBanner(err.message, true);
        } finally {
            showLoading(false);
        }
    }

    function neutralizeCsvCell(value) {
        if (value === null || value === undefined) return "";
        let str = String(value);
        if (/^[=+\-@\t\r]/.test(str)) {
            str = "'" + str;
        }
        if (/[",\n\r]/.test(str)) {
            return `"${str.replace(/"/g, '""')}"`;
        }
        return str;
    }

    function exportCsv() {
        if (!state.lastResult || !state.lastResult.rows.length) return;
        const cols = state.lastResult.columns;
        const lines = [
            cols.map(neutralizeCsvCell).join(","),
            ...state.lastResult.rows.map((r) => cols.map((c) => neutralizeCsvCell(r[c])).join(",")),
        ];
        const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `query_results_${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.csv`;
        a.click();
        URL.revokeObjectURL(url);
    }

    function toggleTheme() {
        const isDark = document.body.classList.toggle("dark");
        try {
            localStorage.setItem("bi_agent_theme", isDark ? "dark" : "light");
        } catch (_) {
            // Ignore storage quota / privacy mode errors
        }
    }

    function init() {
        try {
            if (localStorage.getItem("bi_agent_theme") === "dark") {
                document.body.classList.add("dark");
            }
        } catch (_) {
            // Ignore storage errors
        }

        $("loadAmazonBtn").addEventListener("click", () => loadSample("amazon_sales"));
        $("loadIplBtn").addEventListener("click", () => loadSample("ipl"));
        $("uploadBtn").addEventListener("click", uploadFiles);
        $("loadUrlBtn").addEventListener("click", loadFromUrl);
        $("attachSemanticBtn").addEventListener("click", attachSemanticYaml);
        $("deleteSessionBtn").addEventListener("click", resetSession);
        $("themeToggleBtn").addEventListener("click", toggleTheme);

        $("askBtn").addEventListener("click", askQuestion);
        $("executeSqlBtn").addEventListener("click", executeSql);
        $("explainSqlBtn").addEventListener("click", explainSql);
        $("optimizeSqlBtn").addEventListener("click", optimizeSql);
        $("copySqlBtn").addEventListener("click", async () => {
            const sql = $("sqlEditor").value;
            if (!sql) return;
            await navigator.clipboard.writeText(sql);
            showBanner("SQL copied to clipboard.");
        });

        $("viewTableBtn").addEventListener("click", () => setResultView("table"));
        $("viewChartBtn").addEventListener("click", () => setResultView("chart"));
        $("exportCsvBtn").addEventListener("click", exportCsv);
        $("prevPageBtn").addEventListener("click", () => {
            state.currentPage -= 1;
            renderTablePage();
        });
        $("nextPageBtn").addEventListener("click", () => {
            state.currentPage += 1;
            renderTablePage();
        });

        $("questionInput").addEventListener("keydown", (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                askQuestion();
            }
        });
    }

    document.addEventListener("DOMContentLoaded", init);
})();
