/* ============================================================
   SentiScope · 前端交互
   原生 JS，无构建步骤；图表为 Canvas / SVG 手绘。
   ============================================================ */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    health: null,
    samples: null,
    view: "single",
    result: null,
    batch: null,
    bench: null,
    benchFilter: "all",
    onlyDiff: false,
    history: [],
    loading: { single: false, batch: false, bench: false },
    autoRan: false,
  };

  const HISTORY_KEY = "sentiscope.history.v1";
  const THEME_KEY = "sentiscope.theme";
  const BANNER_KEY = "sentiscope.banner.v1";
  const API = {
    analyze: "/api/analyze",
    batch: "/api/batch",
    benchmark: "/api/benchmark",
  };
  const QUIET = new URLSearchParams(window.location.search).get("quiet") === "1";

  /* ---------------------------------------------------------- */
  /* 基础工具                                                    */
  /* ---------------------------------------------------------- */
  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  function pct(score) {
    if (score === null || score === undefined || Number.isNaN(Number(score))) return "—";
    return Math.round(Number(score) * 100);
  }

  function pct1(score) {
    if (score === null || score === undefined) return "—";
    return (Number(score) * 100).toFixed(1);
  }

  function latency(ms) {
    if (ms === null || ms === undefined) return "—";
    return Number(ms) < 10 ? Number(ms).toFixed(1) : Math.round(Number(ms)).toString();
  }

  function polarity(score) {
    if (score === null || score === undefined) return "neutral";
    if (score >= 0.6) return "positive";
    if (score <= 0.4) return "negative";
    return "neutral";
  }

  function tone(score) {
    const p = polarity(score);
    return p === "positive" ? "pos" : p === "negative" ? "neg" : "neutral";
  }

  function scoreColorVar(score) {
    const t = tone(score);
    return t === "pos" ? "--pos" : t === "neg" ? "--neg" : "--neutral";
  }

  function labelText(label) {
    return { positive: "正面", negative: "负面", neutral: "中性" }[label] || "—";
  }

  function sourceClass(source) {
    return ["real", "demo", "fallback", "error"].includes(source) ? source : "demo";
  }

  function sourceLabel(source) {
    return { real: "真实模型", demo: "离线基线", fallback: "回退基线", error: "调用失败" }[source] || "离线基线";
  }

  async function api(path, options = {}) {
    const opts = { ...options, headers: { ...(options.headers || {}) } };
    if (opts.body && !opts.headers["Content-Type"]) {
      opts.headers["Content-Type"] = "application/json";
    }
    let response;
    try {
      response = await fetch(path, opts);
    } catch (error) {
      throw new Error("无法连接后端，请确认 python server.py 正在运行。");
    }
    let data = null;
    try {
      data = await response.json();
    } catch (error) {
      /* 非 JSON 响应 */
    }
    if (!response.ok) {
      throw new Error((data && data.error) || `请求失败（HTTP ${response.status}）`);
    }
    return data;
  }

  function toast(message, type = "info") {
    if (QUIET) return;
    const stack = $("#toastStack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast is-${type}`;
    el.textContent = message;
    stack.appendChild(el);
    while (stack.children.length > 3) stack.firstElementChild.remove();
    setTimeout(() => {
      el.classList.add("is-out");
      setTimeout(() => el.remove(), 260);
    }, 4200);
  }

  function setBtnBusy(button, busy, label = "处理中…") {
    if (!button) return;
    if (busy) {
      if (button.dataset.original !== undefined) return;
      button.dataset.original = button.innerHTML;
      button.disabled = true;
      button.innerHTML = `<span class="spinner"></span><span>${esc(label)}</span>`;
    } else if (button.dataset.original !== undefined) {
      button.innerHTML = button.dataset.original;
      delete button.dataset.original;
      button.disabled = false;
    }
  }

  function animateNumber(el, target, duration = 620) {
    if (!el) return;
    const reduced = document.documentElement.classList.contains("no-motion")
      || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const to = Number(target) || 0;
    if (reduced) { el.textContent = String(to); return; }
    const from = 0;
    const started = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - started) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = String(Math.round(from + (to - from) * eased));
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function download(filename, content, mime = "text/csv;charset=utf-8") {
    const payload = mime.startsWith("text/csv") ? "\ufeff" + content : content;
    const blob = new Blob([payload], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  function csvCell(value) {
    const text = String(value ?? "");
    return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }

  function toCsv(headers, rows) {
    return [headers, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n");
  }

  function stamp() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
  }

  function scrollToSection(selector) {
    if (window.innerWidth > 1024) return;
    const el = $(selector);
    if (!el) return;
    setTimeout(() => el.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
  }

  /* ---------------------------------------------------------- */
  /* 主题                                                        */
  /* ---------------------------------------------------------- */
  function initialTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (error) { /* ignore */ }
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function setTheme(theme, persist = true) {
    document.documentElement.dataset.theme = theme;
    const btn = $("#themeBtn");
    if (btn) btn.title = theme === "dark" ? "切换浅色模式" : "切换深色模式";
    if (persist) {
      try { localStorage.setItem(THEME_KEY, theme); } catch (error) { /* ignore */ }
    }
    if (state.batch) requestAnimationFrame(drawScatter);
  }

  /* ---------------------------------------------------------- */
  /* 视图路由                                                    */
  /* ---------------------------------------------------------- */
  function switchView(view, updateHash = true) {
    const valid = ["single", "batch", "bench"];
    if (!valid.includes(view)) view = "single";
    state.view = view;
    $$(".view-tab").forEach((tab) => {
      const active = tab.dataset.view === view;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    $$("[data-view-panel]").forEach((panel) => {
      const active = panel.dataset.viewPanel === view;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
    if (updateHash && window.location.hash !== `#${view}`) {
      history.replaceState(null, "", `#${view}`);
    }
    if (view === "batch" && state.batch) requestAnimationFrame(drawScatter);
    if (view === "bench" && !state.bench) renderBenchIntro();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function routeFromHash() {
    const hash = window.location.hash.replace("#", "");
    switchView(["single", "batch", "bench"].includes(hash) ? hash : "single", false);
  }

  /* ---------------------------------------------------------- */
  /* 健康状态 / 横幅                                             */
  /* ---------------------------------------------------------- */
  function renderEngineStatus() {
    const wrap = $("#engineStatus");
    if (!wrap) return;
    if (!state.health) {
      wrap.innerHTML = `<button class="engine-chip is-demo" type="button" data-open-guide><span class="dot"></span><span class="chip-name">服务未连接</span></button>`;
      return;
    }
    wrap.innerHTML = state.health.models.map((m) => {
      const real = Boolean(m.available);
      const tagHtml = real ? "" : `<span class="chip-tag">演示</span>`;
      return `<button class="engine-chip ${real ? "is-real" : "is-demo"}" type="button"
        data-open-guide title="${esc(m.name)} · ${esc(m.version)}${m.hint ? ` · ${esc(m.hint)}` : ""}">
        <span class="dot"></span><span class="chip-name">${esc(m.name)}</span>
        ${tagHtml}
      </button>`;
    }).join("");
  }

  function renderBanner() {
    const banner = $("#modeBanner");
    const text = $("#modeBannerText");
    if (!banner || !text) return;
    let dismissed = false;
    try { dismissed = sessionStorage.getItem(BANNER_KEY) === "1"; } catch (error) { /* ignore */ }
    if (!state.health || state.health.mode === "live" || dismissed) {
      banner.hidden = true;
      return;
    }
    banner.hidden = false;
    if (state.health.mode === "mixed") {
      text.textContent = "部分模型尚未就绪：未加载的模型暂由内置离线基线代替，结果会标注来源。";
    } else {
      text.textContent = "当前为离线演示模式：未检测到完整依赖或模型，分数由内置基线生成，仅用于预览界面与流程。";
    }
  }

  function updateGuideStatus() {
    const box = $("#guideStatus");
    if (!box) return;
    if (!state.health) {
      box.innerHTML = "<strong>后端未连接。</strong> 请先在项目目录运行 <code>python server.py</code>。";
      return;
    }
    const models = state.health.models || [];
    const real = models.filter((m) => m.available);
    if (state.health.mode === "live") {
      box.innerHTML = `<strong>真实模型已就绪。</strong> ${models.map((m) => esc(m.name)).join(" 与 ")} 正在使用真实推理，当前页面显示的就是模型输出。`;
    } else if (state.health.mode === "mixed") {
      box.innerHTML = `<strong>部分真实。</strong> 已就绪：${real.map((m) => esc(m.name)).join("、") || "无"}；其余模型使用离线基线。`;
    } else {
      box.innerHTML = "<strong>当前为离线演示模式。</strong> 下面三步安装依赖并准备权重后，重启服务即可自动切换为真实模型，前端无需改动。";
    }
  }

  /* ---------------------------------------------------------- */
  /* 样例 / 历史                                                 */
  /* ---------------------------------------------------------- */
  function initSamples() {
    const wrap = $("#sampleChips");
    if (!wrap || !state.samples) return;
    const samples = state.samples.single || [];
    wrap.innerHTML = samples.map((sample, index) => `
      <button class="sample-chip" type="button" data-sample="${index}" title="${esc(sample.text)}">
        <span class="tag">${esc(sample.tag)}</span>
        <span class="txt">${esc(sample.text)}</span>
      </button>`).join("");
  }

  function fillText(text) {
    const input = $("#textInput");
    if (!input) return;
    input.value = String(text || "");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.focus();
  }

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      state.history = Array.isArray(parsed) ? parsed.filter((h) => h && h.text).slice(0, 20) : [];
    } catch (error) {
      state.history = [];
    }
    renderHistory();
  }

  function saveHistory() {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, 20))); } catch (error) { /* ignore */ }
  }

  function addHistory(data) {
    const s = data.models?.snownlp;
    const b = data.models?.bert;
    if (!s || !b || s.score === null || b.score === null) return;
    state.history = state.history.filter((h) => h.text !== data.text);
    state.history.unshift({
      text: data.text,
      at: Date.now(),
      s: s.score,
      b: b.score,
      sl: s.label,
      bl: b.label,
    });
    state.history = state.history.slice(0, 12);
    saveHistory();
    renderHistory();
  }

  function renderHistory() {
    const list = $("#historyList");
    if (!list) return;
    if (!state.history.length) {
      list.innerHTML = `<p class="history-empty">分析过的文本会留在这里，点击可重新运行。</p>`;
      return;
    }
    list.innerHTML = state.history.slice(0, 6).map((h, index) => {
      const time = new Date(h.at || Date.now());
      const hm = `${String(time.getHours()).padStart(2, "0")}:${String(time.getMinutes()).padStart(2, "0")}`;
      return `<button class="history-item" type="button" data-history="${index}" title="${esc(h.text)}">
        <span class="history-text">${esc(h.text)}</span>
        <span class="history-meta">
          <span class="history-bars">
            <i style="--w:${pct(h.s)}%;--c:var(--snow)"></i>
            <i style="--w:${pct(h.b)}%;--c:var(--bert)"></i>
          </span>
          <span>S ${pct(h.s)} · B ${pct(h.b)}</span>
          <span>${hm}</span>
        </span>
      </button>`;
    }).join("");
  }

  /* ---------------------------------------------------------- */
  /* 单句分析                                                    */
  /* ---------------------------------------------------------- */
  function showSkeleton() {
    const stack = $("#resultStack");
    const empty = $("#emptyStage");
    if (!stack) return;
    empty.hidden = true;
    stack.hidden = false;
    stack.innerHTML = `
      <div class="skeleton-stack">
        <div class="skel skel-verdict"></div>
        <div class="skel-row">
          <div class="skel skel-card"></div>
          <div class="skel skel-card"></div>
        </div>
        <div class="skel" style="height:206px"></div>
      </div>`;
  }

  function showEmpty() {
    const stack = $("#resultStack");
    const empty = $("#emptyStage");
    if (!stack || !empty) return;
    stack.hidden = true;
    stack.innerHTML = "";
    empty.hidden = false;
  }

  async function analyze() {
    const input = $("#textInput");
    if (!input || state.loading.single) return;
    const text = input.value.trim();
    if (!text) {
      toast("先输入一段文本，再开始分析。", "error");
      input.focus();
      return;
    }
    const button = $("#analyzeBtn");
    state.loading.single = true;
    setBtnBusy(button, true, "正在对比…");
    showSkeleton();
    try {
      const data = await api(API.analyze, {
        method: "POST",
        body: JSON.stringify({ text, segment: $("#segmentToggle").checked }),
      });
      state.result = data;
      renderResult(data);
      if ($("#historyToggle").checked) addHistory(data);
      scrollToSection("#resultStack");
    } catch (error) {
      toast(error.message, "error");
      if (state.result) renderResult(state.result);
      else showEmpty();
    } finally {
      state.loading.single = false;
      setBtnBusy(button, false);
    }
  }

  function verdictHtml(data) {
    const a = data.agreement || {};
    const s = data.models?.snownlp || {};
    const b = data.models?.bert || {};
    const kind = a.agree === null || a.agree === undefined ? "is-muted" : a.agree ? "is-agree" : "is-diverge";
    const icon = a.agree === false
      ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M12 8v5M12 16.5h.01"/><path d="M10.3 3.9 2.8 17a2 2 0 0 0 1.7 3h15a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/></svg>`
      : a.agree === null || a.agree === undefined
        ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5h.01"/></svg>`
        : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m4 12.5 5 5L20 6.5"/></svg>`;

    return `<section class="verdict ${kind}">
      <div class="verdict-main">
        <span class="verdict-icon">${icon}</span>
        <div>
          <span class="kicker">对比结论</span>
          <h2>${esc(a.headline || "分析完成")}</h2>
          <p>${esc(a.note || "")}</p>
        </div>
      </div>
      <div class="verdict-side">
        <div class="verdict-stat"><strong>${s.score === null || s.score === undefined ? "—" : pct(s.score)}<small>${s.score === null || s.score === undefined ? "" : "%"}</small></strong><span>词频模型 正向</span></div>
        <div class="verdict-stat"><strong>${b.score === null || b.score === undefined ? "—" : pct(b.score)}<small>${b.score === null || b.score === undefined ? "" : "%"}</small></strong><span>语义模型 正向</span></div>
        <div class="verdict-stat"><strong>${a.index === null || a.index === undefined ? "—" : a.index}</strong><span>分歧指数</span></div>
      </div>
    </section>`;
  }

  function evidenceHtml(model) {
    const detail = model.detail || {};
    const keywords = Array.isArray(detail.keywords) ? detail.keywords : [];
    const features = Array.isArray(detail.features) ? detail.features : [];
    const hits = Array.isArray(detail.hits) ? detail.hits : [];
    const weights = {};
    hits.forEach((hit) => { if (hit && hit.word) weights[hit.word] = hit.weight; });

    const chips = [];
    keywords.slice(0, 5).forEach((word) => {
      const weight = weights[word];
      const cls = weight > 0 ? "up" : weight < 0 ? "down" : "";
      const valText = typeof weight === "number" && weight !== 0
        ? ` ${weight > 0 ? "+" : ""}${weight.toFixed(2)}`
        : "";
      chips.push(`<span class="evidence-chip ${cls}" title="${esc(word)}${valText}">${esc(word)}${valText}</span>`);
    });
    features.slice(0, 3).forEach((feature) => {
      chips.push(`<span class="evidence-chip">${esc(feature)}</span>`);
    });

    const label = keywords.length ? "命中线索" : "语境线索";
    if (!chips.length) {
      const hint = model.id === "bert"
        ? (model.source === "real" ? "多处语境一致支撑，不依赖单一关键词" : "未命中情感词，按分句语境判断")
        : "未命中情感词，按整段统计判断";
      return `<div class="model-evidence"><div class="evidence-label">${label}</div><span class="evidence-empty">${hint}</span></div>`;
    }
    return `<div class="model-evidence">
      <div class="evidence-label">${label}</div>
      <div class="evidence-chips">${chips.join("")}</div>
    </div>`;
  }

  function modelCard(model, id) {
    const isBert = id === "bert";
    const letter = isBert ? "语" : "词";
    const klass = isBert ? "model-bert" : "model-snow";
    const source = sourceClass(model.source);
    const sourcePill = model.source === "real"
      ? ""
      : `<span class="source-pill ${source}">${esc(model.source_label || sourceLabel(model.source))}</span>`;
    const head = `<header class="model-head">
      <div class="model-id">
        <span class="model-logo">${letter}</span>
        <div><h3>${esc(model.name)}</h3><p>${esc(model.subtitle)}</p></div>
      </div>
      ${sourcePill}
    </header>`;

    if (model.error) {
      return `<article class="model-card ${klass} is-error">
        ${head}
        <div class="model-error">${esc(model.error)}</div>
      </article>`;
    }

    const score = Number(model.score) || 0;
    const circumference = 2 * Math.PI * 42;
    const offset = circumference * (1 - score);
    const ringColor = `var(${scoreColorVar(score)})`;
    return `<article class="model-card ${klass}">
      ${head}
      <div class="model-main">
        <div class="score-ring" style="--ring-color:${ringColor}">
          <svg viewBox="0 0 100 100" aria-hidden="true">
            <circle class="ring-track" cx="50" cy="50" r="42"></circle>
            <circle class="ring-progress" cx="50" cy="50" r="42"
              style="stroke-dasharray:${circumference.toFixed(2)};stroke-dashoffset:${circumference.toFixed(2)}"
              data-offset="${offset.toFixed(2)}"></circle>
          </svg>
          <div class="ring-center">
            <span class="ring-num" data-count="${pct(score)}">0</span><span class="ring-unit">%</span>
          </div>
        </div>
        <div class="model-verdict">
          <span class="polarity-chip ${esc(model.label)}">${esc(model.label_text)}</span>
          <p class="model-caption">正面概率</p>
          <p class="model-meta">置信度 ${pct(model.confidence)}% · ${latency(model.latency_ms)} ms</p>
        </div>
      </div>
      <div class="model-stats">
        <div><span>倾向强度</span><strong>${Math.round(Math.abs(score - 0.5) * 200)}%</strong></div>
        <div><span>线索</span><strong>${(model.detail?.keywords?.length || 0) + (model.detail?.features?.length || 0) || "—"}</strong></div>
        <div><span>耗时</span><strong>${latency(model.latency_ms)} ms</strong></div>
      </div>
      ${evidenceHtml(model)}
      ${model.notice ? `<p class="model-notice">${esc(model.notice)}</p>` : ""}
    </article>`;
  }

  function scaleHtml(data) {
    const s = data.models?.snownlp || {};
    const b = data.models?.bert || {};
    const a = data.agreement || {};
    const valid = s.score !== null && s.score !== undefined && b.score !== null && b.score !== undefined;
    const sp = valid ? pct(s.score) : 50;
    const bp = valid ? pct(b.score) : 50;
    const left = Math.min(sp, bp);
    const width = Math.abs(sp - bp);
    const note = valid
      ? esc(a.note || "")
      : "至少一个模型没有返回结果，暂时无法计算分歧。";
    return `<section class="panel scale-panel">
      <div class="scale-head">
        <div><span class="kicker">DIVERGENCE</span><h3 class="section-title">分歧标尺</h3></div>
        <span class="delta-chip">Δ ${valid ? Math.abs(sp - bp) : "—"}</span>
      </div>
      <div class="dual-scale">
        <div class="scale-track"></div>
        <div class="scale-neutral"></div>
        ${valid ? `
          <div class="scale-connect" style="left:${left}%;width:${width}%"></div>
          <div class="scale-marker snow" style="left:${sp}%">
            <span class="marker-line"></span><span class="marker-pin"></span>
            <span class="marker-label">词 ${sp}</span>
          </div>
          <div class="scale-marker bert" style="left:${bp}%">
            <span class="marker-line"></span><span class="marker-pin"></span>
            <span class="marker-label">语 ${bp}</span>
          </div>` : ""}
        <div class="scale-ticks">
          <span>负面 0</span><span class="q1">40</span><span class="mid">中性</span><span class="q3">60</span><span>正面 100</span>
        </div>
      </div>
      <p class="scale-note">${note}</p>
    </section>`;
  }

  function sentenceRow(sentence, index) {
    const s = sentence.snownlp || {};
    const b = sentence.bert || {};
    const agree = s.label === b.label;
    const delta = Math.abs((s.score || 0) - (b.score || 0));
    const sTone = tone(s.score);
    const bTone = tone(b.score);
    return `<tr class="${agree ? "" : "is-divergent"}" data-agree="${agree}">
      <td class="sent-text"><span class="seg-no">${String(index + 1).padStart(2, "0")}</span>${esc(sentence.text)}</td>
      <td><div class="score-cell">
        <span class="mini-track"><span class="mini-fill ${sTone === "pos" ? "" : sTone}" style="width:${pct(s.score)}%"></span></span>
        <span class="score-val">${pct(s.score)}</span><span class="label-mini">${esc(s.label_text)}</span>
      </div></td>
      <td><div class="score-cell">
        <span class="mini-track"><span class="mini-fill ${bTone === "pos" ? "" : bTone}" style="width:${pct(b.score)}%"></span></span>
        <span class="score-val">${pct(b.score)}</span><span class="label-mini">${esc(b.label_text)}</span>
      </div></td>
      <td><span class="delta-pill">${Math.round(delta * 100)}</span></td>
      <td><span class="agree-mark ${agree ? "yes" : "no"}">${agree
        ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="m5 12 4 4L19 6"/></svg>一致`
        : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 8v4M12 15.5h.01"/></svg>分歧`}</span></td>
    </tr>`;
  }

  function sentencesHtml(data) {
    const sentences = data.sentences || [];
    if (sentences.length <= 1) return "";
    const rows = sentences.map((sentence, index) => sentenceRow(sentence, index)).join("");
    const divergences = sentences.filter((s) => s.snownlp.label !== s.bert.label).length;
    return `<section class="panel sentence-panel">
      <div class="section-head">
        <div><span class="kicker">SENTENCE</span><h3>逐句对照</h3></div>
        <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">
          <span class="counter">${sentences.length} 句 · ${divergences} 处分歧</span>
          <label class="mini-toggle"><input type="checkbox" id="onlyDiff" ${state.onlyDiff ? "checked" : ""} />仅看分歧</label>
        </div>
      </div>
      <div class="table-scroll">
        <table class="compare-table" id="sentenceTable">
          <thead><tr><th>句子</th><th>传统词频</th><th>上下文语义</th><th>Δ</th><th>结论</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="evidence-empty" id="sentenceEmpty" hidden style="padding-top:10px">这一组句子没有分歧。</p>
    </section>`;
  }

  function renderResult(data) {
    const stack = $("#resultStack");
    const empty = $("#emptyStage");
    if (!stack) return;
    const s = data.models?.snownlp;
    const b = data.models?.bert;
    stack.innerHTML = [
      verdictHtml(data),
      `<div class="model-grid">${s ? modelCard(s, "snownlp") : ""}${b ? modelCard(b, "bert") : ""}</div>`,
      scaleHtml(data),
      sentencesHtml(data),
    ].join("");
    empty.hidden = true;
    stack.hidden = false;

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        $$(".ring-progress", stack).forEach((circle) => {
          circle.style.strokeDashoffset = circle.dataset.offset;
        });
      });
    });
    $$(".ring-num", stack).forEach((el) => animateNumber(el, Number(el.dataset.count) || 0));

    const filter = $("#onlyDiff");
    if (filter) {
      filter.addEventListener("change", () => {
        state.onlyDiff = filter.checked;
        applySentenceFilter();
      });
      applySentenceFilter();
    }
  }

  function applySentenceFilter() {
    const table = $("#sentenceTable");
    if (!table) return;
    let visible = 0;
    $$("tbody tr", table).forEach((row) => {
      const hide = state.onlyDiff && row.dataset.agree === "true";
      row.hidden = hide;
      if (!hide) visible += 1;
    });
    const empty = $("#sentenceEmpty");
    if (empty) empty.hidden = visible > 0;
  }

  /* ---------------------------------------------------------- */
  /* 批量对比                                                    */
  /* ---------------------------------------------------------- */
  function batchLines() {
    const input = $("#batchInput");
    if (!input) return [];
    return input.value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  }

  function updateBatchCount() {
    const lines = batchLines();
    const counter = $("#batchCount");
    if (!counter) return;
    counter.textContent = `${lines.length} / 200`;
    counter.style.color = lines.length > 200 ? "var(--neg)" : "";
  }

  function fillBatchSamples() {
    const input = $("#batchInput");
    if (!input || !state.samples) return;
    input.value = (state.samples.batch || []).join("\n");
    updateBatchCount();
    toast(`已载入 ${(state.samples.batch || []).length} 条示例。`, "success");
  }

  async function runBatch() {
    if (state.loading.batch) return;
    const lines = batchLines();
    if (!lines.length) {
      toast("先粘贴几行文本，或者载入示例。", "error");
      $("#batchInput")?.focus();
      return;
    }
    if (lines.length > 200) toast("一次最多 200 条，已截取前 200 条。", "info");
    const button = $("#batchRun");
    state.loading.batch = true;
    setBtnBusy(button, true, "运行中…");
    try {
      const data = await api(API.batch, {
        method: "POST",
        body: JSON.stringify({ texts: lines.slice(0, 200) }),
      });
      state.batch = data;
      renderBatch(data);
      scrollToSection("#batchSummary");
    } catch (error) {
      toast(error.message, "error");
    } finally {
      state.loading.batch = false;
      setBtnBusy(button, false);
    }
  }

  function renderBatch(data) {
    const summary = $("#batchSummary");
    const results = $("#batchResults");
    if (!summary || !results) return;
    const sum = data.summary || {};
    const rows = data.rows || [];
    summary.innerHTML = `
      <div class="batch-source">
        ${["snownlp", "bert"].map((key) => {
          const model = data.models?.[key];
          if (!model) return "";
          return `<span class="source-pill ${sourceClass(model.source)}" title="${esc(model.notice || model.error || "")}">${esc(model.name)} · ${esc(model.source_label)}</span>`;
        }).join("")}
        <span class="batch-elapsed">总耗时 ${latency(data.elapsed_ms)} ms</span>
      </div>
      <div class="stat-grid">
        <div class="stat-tile"><span>样本数</span><strong>${data.count}</strong><em>一次推理批次</em></div>
        <div class="stat-tile"><span>一致率</span><strong>${sum.agreement_rate == null ? "—" : pct(sum.agreement_rate)}<small>${sum.agreement_rate == null ? "" : "%"}</small></strong><em>三档判定相同</em></div>
        <div class="stat-tile"><span>平均 |Δ|</span><strong>${sum.mean_abs_delta == null ? "—" : pct(sum.mean_abs_delta)}</strong><em>分数差（百分点）</em></div>
        <div class="stat-tile"><span>正向占比</span><strong>${sum.positive_rate_snownlp == null ? "—" : pct(sum.positive_rate_snownlp)}<small>${sum.positive_rate_snownlp == null ? "" : `% / ${pct(sum.positive_rate_bert)}%`}</small></strong><em>词频 / 语义</em></div>
      </div>
      <div class="panel chart-panel">
        <div class="chart-head">
          <div><span class="kicker">SCATTER</span><h3>逐条分布</h3></div>
          <span class="counter">${latency(data.elapsed_ms)} ms</span>
        </div>
        <div class="chart-wrap"><canvas id="scatterCanvas"></canvas></div>
        <div class="chart-legend">
          <span><i style="background:var(--pos)"></i>结论一致</span>
          <span><i style="background:var(--amber)"></i>结论分歧</span>
          <span><i style="background:var(--line-strong);border-radius:1px;height:1px;width:12px"></i>对角线 = 两模型同分</span>
          <span>右下方 = 词频模型更乐观</span>
        </div>
      </div>`;

    results.innerHTML = `
      <section class="panel batch-results">
        <div class="panel-toolbar">
          <div><span class="kicker">ROWS</span><h3 class="section-title" style="font-size:16px;margin-top:2px">逐条结果</h3></div>
          <div class="toolbar-actions">
            <button class="export-btn" type="button" data-export="batch-csv">导出 CSV</button>
            <button class="export-btn" type="button" data-export="batch-json">导出 JSON</button>
          </div>
        </div>
        <div class="batch-table-wrap">
          <table class="data-table">
            <thead><tr><th class="col-index">#</th><th>文本</th><th>传统词频</th><th>上下文语义</th><th>Δ</th><th>一致性</th></tr></thead>
            <tbody>${rows.map(batchRow).join("")}</tbody>
          </table>
        </div>
      </section>`;
    requestAnimationFrame(drawScatter);
  }

  function batchRow(row) {
    const s = row.snownlp;
    const b = row.bert;
    const delta = row.delta === undefined ? "—" : Math.round(row.delta * 100);
    return `<tr>
      <td class="col-index">${row.index}</td>
      <td class="text-cell"><span>${esc(row.text)}</span></td>
      <td>${batchScoreCell(s)}</td>
      <td>${batchScoreCell(b)}</td>
      <td><span class="delta-pill">${delta}</span></td>
      <td>${row.agree === undefined ? "—" : `<span class="badge ${row.agree ? "pos" : "amber"}">${row.agree ? "一致" : "分歧"}</span>`}</td>
    </tr>`;
  }

  function batchScoreCell(cell) {
    if (!cell) return "—";
    const t = tone(cell.score);
    return `<div class="score-cell">
      <span class="mini-track"><span class="mini-fill ${t === "pos" ? "" : t}" style="width:${pct(cell.score)}%"></span></span>
      <span class="score-val">${pct(cell.score)}</span>
      <span class="badge ${t === "pos" ? "pos" : t === "neg" ? "neg" : "ghost"}">${esc(cell.label_text)}</span>
    </div>`;
  }

  function drawScatter() {
    const canvas = $("#scatterCanvas");
    if (!canvas || !state.batch) return;
    const rows = (state.batch.rows || []).filter((r) => r.snownlp && r.bert);
    const wrap = canvas.parentElement;
    if (!wrap) return;
    const w = Math.max(280, wrap.clientWidth);
    const h = 286;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const css = getComputedStyle(document.documentElement);
    const color = (name) => css.getPropertyValue(name).trim();
    const line = color("--line");
    const muted = color("--muted");
    const pos = color("--pos");
    const amber = color("--amber");
    const neutralSoft = color("--neutral-soft");
    const surface = color("--surface");

    const pad = { l: 42, r: 16, t: 16, b: 36 };
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;
    const X = (v) => pad.l + v * plotW;
    const Y = (v) => pad.t + (1 - v) * plotH;

    ctx.fillStyle = neutralSoft;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(X(0.4), Y(0.6), plotW * 0.2, plotH * 0.2);
    ctx.globalAlpha = 1;

    ctx.strokeStyle = line;
    ctx.lineWidth = 1;
    ctx.font = '10px "Cascadia Code", Consolas, monospace';
    ctx.fillStyle = muted;
    [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
      ctx.beginPath();
      ctx.moveTo(X(tick), Y(0));
      ctx.lineTo(X(tick), Y(1));
      ctx.moveTo(X(0), Y(tick));
      ctx.lineTo(X(1), Y(tick));
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(Math.round(tick * 100)), X(tick), h - 20);
      ctx.textAlign = "right";
      ctx.fillText(String(Math.round(tick * 100)), pad.l - 7, Y(tick) + 3);
    });

    ctx.setLineDash([4, 5]);
    ctx.strokeStyle = color("--line-strong");
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    ctx.lineTo(X(1), Y(1));
    ctx.stroke();
    ctx.setLineDash([]);

    rows.forEach((row) => {
      const x = X(row.snownlp.score);
      const y = Y(row.bert.score);
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = row.agree ? pos : amber;
      ctx.globalAlpha = 0.88;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = surface;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });

    ctx.fillStyle = muted;
    ctx.font = '10px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.textAlign = "right";
    ctx.fillText("词频模型 正向概率 →", w - pad.r, h - 5);
    ctx.save();
    ctx.translate(12, pad.t + 4);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "right";
    ctx.fillText("语义模型 正向概率 →", 0, 0);
    ctx.restore();
  }

  function exportBatch(format) {
    if (!state.batch) return;
    const rows = state.batch.rows || [];
    if (format === "batch-json") {
      download(`sentiscope-batch-${stamp()}.json`, JSON.stringify(state.batch, null, 2), "application/json;charset=utf-8");
      toast("已导出 JSON。", "success");
      return;
    }
    const csv = toCsv(
      ["序号", "文本", "传统词频分数", "传统词频判定", "上下文语义分数", "上下文语义判定", "绝对差", "一致性"],
      rows.map((row) => [
        row.index,
        row.text,
        row.snownlp ? pct(row.snownlp.score) : "",
        row.snownlp ? row.snownlp.label_text : "",
        row.bert ? pct(row.bert.score) : "",
        row.bert ? row.bert.label_text : "",
        row.delta === undefined ? "" : Math.round(row.delta * 100),
        row.agree === undefined ? "" : row.agree ? "一致" : "分歧",
      ]),
    );
    download(`sentiscope-batch-${stamp()}.csv`, csv);
    toast("已导出 CSV。", "success");
  }

  /* ---------------------------------------------------------- */
  /* 基准评测                                                    */
  /* ---------------------------------------------------------- */
  function renderBenchIntro() {
    const body = $("#benchBody");
    if (!body || state.bench) return;
    const meta = state.samples?.benchmark || {};
    const size = meta.size || state.health?.benchmark_size || 46;
    body.innerHTML = `
      <div class="panel placeholder-panel" style="min-height:340px">
        <span class="kicker">BENCHMARK</span>
        <h2 style="font-size:25px;letter-spacing:-.03em;margin:8px 0 8px">${esc(meta.name || "中文情感基准")}</h2>
        <p>${esc(meta.description || "在同一批人工标注样本上对比两个模型的判定表现。")}</p>
        <div class="dataset-meta">
          <span class="badge ghost">${size} 条样本</span>
          <span class="badge pos">正负均衡</span>
          <span class="badge amber">判定阈值 0.5</span>
          <span class="badge ghost">否定 / 转折 / 反讽</span>
        </div>
        <button class="btn btn-primary" type="button" id="benchIntroRun" style="margin-top:20px">运行评测</button>
      </div>`;
    const run = $("#benchIntroRun");
    if (run) run.addEventListener("click", runBench);
  }

  async function runBench() {
    if (state.loading.bench) return;
    state.loading.bench = true;
    setBtnBusy($("#benchRun"), true, "评测中…");
    const body = $("#benchBody");
    if (body) {
      body.innerHTML = `
        <div class="skel skel-verdict"></div>
        <div class="skel-row"><div class="skel skel-card"></div><div class="skel skel-card"></div></div>
        <div class="skel" style="height:300px"></div>`;
    }
    try {
      const data = await api(`${API.benchmark}?force=1`);
      state.bench = data;
      state.benchFilter = "all";
      renderBench(data);
      toast(`评测完成：${data.rows.length} 条样本，用时 ${latency(data.elapsed_ms)} ms。`, "success");
    } catch (error) {
      toast(error.message, "error");
      if (state.bench) renderBench(state.bench);
      else renderBenchIntro();
    } finally {
      state.loading.bench = false;
      setBtnBusy($("#benchRun"), false);
    }
  }

  function benchCard(entry, isBert) {
    const metric = entry.metrics;
    const klass = isBert ? "bert" : "";
    const metaText = entry.source === "real"
      ? (entry.latency_ms ? `${latency(entry.latency_ms)} ms` : "")
      : `${esc(entry.source_label)}${entry.latency_ms ? ` · ${latency(entry.latency_ms)} ms` : ""}`;
    const sourcePill = entry.source === "real"
      ? ""
      : `<span class="source-pill ${sourceClass(entry.source)}">${esc(entry.source_label)}</span>`;
    const head = `<header class="bench-card-head">
      <div><h3>${esc(entry.name)}</h3><p>${metaText}</p></div>
      ${sourcePill}
    </header>`;
    if (!metric) {
      return `<article class="bench-card ${klass}">${head}<div class="model-error">${esc(entry.error || "模型没有返回评测结果")}</div></article>`;
    }
    const [[tn, fp], [fn, tp]] = metric.confusion.matrix;
    const row = (label, key) => `<div class="metric-row"><span>${label}</span>
      <div class="metric-bar"><i style="width:${pct1(metric[key])}%"></i></div>
      <em>${pct1(metric[key])}%</em></div>`;
    return `<article class="bench-card ${klass}">
      ${head}
      <div class="acc-block"><strong>${pct1(metric.accuracy)}<small>%</small></strong><span>准确率</span></div>
      <div class="metric-list">
        ${row("精确率", "precision")}
        ${row("召回率", "recall")}
        ${row("F1", "f1")}
        ${row("宏平均 F1", "macro_f1")}
      </div>
      <div class="confusion-wrap">
        <div class="confusion-title">混淆矩阵 · 实际 ↓ / 预测 →</div>
        <div class="confusion">
          <div class="conf-corner"></div><div class="conf-head">负面</div><div class="conf-head">正面</div>
          <div class="conf-row-label">负面</div>
          <div class="conf-cell ${tn ? "hit" : ""}">${tn}</div>
          <div class="conf-cell ${fp ? "miss" : ""}">${fp}</div>
          <div class="conf-row-label">正面</div>
          <div class="conf-cell ${fn ? "miss" : ""}">${fn}</div>
          <div class="conf-cell ${tp ? "hit" : ""}">${tp}</div>
        </div>
      </div>
      ${entry.notice ? `<p class="model-notice">${esc(entry.notice)}</p>` : ""}
    </article>`;
  }

  function benchTakeaway(data) {
    const s = data.models?.snownlp?.metrics;
    const b = data.models?.bert?.metrics;
    if (!s || !b) return "至少一个模型没有完成评测，暂时无法给出对照结论。";
    const diff = (b.accuracy - s.accuracy) * 100;
    const shared = data.rows.filter((row) => row.snownlp && row.bert && !row.snownlp.correct && !row.bert.correct).length;
    const disagrees = data.agreement?.disagreements ?? 0;
    let leader;
    if (Math.abs(diff) < 0.05) leader = "两个模型的准确率基本持平";
    else if (diff > 0) leader = `<strong>上下文语义模型准确率领先 ${diff.toFixed(1)} 个百分点</strong>`;
    else leader = `<strong>传统词频模型准确率领先 ${Math.abs(diff).toFixed(1)} 个百分点</strong>`;
    const demo = data.mode === "live" ? "" : "（演示基线，仅示意流程）";
    return `${leader}${demo}；两者在 ${shared} 条样本上同时判错，${disagrees} 条样本结论不一致。`;
  }

  function renderBench(data) {
    const body = $("#benchBody");
    if (!body) return;
    const s = data.models?.snownlp;
    const b = data.models?.bert;
    const agreement = data.agreement || {};
    const counts = {
      all: data.rows.length,
      disagree: data.rows.filter((row) => row.agree === false).length,
      snowwrong: data.rows.filter((row) => row.snownlp && !row.snownlp.correct).length,
      bertwrong: data.rows.filter((row) => row.bert && !row.bert.correct).length,
    };
    const modeNote = data.mode === "live"
      ? "当前为真实模型输出，指标反映实际表现。"
      : "当前为离线演示基线，以下指标仅用于展示评测流程，不代表真实模型性能。";

    body.innerHTML = `
      <section class="panel bench-overview">
        <div class="bench-dataset">
          <span class="kicker">DATASET</span>
          <h2>${esc(data.dataset.name)}</h2>
          <p>${esc(data.dataset.description)}</p>
          <div class="dataset-meta">
            <span class="badge ghost">${data.dataset.size} 条样本</span>
            <span class="badge pos">${data.dataset.positive} 正面</span>
            <span class="badge neg">${data.dataset.negative} 负面</span>
            <span class="badge amber">阈值 ${data.dataset.threshold}</span>
            <span class="badge ghost">用时 ${latency(data.elapsed_ms)} ms</span>
          </div>
        </div>
        <div class="bench-agreement">
          <div><strong>${agreement.rate === null || agreement.rate === undefined ? "—" : pct(agreement.rate)}<small>%</small></strong><span>两模型一致率</span></div>
          <div><strong>${agreement.disagreements ?? "—"}</strong><span>分歧样本</span></div>
          <div><strong>${agreement.mean_abs_delta === null || agreement.mean_abs_delta === undefined ? "—" : pct(agreement.mean_abs_delta)}</strong><span>平均 |Δ|</span></div>
        </div>
      </section>

      <div class="bench-takeaway">
        <span class="takeaway-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.4c.6.6 1 1.4 1 2.1h6c0-.7.4-1.5 1-2.1A6 6 0 0 0 12 3Z"/></svg></span>
        <div><span class="kicker">TAKEAWAY</span><p>${benchTakeaway(data)}</p></div>
      </div>

      <div class="bench-grid">
        ${s ? benchCard(s, false) : ""}
        ${b ? benchCard(b, true) : ""}
      </div>

      <section class="panel">
        <div class="panel-toolbar">
          <div><span class="kicker">SAMPLES</span><h3 class="section-title" style="font-size:16px;margin-top:2px">逐条核验</h3></div>
          <div class="bench-actions">
            <button class="export-btn" type="button" data-export="bench">导出 CSV</button>
            <div class="filter-row" id="benchFilters">
              ${[["all", "全部"], ["disagree", "仅分歧"], ["snowwrong", "词频模型 错"], ["bertwrong", "语义模型 错"]].map(([key, label]) => `
                <button class="filter-btn ${state.benchFilter === key ? "is-active" : ""}" type="button" data-bench-filter="${key}">
                  ${label} <span style="opacity:.65">${counts[key]}</span>
                </button>`).join("")}
            </div>
          </div>
        </div>
        <div class="bench-table-wrap">
          <table class="data-table bench-table">
            <thead><tr><th class="col-index">#</th><th>文本</th><th>标注</th><th>传统词频</th><th>上下文语义</th><th>一致性</th></tr></thead>
            <tbody id="benchRows"></tbody>
          </table>
        </div>
        <p class="bench-footnote">二分类判定阈值为 0.5，分数为正向概率；✓ / ✕ 表示是否与人工标注一致。${modeNote}</p>
      </section>`;
    renderBenchRows();
  }

  function benchRow(row) {
    const s = row.snownlp;
    const b = row.bert;
    const diff = row.difficulty && row.difficulty !== "easy"
      ? `<span class="difficulty-tag">${row.difficulty === "hard" ? "困难" : "中等"}</span>`
      : "";
    return `<tr>
      <td class="col-index">${row.index}</td>
      <td class="text-cell"><span>${esc(row.text)}</span></td>
      <td><span class="badge ${row.label === "positive" ? "pos" : "neg"}">${esc(row.label_text)}</span>${diff}</td>
      <td>${benchScore(s)}</td>
      <td>${benchScore(b)}</td>
      <td>${row.agree === undefined ? "—" : `<span class="badge ${row.agree ? "pos" : "amber"}">${row.agree ? "一致" : "分歧"}</span>`}</td>
    </tr>`;
  }

  function benchScore(cell) {
    if (!cell) return "—";
    const t = tone(cell.score);
    return `<div class="score-cell">
      <span class="mini-track"><span class="mini-fill ${t === "pos" ? "" : t}" style="width:${pct(cell.score)}%"></span></span>
      <span class="score-val">${pct(cell.score)}</span>
      <span class="mark ${cell.correct ? "ok" : "no"}">${cell.correct ? "✓" : "✕"}</span>
    </div>`;
  }

  function renderBenchRows() {
    const tbody = $("#benchRows");
    if (!tbody || !state.bench) return;
    const filter = state.benchFilter;
    const rows = state.bench.rows.filter((row) => {
      if (filter === "disagree") return row.agree === false;
      if (filter === "snowwrong") return row.snownlp && !row.snownlp.correct;
      if (filter === "bertwrong") return row.bert && !row.bert.correct;
      return true;
    });
    tbody.innerHTML = rows.length
      ? rows.map(benchRow).join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--muted);padding:26px">没有符合条件的样本。</td></tr>`;
  }

  function setBenchFilter(filter) {
    state.benchFilter = filter;
    $$("#benchFilters [data-bench-filter]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.benchFilter === filter);
    });
    renderBenchRows();
  }

  function exportBench() {
    if (!state.bench) return;
    const rows = state.bench.rows;
    const csv = toCsv(
      ["序号", "文本", "人工标注", "难度", "传统词频分数", "传统词频判定", "传统词频正确", "上下文语义分数", "上下文语义判定", "上下文语义正确", "一致性"],
      rows.map((row) => [
        row.index,
        row.text,
        row.label_text,
        row.difficulty || "",
        row.snownlp ? pct(row.snownlp.score) : "",
        row.snownlp ? row.snownlp.pred_text : "",
        row.snownlp ? (row.snownlp.correct ? "是" : "否") : "",
        row.bert ? pct(row.bert.score) : "",
        row.bert ? row.bert.pred_text : "",
        row.bert ? (row.bert.correct ? "是" : "否") : "",
        row.agree === undefined ? "" : row.agree ? "一致" : "分歧",
      ]),
    );
    download(`sentiscope-benchmark-${stamp()}.csv`, csv);
    toast("已导出评测明细。", "success");
  }

  /* ---------------------------------------------------------- */
  /* 事件绑定                                                    */
  /* ---------------------------------------------------------- */
  function bindEvents() {
    $("#themeBtn")?.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      setTheme(next);
    });

    $$(".view-tab").forEach((tab) => {
      tab.addEventListener("click", () => switchView(tab.dataset.view));
    });
    window.addEventListener("hashchange", () => {
      const view = window.location.hash.replace("#", "");
      if (["single", "batch", "bench"].includes(view)) switchView(view, false);
    });

    const topbar = $("#topbar");
    const onScroll = () => topbar?.classList.toggle("is-scrolled", window.scrollY > 8);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    $("#guideBtn")?.addEventListener("click", openGuide);
    document.addEventListener("click", (event) => {
      if (event.target.closest("[data-open-guide]")) {
        event.preventDefault();
        openGuide();
      }
      if (event.target.closest("[data-close-dialog]")) closeGuide();
      const filter = event.target.closest("[data-bench-filter]");
      if (filter) setBenchFilter(filter.dataset.benchFilter);
      const exportButton = event.target.closest("[data-export]");
      if (exportButton) {
        const kind = exportButton.dataset.export;
        if (kind.startsWith("batch-")) exportBatch(kind);
        if (kind === "bench") exportBench();
      }
      const sample = event.target.closest("[data-sample]");
      if (sample) {
        const item = state.samples?.single?.[Number(sample.dataset.sample)];
        if (item) {
          fillText(item.text);
          toast("示例已填入，点「开始对比分析」或按 Ctrl + Enter。", "info");
        }
      }
      const emptyFill = event.target.closest("[data-fill-sample]");
      if (emptyFill) {
        const item = state.samples?.single?.[Number(emptyFill.dataset.fillSample)];
        if (item) {
          fillText(item.text);
          analyze();
        }
      }
    });

    const dialog = $("#guideDialog");
    dialog?.addEventListener("click", (event) => {
      if (event.target === dialog) closeGuide();
    });

    $("#bannerClose")?.addEventListener("click", () => {
      $("#modeBanner").hidden = true;
      try { sessionStorage.setItem(BANNER_KEY, "1"); } catch (error) { /* ignore */ }
    });

    $("#clearBtn")?.addEventListener("click", () => {
      fillText("");
      showEmpty();
      state.result = null;
      toast("已清空输入。", "info");
    });
    $("#analyzeBtn")?.addEventListener("click", analyze);

    const input = $("#textInput");
    input?.addEventListener("input", () => {
      const count = input.value.length;
      const counter = $("#charCount");
      if (counter) {
        counter.textContent = `${count} / 1000`;
        counter.style.color = count > 950 ? "var(--neg)" : "";
      }
    });
    input?.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        analyze();
      }
    });

    $("#historyList")?.addEventListener("click", (event) => {
      const button = event.target.closest("[data-history]");
      if (!button) return;
      const entry = state.history[Number(button.dataset.history)];
      if (!entry) return;
      fillText(entry.text);
      analyze();
    });
    $("#clearHistory")?.addEventListener("click", () => {
      state.history = [];
      saveHistory();
      renderHistory();
      toast("历史已清空。", "info");
    });

    $("#batchSampleBtn")?.addEventListener("click", fillBatchSamples);
    $("#batchClear")?.addEventListener("click", () => {
      const area = $("#batchInput");
      if (area) area.value = "";
      updateBatchCount();
    });
    $("#batchInput")?.addEventListener("input", updateBatchCount);
    $("#batchRun")?.addEventListener("click", runBatch);
    $("#benchRun")?.addEventListener("click", runBench);

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(drawScatter, 160);
    });
  }

  function openGuide() {
    updateGuideStatus();
    const dialog = $("#guideDialog");
    if (dialog && !dialog.open) dialog.showModal();
  }

  function closeGuide() {
    const dialog = $("#guideDialog");
    if (dialog?.open) dialog.close();
  }

  function bindCopyBlocks() {
    $$("#guideDialog pre").forEach((pre) => {
      pre.title = "点击复制命令";
      pre.addEventListener("click", async () => {
        const text = pre.innerText.trim();
        try {
          await navigator.clipboard.writeText(text);
          toast("命令已复制。", "success");
        } catch (error) {
          const area = document.createElement("textarea");
          area.value = text;
          document.body.appendChild(area);
          area.select();
          try { document.execCommand("copy"); toast("命令已复制。", "success"); }
          catch (err) { toast("复制失败，请手动选择命令。", "error"); }
          area.remove();
        }
      });
    });
  }

  /* ---------------------------------------------------------- */
  /* 启动                                                        */
  /* ---------------------------------------------------------- */
  async function handleQuery() {
    const params = new URLSearchParams(window.location.search);
    if (params.get("theme") === "dark" || params.get("theme") === "light") {
      setTheme(params.get("theme"), false);
    }
    const view = params.get("view");
    if (["single", "batch", "bench"].includes(view)) switchView(view, false);

    const text = params.get("text");
    if (text) {
      fillText(text);
      await analyze();
      return;
    }
    if (params.get("autorun") !== "1" || state.autoRan) return;
    state.autoRan = true;
    if (view === "bench") {
      await runBench();
    } else if (view === "batch") {
      if (!batchLines().length) fillBatchSamples();
      await runBatch();
    } else {
      const first = state.samples?.single?.[0]?.text;
      if (first) fillText(first);
      await analyze();
    }
  }

  async function init() {
    if (new URLSearchParams(window.location.search).get("nomotion") === "1") {
      document.documentElement.classList.add("no-motion");
    }
    if (new URLSearchParams(window.location.search).get("reset") === "1") {
      try { localStorage.removeItem(HISTORY_KEY); } catch (error) { /* ignore */ }
    }
    setTheme(initialTheme(), false);
    bindEvents();
    bindCopyBlocks();

    try {
      const [health, samplePayload] = await Promise.all([api("/api/health"), api("/api/samples")]);
      state.health = health;
      state.samples = samplePayload.samples || samplePayload;
      renderEngineStatus();
      renderBanner();
      updateGuideStatus();
      initSamples();
      if (state.view === "bench" && !state.bench) renderBenchIntro();
    } catch (error) {
      renderEngineStatus();
      toast(error.message, "error");
    }

    loadHistory();
    routeFromHash();
    await handleQuery();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
