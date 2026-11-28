const FALLBACK_EXAMPLES = [
  { tag: "正常好评", text: "今天快递上午下单下午就到了，太快了" },
  { tag: "显性反讽", text: "这游戏真好玩，玩了五分钟就退款了" },
  { tag: "常识反讽", text: "快递速度真快，整整走了一个星期" },
  { tag: "暗讽边界", text: "手机续航真强，一天只充三次电" }
];

const state = {
  mode: "both",
  lastResult: null
};

const formEl = document.getElementById("analyze-form");
const inputEl = document.getElementById("text-input");
const submitBtn = document.getElementById("submit-btn");
const submitLabel = document.getElementById("submit-label");
const presetListEl = document.getElementById("preset-list");
const errorEl = document.getElementById("error-msg");
const resultSectionEl = document.getElementById("result-section");
const emptyStateEl = document.getElementById("empty-state");
const disagreeBannerEl = document.getElementById("disagree-banner");
const disagreeTextEl = document.getElementById("disagree-text");
const cardSnowEl = document.getElementById("card-snownlp");
const cardRobertaEl = document.getElementById("card-roberta");
const snowBadgeEl = document.getElementById("snow-badge");
const snowBarEl = document.getElementById("snow-bar");
const snowProbEl = document.getElementById("snow-prob");
const snowWordsGridEl = document.getElementById("snow-words-grid");
const robertaBadgeEl = document.getElementById("roberta-badge");
const robertaBarEl = document.getElementById("roberta-bar");
const robertaPosEl = document.getElementById("roberta-pos");
const robertaConfEl = document.getElementById("roberta-conf");
const robertaWordsGridEl = document.getElementById("roberta-words-grid");
const modeBtns = document.querySelectorAll(".mode-btn");

function setVerdictBadge(el, label) {
  el.textContent = label;
  el.className = "verdict-badge";
  if (label === "正面") {
    el.classList.add("verdict-pos");
  } else if (label === "负面") {
    el.classList.add("verdict-neg");
  } else {
    el.classList.add("verdict-mid");
  }
}

function showError(message) {
  if (!message) {
    errorEl.hidden = true;
    errorEl.textContent = "";
    return;
  }
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function setLoading(loading) {
  submitBtn.disabled = loading;
  submitLabel.textContent = loading ? "分析中..." : "测一测";
}

function updatePresetHighlight(activeText) {
  const chips = presetListEl.querySelectorAll(".preset-chip");
  chips.forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.text === activeText);
  });
}

function renderPresets(examples) {
  presetListEl.replaceChildren();
  examples.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.dataset.text = item.text;
    btn.title = item.tag || item.text;
    btn.textContent = item.text;
    btn.addEventListener("click", () => {
      inputEl.value = item.text;
      runAnalyze(item.text);
    });
    presetListEl.appendChild(btn);
  });
}

function createWordChip(wordText, scoreText, toneClass, scoreClass) {
  const chip = document.createElement("div");
  chip.className = toneClass ? `word-chip ${toneClass}` : "word-chip";

  const wordSpan = document.createElement("span");
  wordSpan.className = "word-text";
  wordSpan.textContent = wordText;
  chip.appendChild(wordSpan);

  const scoreSpan = document.createElement("span");
  scoreSpan.className = scoreClass ? `word-score ${scoreClass}` : "word-score";
  scoreSpan.textContent = scoreText;
  chip.appendChild(scoreSpan);

  return chip;
}

function renderSnowWords(words) {
  snowWordsGridEl.replaceChildren();
  words.forEach((item) => {
    let tone = "";
    let scoreClass = "";
    let scoreText = "停用词";

    if (item.is_stopword || item.snownlp_prob === null) {
      tone = "tone-stop";
    } else {
      scoreText = item.snownlp_prob.toFixed(3);
      if (item.snownlp_prob >= 0.6) {
        tone = "tone-pos";
        scoreClass = "score-pos";
      } else if (item.snownlp_prob <= 0.4) {
        tone = "tone-neg";
        scoreClass = "score-neg";
      }
    }
    snowWordsGridEl.appendChild(createWordChip(item.word, scoreText, tone, scoreClass));
  });
}

function formatImpact(val) {
  return val > 0 ? `+${val.toFixed(3)}` : val.toFixed(3);
}

function renderRobertaWords(words) {
  robertaWordsGridEl.replaceChildren();
  words.forEach((item) => {
    const impact = item.roberta_impact;
    let tone = "tone-stop";
    let scoreClass = "";

    if (impact >= 0.05) {
      tone = "tone-pos";
      scoreClass = "score-pos";
    } else if (impact <= -0.05) {
      tone = "tone-neg";
      scoreClass = "score-neg";
    }
    robertaWordsGridEl.appendChild(
      createWordChip(item.word, formatImpact(impact), tone, scoreClass)
    );
  });
}

function renderResult() {
  const data = state.lastResult;
  if (!data) {
    resultSectionEl.hidden = true;
    emptyStateEl.hidden = false;
    return;
  }

  emptyStateEl.hidden = true;
  resultSectionEl.hidden = false;

  const showSnow = state.mode === "both" || state.mode === "snownlp";
  const showRoberta = state.mode === "both" || state.mode === "roberta";
  cardSnowEl.hidden = !showSnow;
  cardRobertaEl.hidden = !showRoberta;

  if (state.mode === "both" && data.disagree) {
    disagreeTextEl.textContent = `两类模型判断冲突：传统词频模型判为“${data.snownlp.label}”，上下文语义模型判为“${data.roberta.label}”。`;
    disagreeBannerEl.hidden = false;
  } else {
    disagreeBannerEl.hidden = true;
  }

  setVerdictBadge(snowBadgeEl, data.snownlp.label);
  snowBarEl.style.width = `${Math.round(data.snownlp.positive_prob * 100)}%`;
  snowProbEl.textContent = data.snownlp.positive_prob.toFixed(3);

  setVerdictBadge(robertaBadgeEl, data.roberta.label);
  robertaBarEl.style.width = `${Math.round(data.roberta.positive_prob * 100)}%`;
  robertaPosEl.textContent = data.roberta.positive_prob.toFixed(3);
  robertaConfEl.textContent = data.roberta.confidence.toFixed(3);

  const words = Array.isArray(data.words) ? data.words : [];
  renderSnowWords(words);
  renderRobertaWords(words);
}

async function runAnalyze(rawText) {
  const text = rawText.trim();
  if (!text) {
    showError("请先输入或点选一句中文测试文本。");
    return;
  }

  showError("");
  setLoading(true);
  updatePresetHighlight(text);

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.error || "分析失败，请稍后重试。");
      return;
    }
    state.lastResult = data;
    renderResult();
  } catch {
    showError("无法连接后端服务，请确认已运行 python backend/server.py。");
  } finally {
    setLoading(false);
  }
}

async function init() {
  renderPresets(FALLBACK_EXAMPLES);

  try {
    const resp = await fetch("/api/examples");
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data.examples) && data.examples.length > 0) {
        renderPresets(data.examples);
      }
    }
  } catch {
    // 若加载预设接口失败，保留本地兜底预设句
  }

  formEl.addEventListener("submit", (event) => {
    event.preventDefault();
    runAnalyze(inputEl.value);
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      modeBtns.forEach((item) => item.classList.toggle("active", item === btn));
      renderResult();
    });
  });
}

init();
