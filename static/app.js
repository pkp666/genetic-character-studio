const SESSION_KEY = "renwu-genetic-session-id";

const APP_BASE_PATH = (() => {
  const scriptPath = document.currentScript ? new URL(document.currentScript.src).pathname : "";
  const scriptSuffix = "/static/app.js";
  if (scriptPath.endsWith(scriptSuffix)) {
    const prefix = scriptPath.slice(0, -scriptSuffix.length);
    return prefix === "/" ? "" : prefix.replace(/\/$/, "");
  }
  const knownPrefix = "/genetic-character-studio";
  if (window.location.pathname === knownPrefix || window.location.pathname.startsWith(`${knownPrefix}/`)) {
    return knownPrefix;
  }
  return "";
})();

const state = {
  config: null,
  session: null,
  sessions: [],
  focusedCandidateId: null,
  busy: false,
  pollingSessionId: null,
  pollingPromise: null,
};

const dom = {};

document.addEventListener("DOMContentLoaded", () => {
  bindDom();
  bindEvents();
  boot();
});

function bindDom() {
  for (const id of [
    "serverStatus",
    "sessionStatus",
    "sessionName",
    "createSessionBtn",
    "generateBtn",
    "refreshSessionBtn",
    "sessionId",
    "roundCount",
    "updatedAt",
    "generateStatus",
    "candidateGrid",
    "focusCandidate",
    "geneGrid",
    "promptText",
    "promptDetails",
    "saveConfigBtn",
    "testLlmBtn",
    "testImageBtn",
    "exportConfigBtn",
    "importConfigBtn",
    "importConfigFile",
    "configStatus",
    "llmApiKey",
    "llmBaseUrl",
    "llmModel",
    "llmConnectTimeout",
    "llmReadTimeout",
    "llmMaxRetries",
    "llmRetryDelay",
    "llmSystemPrompt",
    "imageApiKey",
    "imageHost",
    "imageModel",
    "imageTimeout",
    "promptTemplate",
    "addFieldGroupBtn",
    "fieldGroupRows",
    "geneticRulesJson",
    "promptExamplesJson",
    "refreshHistoryBtn",
    "historyList",
  ]) {
    dom[id] = document.getElementById(id);
  }
}

function bindEvents() {
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });

  dom.createSessionBtn.addEventListener("click", () => createSession());
  dom.generateBtn.addEventListener("click", () => generateRound());
  dom.refreshSessionBtn.addEventListener("click", () => refreshCurrentSession());
  dom.saveConfigBtn.addEventListener("click", () => saveConfig());
  dom.testLlmBtn.addEventListener("click", () => testLlm());
  dom.testImageBtn.addEventListener("click", () => testImage());
  dom.exportConfigBtn.addEventListener("click", () => exportConfig());
  dom.importConfigBtn.addEventListener("click", () => dom.importConfigFile.click());
  dom.importConfigFile.addEventListener("change", importConfig);
  dom.addFieldGroupBtn.addEventListener("click", addFieldGroup);
  dom.refreshHistoryBtn.addEventListener("click", loadSessions);
}

async function boot() {
  try {
    const health = await api("/health");
    dom.serverStatus.textContent = `已连接 · ${health.session_count || 0} 个会话`;
    await loadConfig();
    await loadSessions();

    const savedSessionId = localStorage.getItem(SESSION_KEY);
    if (savedSessionId) {
      try {
        await loadSession(savedSessionId);
      } catch (error) {
        localStorage.removeItem(SESSION_KEY);
        renderSession();
      }
    } else {
      renderSession();
    }
  } catch (error) {
    dom.serverStatus.textContent = "连接失败";
    setNotice(dom.generateStatus, error.message, "error");
  }
}

async function api(path, options = {}) {
  const init = { ...options };
  init.headers = { ...(options.headers || {}) };
  if (init.body && !(init.body instanceof FormData)) {
    init.headers["Content-Type"] = "application/json";
  }

  const response = await fetch(withBasePath(path), init);
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!response.ok) {
    throw new Error(readApiError(data, response.status));
  }
  return data;
}

function withBasePath(path) {
  if (!path || /^https?:\/\//i.test(path)) return path;
  if (!path.startsWith("/")) return path;
  if (APP_BASE_PATH && path.startsWith(`${APP_BASE_PATH}/`)) return path;
  return `${APP_BASE_PATH}${path}`;
}

function publicUrl(path) {
  return withBasePath(path);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function readApiError(data, status) {
  if (!data) {
    return `HTTP ${status}`;
  }
  if (typeof data.detail === "string") {
    return data.detail;
  }
  if (Array.isArray(data.detail)) {
    return data.detail.map((item) => item.msg || JSON.stringify(item)).join("；");
  }
  return data.message || `HTTP ${status}`;
}

function setBusy(value) {
  state.busy = value;
  for (const button of [
    dom.createSessionBtn,
    dom.generateBtn,
    dom.refreshSessionBtn,
    dom.saveConfigBtn,
    dom.testLlmBtn,
    dom.testImageBtn,
    dom.exportConfigBtn,
    dom.importConfigBtn,
    dom.addFieldGroupBtn,
    dom.refreshHistoryBtn,
  ]) {
    if (button) button.disabled = value;
  }
  document.querySelectorAll("[data-choose]").forEach((button) => {
    button.disabled = value;
  });
}

function setNotice(element, message = "", kind = "") {
  element.textContent = message;
  element.classList.toggle("is-error", kind === "error");
  element.classList.toggle("is-ok", kind === "ok");
}

function showTab(name) {
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.tab === name);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `tab-${name}`);
  });
  if (name === "history") {
    loadSessions();
  }
}

async function loadConfig() {
  state.config = await api("/api/config");
  renderConfig();
}

function renderConfig() {
  const llm = state.config.llm || {};
  const image = state.config.image || {};
  const populationSize = state.config.genetic_rules?.population_size || 3;
  dom.generateBtn.textContent = `生成 ${populationSize} 张`;
  dom.llmApiKey.value = "";
  dom.llmApiKey.disabled = true;
  dom.llmApiKey.placeholder = llm.api_key_set ? (llm.api_key_preview || "已配置到服务端环境变量") : "未设置";
  dom.llmBaseUrl.value = llm.base_url || "";
  dom.llmModel.value = llm.model || "";
  dom.llmConnectTimeout.value = llm.connect_timeout ?? 40;
  dom.llmReadTimeout.value = llm.read_timeout ?? 300;
  dom.llmMaxRetries.value = llm.max_retries ?? 4;
  dom.llmRetryDelay.value = llm.retry_delay ?? 2;
  dom.llmSystemPrompt.value = llm.system_prompt || "";
  dom.imageApiKey.value = "";
  dom.imageApiKey.disabled = true;
  dom.imageApiKey.placeholder = image.api_key_set ? (image.api_key_preview || "已配置到服务端环境变量") : "未设置";
  dom.imageHost.value = image.host || "https://yunwu.ai";
  dom.imageModel.value = image.model || "gpt-image-2-all";
  dom.imageTimeout.value = image.timeout ?? 600;
  dom.promptTemplate.value = state.config.prompt_template || "";
  dom.geneticRulesJson.value = JSON.stringify(state.config.genetic_rules || {}, null, 2);
  dom.promptExamplesJson.value = JSON.stringify(state.config.prompt_examples || [], null, 2);
  renderFieldRows(state.config.field_groups || []);
}

function renderFieldRows(groups) {
  dom.fieldGroupRows.textContent = "";
  groups.forEach((group) => dom.fieldGroupRows.appendChild(fieldRow(group)));
}

function fieldRow(group) {
  const row = document.createElement("div");
  row.className = "field-row";

  row.appendChild(labeledInput("key", "Key", group.key || ""));
  row.appendChild(labeledInput("label", "名称", group.label || ""));
  row.appendChild(labeledSelect("kind", "类型", group.kind || "enum", ["enum", "text", "multi"]));
  row.appendChild(labeledTextarea("values", "值", (group.values || []).join("\n")));
  row.appendChild(labeledInput("retain_rate", "保留率", group.retain_rate ?? 0.65, "number", "0.01"));
  row.appendChild(labeledInput("mutate_rate", "变异率", group.mutate_rate ?? 0.35, "number", "0.01"));
  row.appendChild(labeledInput("tags", "标签", (group.tags || []).join(", ")));

  const remove = document.createElement("button");
  remove.type = "button";
  remove.textContent = "删除";
  remove.addEventListener("click", () => row.remove());
  row.appendChild(remove);

  return row;
}

function labeledInput(key, labelText, value, type = "text", step = "") {
  const label = document.createElement("label");
  const span = document.createElement("span");
  const input = document.createElement("input");
  span.textContent = labelText;
  input.dataset.key = key;
  input.type = type;
  input.value = value;
  if (step) input.step = step;
  if (type === "number") {
    input.min = "0";
    input.max = "1";
  }
  label.append(span, input);
  return label;
}

function labeledSelect(key, labelText, value, options) {
  const label = document.createElement("label");
  const span = document.createElement("span");
  const select = document.createElement("select");
  span.textContent = labelText;
  select.dataset.key = key;
  for (const optionValue of options) {
    const option = document.createElement("option");
    option.value = optionValue;
    option.textContent = optionValue;
    select.appendChild(option);
  }
  select.value = value;
  label.append(span, select);
  return label;
}

function labeledTextarea(key, labelText, value) {
  const label = document.createElement("label");
  const span = document.createElement("span");
  const textarea = document.createElement("textarea");
  span.textContent = labelText;
  textarea.dataset.key = key;
  textarea.value = value;
  label.append(span, textarea);
  return label;
}

function addFieldGroup() {
  dom.fieldGroupRows.appendChild(fieldRow({
    key: "new_field",
    label: "新维度",
    kind: "enum",
    values: ["选项一", "选项二"],
    retain_rate: 0.55,
    mutate_rate: 0.45,
    tags: [],
  }));
}

function collectConfigPatch() {
  const fieldGroups = collectFieldGroups();
  const llm = {
    base_url: dom.llmBaseUrl.value.trim(),
    model: dom.llmModel.value.trim(),
    connect_timeout: readInt(dom.llmConnectTimeout, 40),
    read_timeout: readInt(dom.llmReadTimeout, 300),
    max_retries: readInt(dom.llmMaxRetries, 4),
    retry_delay: readInt(dom.llmRetryDelay, 2),
    system_prompt: dom.llmSystemPrompt.value.trim(),
  };
  const image = {
    host: dom.imageHost.value.trim(),
    model: dom.imageModel.value.trim(),
    timeout: readInt(dom.imageTimeout, 600),
  };

  return {
    llm,
    image,
    prompt_template: dom.promptTemplate.value,
    field_groups: fieldGroups,
    genetic_rules: JSON.parse(dom.geneticRulesJson.value || "{}"),
    prompt_examples: JSON.parse(dom.promptExamplesJson.value || "[]"),
  };
}

function collectFieldGroups() {
  const rows = [...dom.fieldGroupRows.querySelectorAll(".field-row")];
  const seen = new Set();
  return rows.map((row) => {
    const get = (key) => row.querySelector(`[data-key="${key}"]`).value.trim();
    const item = {
      key: get("key"),
      label: get("label"),
      kind: get("kind") || "enum",
      values: splitLines(get("values")),
      retain_rate: clampNumber(Number(get("retain_rate")), 0, 1, 0.65),
      mutate_rate: clampNumber(Number(get("mutate_rate")), 0, 1, 0.35),
      tags: splitTags(get("tags")),
    };
    if (!item.key) {
      throw new Error("字段 Key 不能为空");
    }
    if (seen.has(item.key)) {
      throw new Error(`字段 Key 重复：${item.key}`);
    }
    seen.add(item.key);
    return item;
  });
}

function splitLines(value) {
  return value.split(/\r?\n|,/).map((item) => item.trim()).filter(Boolean);
}

function splitTags(value) {
  return value.split(/[,，\s]+/).map((item) => item.trim()).filter(Boolean);
}

function readInt(input, fallback) {
  const value = Number.parseInt(input.value, 10);
  return Number.isFinite(value) ? value : fallback;
}

function clampNumber(value, min, max, fallback) {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, value));
}

async function saveConfig() {
  try {
    setBusy(true);
    setNotice(dom.configStatus, "保存中");
    const patch = collectConfigPatch();
    state.config = await api("/api/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
    renderConfig();
    renderSession();
    setNotice(dom.configStatus, "已保存", "ok");
  } catch (error) {
    setNotice(dom.configStatus, error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function testLlm() {
  try {
    setBusy(true);
    setNotice(dom.configStatus, "测试中");
    const patch = collectConfigPatch();
    const response = await api("/api/llm/test", {
      method: "POST",
      body: JSON.stringify({
        prompt: "请用一句话回复：LLM 连接正常。",
        system_prompt: patch.llm.system_prompt,
        llm: patch.llm,
      }),
    });
    setNotice(dom.configStatus, response.content || "LLM 正常", "ok");
  } catch (error) {
    setNotice(dom.configStatus, error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function testImage() {
  try {
    setBusy(true);
    setNotice(dom.configStatus, "生图测试中");
    const response = await api("/api/image/test", { method: "POST" });
    setNotice(dom.configStatus, "生图正常", "ok");
    if (response.image_url) {
      const link = document.createElement("a");
      link.href = publicUrl(response.image_url);
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = "打开测试图";
      dom.configStatus.append(" · ", link);
    }
  } catch (error) {
    setNotice(dom.configStatus, error.message, "error");
  } finally {
    setBusy(false);
  }
}

function exportConfig() {
  try {
    const patch = collectConfigPatch();
    if (patch.llm) {
      delete patch.llm.api_key;
    }
    if (patch.image) {
      delete patch.image.api_key;
    }
    const blob = new Blob([JSON.stringify(patch, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "genetic-character-config.json";
    link.click();
    URL.revokeObjectURL(url);
    setNotice(dom.configStatus, "已导出", "ok");
  } catch (error) {
    setNotice(dom.configStatus, error.message, "error");
  }
}

async function importConfig() {
  const file = dom.importConfigFile.files && dom.importConfigFile.files[0];
  if (!file) return;
  try {
    setBusy(true);
    const text = await file.text();
    const patch = JSON.parse(text);
    state.config = await api("/api/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
    renderConfig();
    renderSession();
    setNotice(dom.configStatus, "已导入", "ok");
  } catch (error) {
    setNotice(dom.configStatus, error.message, "error");
  } finally {
    dom.importConfigFile.value = "";
    setBusy(false);
  }
}

async function createSession(options = {}) {
  try {
    setBusy(true);
    setNotice(dom.generateStatus, "创建中");
    const session = await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ name: dom.sessionName.value.trim() || undefined }),
    });
    state.session = session;
    state.focusedCandidateId = null;
    localStorage.setItem(SESSION_KEY, session.id);
    renderSession();
    await loadSessions();
    if (!options.silent) {
      setNotice(dom.generateStatus, "已创建", "ok");
    }
    return session;
  } catch (error) {
    setNotice(dom.generateStatus, error.message, "error");
    throw error;
  } finally {
    setBusy(false);
  }
}

async function ensureSession() {
  if (state.session && state.session.id) {
    return state.session;
  }
  return createSession({ silent: true });
}

async function loadSession(sessionId) {
  state.session = await api(`/api/sessions/${sessionId}`);
  localStorage.setItem(SESSION_KEY, state.session.id);
  const round = state.session.current_round;
  state.focusedCandidateId =
    round?.selected_candidate_id ||
    round?.candidates?.[0]?.id ||
    null;
  renderSession();
  if (state.session?.status === "generating") {
    void startSessionPolling(state.session.id).catch((error) => {
      setNotice(dom.generateStatus, error.message, "error");
    });
  }
  return state.session;
}

async function refreshCurrentSession() {
  if (!state.session?.id) {
    setNotice(dom.generateStatus, "没有当前会话");
    return;
  }
  try {
    setBusy(true);
    await loadSession(state.session.id);
    setNotice(dom.generateStatus, "已刷新", "ok");
  } catch (error) {
    setNotice(dom.generateStatus, error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function generateRound(parentCandidateId = null) {
  try {
    setBusy(true);
    const session = await ensureSession();
    const count = state.config?.genetic_rules?.population_size || 3;
    setNotice(dom.generateStatus, `生成中，LLM 和图片接口会连续跑 ${count} 张`);
    state.session = await api(`/api/sessions/${session.id}/generate`, {
      method: "POST",
      body: JSON.stringify({ parent_candidate_id: parentCandidateId || undefined }),
    });
    localStorage.setItem(SESSION_KEY, state.session.id);
    renderSession();
    await loadSessions();
    if (state.session?.status === "generating") {
      await startSessionPolling(state.session.id);
    }
    if (state.session?.status === "error") {
      throw new Error(state.session.last_error || "生成失败");
    }
    setNotice(dom.generateStatus, "本轮完成", "ok");
  } catch (error) {
    setNotice(dom.generateStatus, error.message, "error");
    if (state.session?.id) {
      try {
        await loadSession(state.session.id);
      } catch {
        renderSession();
      }
    }
  } finally {
    setBusy(false);
  }
}

async function startSessionPolling(sessionId) {
  if (!sessionId) return null;
  if (state.pollingSessionId === sessionId && state.pollingPromise) {
    return state.pollingPromise;
  }

  state.pollingSessionId = sessionId;
  state.pollingPromise = (async () => {
    try {
      let delay = 2000;
      while (true) {
        await sleep(delay);
        const session = await api(`/api/sessions/${sessionId}`);
        state.session = session;
        localStorage.setItem(SESSION_KEY, session.id);
        if (session.current_round) {
          const round = session.current_round;
          state.focusedCandidateId =
            round?.selected_candidate_id ||
            round?.candidates?.[0]?.id ||
            state.focusedCandidateId;
        }
        renderSession();
        if (session.status !== "generating") {
          return session;
        }
        delay = Math.min(8000, delay + 1000);
      }
    } finally {
      if (state.pollingSessionId === sessionId) {
        state.pollingSessionId = null;
        state.pollingPromise = null;
      }
    }
  })();

  return state.pollingPromise;
}

async function chooseAndContinue(candidateId) {
  if (!state.session?.id) return;
  try {
    setBusy(true);
    state.focusedCandidateId = candidateId;
    setNotice(dom.generateStatus, "已选择，准备下一代");
    state.session = await api(`/api/sessions/${state.session.id}/choose`, {
      method: "POST",
      body: JSON.stringify({ candidate_id: candidateId }),
    });
    renderSession();
    setBusy(false);
    await generateRound(candidateId);
  } catch (error) {
    setNotice(dom.generateStatus, error.message, "error");
    setBusy(false);
  }
}

function renderSession() {
  const session = state.session;
  dom.sessionStatus.textContent = session?.status || "未创建";
  dom.sessionId.textContent = session?.id || "-";
  dom.roundCount.textContent = String(session?.round_count || 0);
  dom.updatedAt.textContent = formatTime(session?.updated_at);

  if (session?.last_error) {
    setNotice(dom.generateStatus, session.last_error, "error");
  }

  renderCandidates();
  renderGenePanel();
}

function renderCandidates() {
  dom.candidateGrid.textContent = "";
  const round = state.session?.current_round;
  const candidates = round?.candidates || [];
  if (!candidates.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = state.session?.status === "generating" ? "正在生成，请稍候..." : "暂无候选";
    dom.candidateGrid.appendChild(empty);
    return;
  }

  if (!candidates.some((candidate) => candidate.id === state.focusedCandidateId)) {
    state.focusedCandidateId = round.selected_candidate_id || candidates[0].id;
  }

  candidates.forEach((candidate) => {
    dom.candidateGrid.appendChild(candidateCard(candidate, round.selected_candidate_id));
  });
}

function candidateCard(candidate, selectedId) {
  const card = document.createElement("article");
  card.className = "candidate-card";
  card.classList.toggle("is-focus", candidate.id === state.focusedCandidateId);
  card.classList.toggle("is-selected", candidate.id === selectedId);
  card.addEventListener("click", (event) => {
    if (event.target.closest("button, a, details, summary")) return;
    state.focusedCandidateId = candidate.id;
    renderSession();
  });

  const media = document.createElement("div");
  media.className = "candidate-media";
  if (candidate.image_url) {
    const img = document.createElement("img");
    img.src = publicUrl(candidate.image_url);
    img.alt = candidate.name || candidate.id;
    media.appendChild(img);
  } else {
    media.textContent = "无图片";
  }

  const body = document.createElement("div");
  body.className = "candidate-body";

  const title = document.createElement("div");
  title.className = "candidate-title";
  const h3 = document.createElement("h3");
  h3.textContent = candidate.variant_label || candidate.name || candidate.id;
  const tag = document.createElement("span");
  tag.className = "pill";
  tag.textContent = candidate.id;
  title.append(h3, tag);

  const keep = chips(candidate.retained_fields || [], "keep", "保留");
  const mutate = chips(candidate.mutated_fields || [], "mutate", "变异");

  const prompt = document.createElement("details");
  prompt.className = "prompt-box";
  const summary = document.createElement("summary");
  summary.textContent = "Prompt";
  const pre = document.createElement("pre");
  pre.textContent = candidate.prompt || "";
  prompt.append(summary, pre);

  const actions = document.createElement("div");
  actions.className = "button-row";
  const focus = document.createElement("button");
  focus.type = "button";
  focus.textContent = "查看基因";
  focus.addEventListener("click", () => {
    state.focusedCandidateId = candidate.id;
    renderSession();
  });
  const choose = document.createElement("button");
  choose.type = "button";
  choose.className = "primary";
  choose.dataset.choose = candidate.id;
  choose.textContent = "选这张继续";
  choose.addEventListener("click", () => chooseAndContinue(candidate.id));
  actions.append(focus, choose);

  body.append(title, keep, mutate, prompt, actions);
  card.append(media, body);
  return card;
}

function chips(keys, className, prefix) {
  const wrap = document.createElement("div");
  wrap.className = "chip-row";
  if (!keys.length) {
    const chip = document.createElement("span");
    chip.className = `chip ${className}`;
    chip.textContent = `${prefix}: -`;
    wrap.appendChild(chip);
    return wrap;
  }
  keys.forEach((key) => {
    const chip = document.createElement("span");
    chip.className = `chip ${className}`;
    chip.textContent = `${prefix}: ${fieldLabel(key)}`;
    wrap.appendChild(chip);
  });
  return wrap;
}

function renderGenePanel() {
  dom.geneGrid.textContent = "";
  const candidate = focusedCandidate();
  dom.focusCandidate.textContent = candidate ? (candidate.variant_label || candidate.id) : "-";
  dom.promptText.textContent = candidate?.prompt || "";
  dom.promptDetails.open = Boolean(candidate?.prompt);

  if (!candidate) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "暂无基因";
    dom.geneGrid.appendChild(empty);
    return;
  }

  const gene = candidate.gene || {};
  const orderedKeys = [
    ...(state.config?.field_groups || []).map((group) => group.key),
    ...Object.keys(gene).filter((key) => !(state.config?.field_groups || []).some((group) => group.key === key)),
  ];

  orderedKeys.forEach((key) => {
    if (!Object.prototype.hasOwnProperty.call(gene, key)) return;
    const item = document.createElement("div");
    item.className = "gene-item";
    const label = document.createElement("b");
    label.textContent = `${fieldLabel(key)} · ${key}`;
    const value = document.createElement("span");
    value.textContent = gene[key] || "-";
    item.append(label, value);
    dom.geneGrid.appendChild(item);
  });
}

function focusedCandidate() {
  const candidates = state.session?.current_round?.candidates || [];
  return candidates.find((candidate) => candidate.id === state.focusedCandidateId) || candidates[0] || null;
}

function fieldLabel(key) {
  const group = (state.config?.field_groups || []).find((item) => item.key === key);
  return group?.label || key;
}

async function loadSessions() {
  try {
    const data = await api("/api/sessions");
    state.sessions = data.sessions || [];
    renderHistory();
  } catch (error) {
    setNotice(dom.generateStatus, error.message, "error");
  }
}

function renderHistory() {
  dom.historyList.textContent = "";
  if (!state.sessions.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "暂无历史";
    dom.historyList.appendChild(empty);
    return;
  }

  state.sessions.forEach((session) => {
    const item = document.createElement("div");
    item.className = "history-item";
    const name = document.createElement("strong");
    name.textContent = session.name || session.id;
    const status = document.createElement("span");
    status.textContent = session.status || "-";
    const rounds = document.createElement("span");
    rounds.textContent = `轮次 ${session.round_count || 0}`;
    const candidates = document.createElement("span");
    candidates.textContent = `候选 ${session.candidate_count || 0}`;
    const updated = document.createElement("span");
    updated.textContent = formatTime(session.updated_at);
    const open = document.createElement("button");
    open.type = "button";
    open.textContent = "打开";
    open.addEventListener("click", async () => {
      try {
        setBusy(true);
        await loadSession(session.id);
        showTab("generate");
        setNotice(dom.generateStatus, "已打开", "ok");
      } catch (error) {
        setNotice(dom.generateStatus, error.message, "error");
      } finally {
        setBusy(false);
      }
    });
    item.append(name, status, rounds, candidates, updated, open);
    dom.historyList.appendChild(item);
  });
}

function formatTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", { hour12: false });
}
