const byId = id => document.getElementById(id);
const input = byId("payload");
const output = byId("output");
const percent = value => (value * 100).toFixed(3).replace(".", ",") + " %";
const pretty = data => JSON.stringify(data, null, 2);

let predictionId = null;
let busy = false;

function writeMessage(id, text, error = false) {
  byId(id).textContent = text;
  byId(id).classList.toggle("error", error);
}

function showJson(target, lines, text) {
  const count = text.split("\n").length;
  lines.textContent = Array.from({length: count}, (_, i) => i + 1).join("\n");
  if (text.length > 200000) {
    target.textContent = text;
    return;
  }
  const fragment = document.createDocumentFragment();
  const strings = /"(?:\\.|[^"\\\n])*"/g;
  let start = 0;
  for (const match of text.matchAll(strings)) {
    fragment.append(text.slice(start, match.index));
    const token = document.createElement("span");
    start = match.index + match[0].length;
    token.className = /^\s*:/.test(text.slice(start, start + 32)) ? "key" : "value";
    token.textContent = match[0];
    fragment.append(token);
  }
  fragment.append(text.slice(start) + (text.endsWith("\n") ? " " : ""));
  target.replaceChildren(fragment);
}

function syncScroll() {
  byId("highlight").scrollTop = input.scrollTop;
  byId("highlight").scrollLeft = input.scrollLeft;
  byId("input-lines").scrollTop = input.scrollTop;
}

function renderInput() {
  showJson(byId("highlight"), byId("input-lines"), input.value);
  syncScroll();
}

function setBusy(value) {
  busy = value;
  input.readOnly = value;
  for (const id of ["format", "reset", "submit"]) byId(id).disabled = value;
  byId("feedback").disabled = byId("label").disabled = value || !predictionId;
}

function clearFeedback() {
  predictionId = null;
  byId("label").value = "0";
  byId("feedback-details").hidden = true;
  byId("feedback-details").open = false;
  byId("feedback-json").textContent = "";
  writeMessage("receipt", "");
  byId("feedback").disabled = byId("label").disabled = true;
}

function setResponse(data, status, error = false) {
  const text = data ? pretty(data) : "";
  showJson(output, byId("output-lines"), text);
  output.scrollTo(0, 0);
  byId("copy").disabled = !text;
  writeMessage("status", status, error);
}

function fitLabels() {
  const axis = byId("range").parentElement;
  const threshold = byId("threshold");
  const score = byId("score");
  const bounds = axis.getBoundingClientRect();
  if (!bounds.width) return;
  for (const label of [threshold, score]) {
    label.style.marginLeft = "0";
    const rect = label.getBoundingClientRect();
    const shift = Math.max(bounds.left - rect.left, 0) - Math.max(rect.right - bounds.right, 0);
    label.style.marginLeft = shift + "px";
  }
  const a = threshold.getBoundingClientRect();
  const b = score.getBoundingClientRect();
  score.style.visibility = a.left < b.right + 10 && a.right > b.left - 10 ? "hidden" : "visible";
}

function drawScale(probability, threshold) {
  const scale = byId("scale");
  const maximum = [10, 20, 50, 100].find(limit => limit >= Math.max(probability, threshold) * 100);
  scale.hidden = false;
  scale.classList.remove("pending");
  scale.style.setProperty("--score", probability * 10000 / maximum + "%");
  scale.style.setProperty("--cutoff", threshold * 10000 / maximum + "%");
  byId("threshold").textContent = "Порог " + percent(threshold);
  byId("score").textContent = percent(probability);
  byId("ticks").replaceChildren();
  for (let i = 0; i <= 10; i++) {
    const tick = document.createElement("div");
    tick.className = "tick";
    tick.style.left = i * 10 + "%";
    const label = document.createElement("span");
    label.textContent = i * maximum / 10 + " %";
    tick.append(label);
    byId("ticks").append(tick);
  }
  fitLabels();
}

function showPrediction(result, preview) {
  const probability = result.default_probability;
  byId("risk").textContent = percent(probability);
  byId("risk").classList.toggle("long", probability >= 0.1);
  byId("risk-class").textContent = result.risk_class;
  byId("decision").textContent = probability === result.threshold ? "На пороге" : result.risk_class ? "Выше порога" : "Ниже порога";
  drawScale(probability, result.threshold);
  predictionId = result.prediction_id;
  setResponse(result, preview ? "Пример" : "200 OK");
  const message = preview ? "Пример не записан в журнал. Нажмите «Рассчитать риск», чтобы сохранить прогноз." : "Прогноз сохранён. Теперь можно указать фактический исход.";
  writeMessage("message", message);
}

function clearPrediction() {
  clearFeedback();
  byId("scale").classList.add("pending");
  byId("score").textContent = "";
  byId("risk").classList.remove("long");
  byId("risk").textContent = "…";
  byId("risk-class").textContent = "";
  byId("decision").textContent = "Нет расчёта";
  setResponse(null, "");
  writeMessage("message", "Нажмите «Рассчитать риск», чтобы получить ответ на новую заявку.");
}

async function request(path, data) {
  const options = data === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  };
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) {
    const message = response.status === 422 ? "Проверьте поля заявки. Подробности в ответе сервиса." : body.detail;
    throw Object.assign(new Error(message || "Сервис недоступен."), {status: response.status, body});
  }
  return body;
}

function showError(error) {
  clearPrediction();
  if (error.status) setResponse(error.body, "HTTP " + error.status, true);
  const message = error.status ? error.message : "Нет ответа от сервиса. Проверьте подключение и повторите запрос.";
  writeMessage("message", message, true);
}

async function loadExample() {
  setBusy(true);
  try {
    const {application, prediction} = await request("/example/preview");
    input.value = pretty(application);
    input.scrollTo(0, 0);
    renderInput();
    clearFeedback();
    showPrediction(prediction, true);
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

function readApplication() {
  try {
    return JSON.parse(input.value);
  } catch {
    clearPrediction();
    writeMessage("message", "Некорректный JSON. Проверьте кавычки, запятые и скобки в заявке.", true);
    input.focus();
    return undefined;
  }
}

async function predict() {
  if (busy) return;
  const application = readApplication();
  if (application === undefined) return;
  setBusy(true);
  clearPrediction();
  byId("submit").textContent = "Расчёт…";
  writeMessage("message", "Модель обрабатывает заявку.");
  try {
    showPrediction(await request("/predict", application), false);
  } catch (error) {
    showError(error);
  } finally {
    byId("submit").textContent = "Рассчитать риск";
    setBusy(false);
  }
}

async function saveOutcome(event) {
  event.preventDefault();
  if (busy || !predictionId) return;
  setBusy(true);
  const outcome = {prediction_id: predictionId, defaulted: Number(byId("label").value)};
  writeMessage("receipt", "");
  try {
    const receipt = await request("/feedback", outcome);
    byId("feedback-json").textContent = pretty(receipt);
    byId("feedback-details").hidden = false;
    writeMessage("message", "Прогноз и фактический исход сохранены.");
    predictionId = null;
  } catch (error) {
    writeMessage("receipt", error.status ? error.message : "Не удалось сохранить исход. Повторите запрос.", true);
  } finally {
    setBusy(false);
  }
}

input.addEventListener("scroll", syncScroll);
input.addEventListener("input", () => {
  renderInput();
  clearPrediction();
});
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    predict();
  }
});
byId("format").onclick = () => {
  const application = readApplication();
  if (application !== undefined) {
    input.value = pretty(application);
    input.scrollTo(0, 0);
    renderInput();
  }
};
byId("copy").onclick = async () => {
  const status = byId("status");
  const previous = status.textContent;
  if (previous === "Скопировано") return;
  try {
    await navigator.clipboard.writeText(output.textContent);
    status.textContent = "Скопировано";
    setTimeout(() => { if (status.textContent === "Скопировано") status.textContent = previous; }, 1400);
  } catch {
    window.getSelection().selectAllChildren(output);
    writeMessage("message", "Ответ выделен. Скопируйте его с клавиатуры.");
  }
};
output.onscroll = () => { byId("output-lines").scrollTop = output.scrollTop; };
byId("request-info").textContent = navigator.platform.includes("Mac") ? "⌘ + Enter" : "Ctrl + Enter";
byId("submit").onclick = predict;
byId("reset").onclick = loadExample;
byId("outcome").onsubmit = saveOutcome;
new ResizeObserver(fitLabels).observe(byId("scale"));
loadExample();
