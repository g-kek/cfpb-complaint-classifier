const byId = (id) => document.getElementById(id);
const messages = byId("messages");
const form = byId("form");
const input = byId("input");
const status = byId("status");
const actions = byId("actions");
const fileInput = byId("file");
const imagePreview = byId("image-preview");
const preview = byId("preview");
const formControls = [input, actions, fileInput, byId("send"), byId("reset")];

const toolNames = {
  system_health: "Состояние БД и API",
  queue_status: "Очередь RabbitMQ",
  pipeline_metrics: "Метрики Prometheus",
  recent_logs: "Логи Loki",
  submit_complaint: "Отправка жалобы",
  task_result: "Результат классификации",
  worker_status: "Реплики worker",
  scale_workers: "Масштабирование worker",
  list_models: "Версии классификатора",
  switch_model: "Смена модели",
};

const imageTypes = ["image/png", "image/jpeg", "image/webp"];
const maxImageSize = 4 * 1024 * 1024;
const markdown = window.markdownit?.({ html: false, breaks: true });

markdown?.disable("image");

if (markdown && window.texmath && window.katex) {
  markdown.use(window.texmath, {
    engine: window.katex,
    delimiters: ["brackets", "dollars"],
    katexOptions: {
      trust: false,
      throwOnError: false,
      maxSize: 10,
      maxExpand: 500,
    },
  });
}

let history = [];
let attachment = null;
let busy = false;

function scrollChat() {
  messages.scrollTop = messages.scrollHeight;
}

function appendMessage(role, text, failed = false) {
  messages.querySelector(".welcome")?.remove();

  const node = document.createElement("div");
  node.classList.add("message", role);

  if (failed) {
    node.classList.add("error");
  }

  const label = document.createElement("div");
  label.className = "label";
  label.textContent = role === "user" ? "Вы" : "Агент";

  const body = document.createElement("div");
  body.className = "body";

  if (role === "assistant" && !failed && markdown && window.DOMPurify) {
    const content = window.DOMPurify.sanitize(markdown.render(text), {
      RETURN_DOM_FRAGMENT: true,
      FORBID_TAGS: ["img", "style"],
    });

    body.classList.add("formatted");
    body.append(content);
  } else {
    body.textContent = text;
  }

  node.append(label, body);
  messages.append(node);
  scrollChat();

  return node;
}

function clearAttachment() {
  attachment = null;
  fileInput.value = "";
  preview.style.display = "none";
  imagePreview.removeAttribute("src");
}

function fillInput(text, allowAction = false) {
  if (busy) {
    return;
  }

  input.value = text;

  if (allowAction) {
    actions.checked = true;
  }

  input.focus();
}

function setBusy(next) {
  busy = next;

  for (const control of formControls) {
    control.disabled = next;
  }
}

function createDetails(title) {
  const details = document.createElement("details");
  details.className = "step";

  const summary = document.createElement("summary");
  summary.textContent = title;
  details.append(summary);

  return details;
}

function appendToolSteps(node, steps) {
  for (const step of steps) {
    const marker = step.result.error ? "⚠ " : "✓ ";
    const details = createDetails(marker + (toolNames[step.name] || step.name));
    const data = document.createElement("pre");

    data.textContent = JSON.stringify(
      { arguments: step.arguments, result: step.result },
      null,
      2,
    );

    details.append(data);
    node.append(details);

    const taskId = step.result.task_id;

    if (step.name === "submit_complaint" && taskId) {
      details.open = true;

      const button = document.createElement("button");
      button.type = "button";
      button.className = "task-button";
      button.textContent = "Проверить задачу " + taskId.slice(0, 8) + "…";

      button.addEventListener("click", () => {
        fillInput("Проверь результат задачи " + taskId);
      });

      node.append(button);
    }
  }
}

function appendSources(node, sources = []) {
  if (!sources.length) {
    return;
  }

  const details = createDetails("Руководство · " + sources.length);

  for (const source of sources) {
    const item = document.createElement("section");
    item.className = "source";

    const title = document.createElement("strong");
    title.textContent = source.title;

    const body = document.createElement("p");
    body.textContent = source.text;

    item.append(title, body);
    details.append(item);
  }

  node.append(details);
}

function remember(question, answer) {
  history.push(
    { role: "user", content: question },
    { role: "assistant", content: answer.slice(0, 6000) },
  );

  history = history.slice(-10);

  while (history.reduce((sum, item) => sum + item.content.length, 0) > 23000) {
    history.shift();
  }
}

document.querySelectorAll(".quick").forEach((button) => {
  button.addEventListener("click", () => {
    fillInput(button.dataset.prompt, button.dataset.action === "true");
  });
});

byId("remove").addEventListener("click", clearAttachment);

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];

  if (!file) {
    return;
  }

  if (!imageTypes.includes(file.type) || file.size > maxImageSize) {
    status.textContent = "Выберите PNG, JPEG или WebP до 4 МБ.";
    clearAttachment();
    return;
  }

  const reader = new FileReader();

  reader.onload = () => {
    if (fileInput.files[0] !== file) {
      return;
    }

    attachment = reader.result;
    imagePreview.src = attachment;
    byId("filename").textContent = file.name;
    preview.style.display = "flex";
    status.textContent = "";
  };

  reader.onerror = () => {
    status.textContent = "Не удалось прочитать файл.";
    clearAttachment();
  };

  reader.readAsDataURL(file);
});

byId("reset").addEventListener("click", () => {
  if (busy) {
    return;
  }

  history = [];
  messages.replaceChildren();
  status.textContent = "";
  input.value = "";
  actions.checked = false;

  clearAttachment();
  appendMessage("assistant", "Новый диалог. Задайте вопрос о системе.");
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();

  if (!text || busy) {
    return;
  }

  setBusy(true);

  const image = attachment;
  const requestId = crypto.randomUUID();
  const userMessage = appendMessage("user", text);

  if (image) {
    const thumbnail = document.createElement("img");
    thumbnail.src = image;
    thumbnail.alt = "Изображение к сообщению";
    userMessage.append(thumbnail);
  }

  input.value = "";
  clearAttachment();
  status.textContent = "Агент анализирует запрос и вызывает инструменты…";

  try {
    const response = await fetch("/api/v1/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        history,
        image,
        allow_actions: actions.checked,
        request_id: requestId,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : null;
      throw new Error(detail || "Некорректный запрос. Проверьте текст и изображение.");
    }

    const node = appendMessage("assistant", data.answer);
    appendToolSteps(node, data.steps);
    appendSources(node, data.sources);
    remember(text, data.answer);

    status.textContent = "Готово · вызовов инструментов: " + data.steps.length;
    scrollChat();
  } catch (error) {
    appendMessage("assistant", error.message || "Ошибка соединения с API.", true);
    status.textContent =
      "Запрос не завершён. Если отправляли жалобу, проверьте её перед повторной отправкой. " +
      "ID запроса: " +
      requestId;
    input.value = text;
  } finally {
    setBusy(false);
    input.focus();
  }
});
