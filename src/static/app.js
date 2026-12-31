/* ==========================================================================
   LunAI — Lógica Client-Side (Upload, Compressão, Streaming SSE, Markdown Seguro)
   ========================================================================== */

(() => {
  "use strict";

  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const MAX_RAW_BYTES = 10 * 1024 * 1024; // 10 MB
  // Limite seguro abaixo dos 4,5 MB das funções Serverless (ex.: Vercel)
  const TARGET_OPTIMIZED_BYTES = 2.8 * 1024 * 1024;
  const MAX_DIMENSION_PX = 2048;
  const MAX_QUESTION_CHARS = 2000;

  // Elementos do DOM
  const metaScheme = document.querySelector('meta[name="color-scheme"]');
  const themeToggleBtn = document.getElementById("theme-toggle");
  const themeToggleLabel = document.getElementById("theme-toggle-label");
  const iconSun = document.getElementById("icon-sun");
  const iconMoon = document.getElementById("icon-moon");

  const form = document.getElementById("ask-form");
  const fileInput = document.getElementById("image");
  const cameraInput = document.getElementById("camera-image");
  const dropzone = document.getElementById("dropzone");
  const chooseFileBtn = document.getElementById("choose-file-btn");
  const openCameraBtn = document.getElementById("open-camera-btn");

  const previewCard = document.getElementById("preview-card");
  const previewThumb = document.getElementById("preview-thumb");
  const previewName = document.getElementById("preview-name");
  const previewDetails = document.getElementById("preview-details");
  const previewBadge = document.getElementById("preview-badge");
  const changeImageBtn = document.getElementById("change-image-btn");
  const removeImageBtn = document.getElementById("remove-image-btn");

  const questionInput = document.getElementById("question");
  const charCounter = document.getElementById("char-counter");
  const submitBtn = document.getElementById("submit");
  const submitText = document.getElementById("submit-text");
  const submitSpinner = document.getElementById("submit-spinner");
  const cancelBtn = document.getElementById("cancel-btn");
  const clearChatBtn = document.getElementById("clear-chat-btn");

  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const emptyResult = document.getElementById("result");
  const chatThread = document.getElementById("chat-thread");

  // Estado da sessão em memória
  let activeImageFile = null;
  let previewObjectUrl = null;
  let chatHistory = [];
  let activeAbortController = null;
  let lastCompositionEndAt = null;

  /* ------------------------------------------------------------------------
     1. Gerenciamento de Tema Claro / Escuro (seguindo preferência do sistema)
     ------------------------------------------------------------------------ */
  const darkMediaQuery = window.matchMedia("(prefers-color-scheme: dark)");

  function getStoredScheme() {
    try {
      const value = localStorage.getItem("color-scheme");
      return value === "light" || value === "dark" ? value : null;
    } catch {
      return null;
    }
  }

  function getRenderedScheme() {
    return getStoredScheme() ?? (darkMediaQuery.matches ? "dark" : "light");
  }

  function syncThemeUI() {
    const stored = getStoredScheme();
    if (metaScheme) {
      metaScheme.content = stored ?? "light dark";
    }
    const current = getRenderedScheme();
    const isDark = current === "dark";
    if (iconSun && iconMoon) {
      iconSun.hidden = !isDark;
      iconMoon.hidden = isDark;
    }
    if (themeToggleLabel) {
      themeToggleLabel.textContent = isDark ? "Tema claro" : "Tema escuro";
    }
    if (themeToggleBtn) {
      themeToggleBtn.setAttribute(
        "aria-label",
        isDark ? "Alternar para tema claro" : "Alternar para tema escuro"
      );
    }
  }

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const target = getRenderedScheme() === "dark" ? "light" : "dark";
      const systemScheme = darkMediaQuery.matches ? "dark" : "light";
      try {
        if (target === systemScheme) {
          localStorage.removeItem("color-scheme");
        } else {
          localStorage.setItem("color-scheme", target);
        }
      } catch {
        // Segue aplicando apenas na sessão caso localStorage esteja bloqueado
      }
      if (metaScheme) {
        metaScheme.content = target === systemScheme ? "light dark" : target;
      }
      syncThemeUI();
    });
  }

  darkMediaQuery.addEventListener("change", syncThemeUI);
  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      syncThemeUI();
    }
  });
  syncThemeUI();

  /* ------------------------------------------------------------------------
     2. Utilitários de Formatação, Erros e Renderização Segura de Markdown
     ------------------------------------------------------------------------ */
  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1).replace(".", ",")} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2).replace(".", ",")} MB`;
  }

  function showError(message, invalidControl = null) {
    errorText.textContent = message;
    errorBanner.hidden = false;
    if (invalidControl === fileInput) {
      dropzone.classList.add("is-invalid");
      fileInput.setAttribute("aria-invalid", "true");
      chooseFileBtn.focus();
    } else if (invalidControl === questionInput) {
      questionInput.setAttribute("aria-invalid", "true");
      questionInput.focus();
    }
  }

  function clearError() {
    errorBanner.hidden = true;
    errorText.textContent = "";
    dropzone.classList.remove("is-invalid");
    fileInput.removeAttribute("aria-invalid");
    questionInput.removeAttribute("aria-invalid");
  }

  /**
   * Renderiza texto com suporte a Markdown leve (parágrafos, listas, títulos,
   * código inline/bloco e negrito) usando exclusivamente criação segura de nós DOM
   * (`createElement` + `textContent`), eliminando qualquer vetor de XSS.
   */
  function appendInlineMarkdown(parent, text) {
    const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let lastIndex = 0;
    let match;
    while ((match = tokenRegex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      }
      lastIndex = tokenRegex.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderSafeMarkdown(container, markdownText) {
    const fragment = document.createDocumentFragment();
    const lines = String(markdownText || "").replace(/\r\n/g, "\n").split("\n");

    let inCodeBlock = false;
    let codeBuffer = [];
    let currentList = null;
    let currentListType = null;
    let paragraphBuffer = [];

    function flushParagraph() {
      if (!paragraphBuffer.length) return;
      const p = document.createElement("p");
      paragraphBuffer.forEach((line, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineMarkdown(p, line);
      });
      fragment.appendChild(p);
      paragraphBuffer = [];
    }

    function flushList() {
      if (!currentList) return;
      fragment.appendChild(currentList);
      currentList = null;
      currentListType = null;
    }

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();

      if (trimmed.startsWith("```")) {
        flushParagraph();
        flushList();
        if (inCodeBlock) {
          const pre = document.createElement("pre");
          const code = document.createElement("code");
          code.textContent = codeBuffer.join("\n");
          pre.appendChild(code);
          fragment.appendChild(pre);
          codeBuffer = [];
          inCodeBlock = false;
        } else {
          inCodeBlock = true;
        }
        continue;
      }

      if (inCodeBlock) {
        codeBuffer.push(rawLine);
        continue;
      }

      if (!trimmed) {
        flushParagraph();
        flushList();
        continue;
      }

      const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (headingMatch) {
        flushParagraph();
        flushList();
        const level = headingMatch[1].length <= 2 ? "h3" : "h4";
        const heading = document.createElement(level);
        appendInlineMarkdown(heading, headingMatch[2]);
        fragment.appendChild(heading);
        continue;
      }

      const ulMatch = /^[-*•]\s+(.+)$/.exec(trimmed);
      if (ulMatch) {
        flushParagraph();
        if (currentListType !== "ul") {
          flushList();
          currentList = document.createElement("ul");
          currentListType = "ul";
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, ulMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      const olMatch = /^\d+[.)]\s+(.+)$/.exec(trimmed);
      if (olMatch) {
        flushParagraph();
        if (currentListType !== "ol") {
          flushList();
          currentList = document.createElement("ol");
          currentListType = "ol";
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, olMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      flushList();
      paragraphBuffer.push(rawLine);
    }

    if (inCodeBlock && codeBuffer.length) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = codeBuffer.join("\n");
      pre.appendChild(code);
      fragment.appendChild(pre);
    }
    flushParagraph();
    flushList();

    container.replaceChildren(fragment);
  }

  /* ------------------------------------------------------------------------
     3. Upload, Colagem (Ctrl+V), Pré-visualização e Otimização para Serverless
     ------------------------------------------------------------------------ */
  function loadImageElement(file) {
    return new Promise((resolve, reject) => {
      const tempUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(tempUrl);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(tempUrl);
        reject(new Error("Não foi possível ler os pixels desta imagem."));
      };
      img.src = tempUrl;
    });
  }

  function canvasToBlob(canvas, mimeType, quality) {
    return new Promise((resolve) => {
      canvas.toBlob((blob) => resolve(blob), mimeType, quality);
    });
  }

  async function optimizeImageIfNeeded(file) {
    const img = await loadImageElement(file);
    const width = img.naturalWidth || img.width;
    const height = img.naturalHeight || img.height;
    const needsResize = width > MAX_DIMENSION_PX || height > MAX_DIMENSION_PX;
    const needsCompress = file.size > TARGET_OPTIMIZED_BYTES;

    if (!needsResize && !needsCompress) {
      return { file, width, height, wasOptimized: false, originalSize: file.size };
    }

    const scale = Math.min(1, MAX_DIMENSION_PX / Math.max(width, height));
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return { file, width, height, wasOptimized: false, originalSize: file.size };
    }
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const outputType = file.type === "image/png" ? "image/webp" : file.type;
    let blob = await canvasToBlob(canvas, outputType, 0.86);
    if (!blob || blob.size > TARGET_OPTIMIZED_BYTES) {
      blob = await canvasToBlob(canvas, "image/jpeg", 0.8);
    }
    if (!blob || blob.size >= file.size) {
      return { file, width, height, wasOptimized: false, originalSize: file.size };
    }

    const ext = blob.type === "image/webp" ? "webp" : "jpg";
    const baseName = (file.name || "imagem").replace(/\.[^.]+$/, "");
    const optimizedFile = new File([blob], `${baseName}.${ext}`, {
      type: blob.type,
      lastModified: Date.now(),
    });

    return {
      file: optimizedFile,
      width: targetW,
      height: targetH,
      wasOptimized: true,
      originalSize: file.size,
    };
  }

  function resetConversationHistory() {
    chatHistory = [];
    chatThread.replaceChildren();
    chatThread.hidden = true;
    emptyResult.hidden = false;
    emptyResult.textContent = "Sua resposta aparecerá aqui.";
    clearChatBtn.hidden = true;
    submitText.textContent = "Perguntar à LunAI";
  }

  function clearSelectedImage() {
    activeImageFile = null;
    fileInput.value = "";
    cameraInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    previewThumb.removeAttribute("src");
    previewCard.hidden = true;
    dropzone.hidden = false;
    resetConversationHistory();
  }

  async function handleIncomingFile(rawFile) {
    clearError();
    if (!rawFile) return;

    const mime = (rawFile.type || "").toLowerCase();
    if (!ALLOWED_TYPES.has(mime)) {
      showError("Formato não suportado. Escolha uma imagem JPG, PNG ou WebP.", fileInput);
      return;
    }
    if (rawFile.size === 0) {
      showError("O arquivo selecionado está vazio.", fileInput);
      return;
    }
    if (rawFile.size > MAX_RAW_BYTES) {
      showError(
        `A imagem selecionada tem ${formatBytes(rawFile.size)}. Envie um arquivo de até 10 MB.`,
        fileInput
      );
      return;
    }

    try {
      const processed = await optimizeImageIfNeeded(rawFile);
      const isReplacingImage = activeImageFile !== null;
      activeImageFile = processed.file;

      if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
      }
      previewObjectUrl = URL.createObjectURL(processed.file);
      previewThumb.src = previewObjectUrl;
      previewThumb.alt = `Miniatura de ${processed.file.name}`;
      previewName.textContent = processed.file.name;
      previewDetails.textContent = `${processed.width} × ${processed.height} px • ${formatBytes(processed.file.size)}`;

      if (processed.wasOptimized) {
        previewBadge.textContent = `Otimizada de ${formatBytes(processed.originalSize)} para envio rápido`;
        previewBadge.hidden = false;
      } else {
        previewBadge.hidden = true;
      }

      dropzone.hidden = true;
      previewCard.hidden = false;

      if (isReplacingImage) {
        resetConversationHistory();
      }
    } catch (err) {
      showError(err.message || "Não foi possível carregar esta imagem.", fileInput);
    }
  }

  chooseFileBtn.addEventListener("click", () => fileInput.click());
  openCameraBtn.addEventListener("click", () => cameraInput.click());
  changeImageBtn.addEventListener("click", () => fileInput.click());
  removeImageBtn.addEventListener("click", () => {
    clearSelectedImage();
    chooseFileBtn.focus();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleIncomingFile(fileInput.files[0]);
    }
  });

  cameraInput.addEventListener("change", () => {
    if (cameraInput.files && cameraInput.files[0]) {
      handleIncomingFile(cameraInput.files[0]);
    }
  });

  // Drag & Drop
  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "dragend", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const droppedFile = event.dataTransfer?.files?.[0];
    if (droppedFile) {
      handleIncomingFile(droppedFile);
    }
  });

  // Colar imagem da área de transferência (Ctrl+V / Cmd+V)
  document.addEventListener("paste", (event) => {
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const pastedBlob = item.getAsFile();
        if (pastedBlob) {
          event.preventDefault();
          const ext = pastedBlob.type.split("/")[1] || "png";
          const namedFile = new File([pastedBlob], `captura-colada.${ext}`, {
            type: pastedBlob.type,
            lastModified: Date.now(),
          });
          handleIncomingFile(namedFile);
          break;
        }
      }
    }
  });

  /* ------------------------------------------------------------------------
     4. Chips de Sugestão, Contador e Envio Seguro com Teclado (IME-safe)
     ------------------------------------------------------------------------ */
  function updateCharCounter() {
    const count = questionInput.value.length;
    charCounter.textContent = `${count} / ${MAX_QUESTION_CHARS}`;
  }

  questionInput.addEventListener("input", () => {
    updateCharCounter();
    if (questionInput.getAttribute("aria-invalid") === "true" && questionInput.value.trim()) {
      clearError();
    }
  });

  questionInput.addEventListener("compositionend", (event) => {
    lastCompositionEndAt = event.timeStamp;
  });

  questionInput.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      form.requestSubmit();
      return;
    }

    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      if (lastCompositionEndAt !== null && Math.abs(event.timeStamp - lastCompositionEndAt) < 50) {
        return;
      }
      form.requestSubmit();
    }
  });

  document.querySelectorAll("[data-prompt]").forEach((chip) => {
    chip.addEventListener("click", () => {
      questionInput.value = chip.getAttribute("data-prompt") || "";
      updateCharCounter();
      clearError();
      questionInput.focus();
    });
  });

  clearChatBtn.addEventListener("click", () => {
    resetConversationHistory();
    questionInput.focus();
  });

  cancelBtn.addEventListener("click", () => {
    if (activeAbortController) {
      activeAbortController.abort();
    }
  });

  /* ------------------------------------------------------------------------
     5. Criação de Mensagens no Chat, Streaming SSE e Botão Copiar
     ------------------------------------------------------------------------ */
  function appendUserTurn(questionText) {
    const article = document.createElement("article");
    article.className = "chat-turn chat-turn--user";

    const header = document.createElement("div");
    header.className = "turn-header";
    const author = document.createElement("span");
    author.className = "turn-author";
    author.textContent = "Você";
    header.appendChild(author);

    const body = document.createElement("div");
    body.className = "turn-body";
    const p = document.createElement("p");
    p.textContent = questionText;
    body.appendChild(p);

    article.append(header, body);
    chatThread.appendChild(article);
    return article;
  }

  function appendAssistantTurn() {
    const article = document.createElement("article");
    article.className = "chat-turn chat-turn--assistant";

    const header = document.createElement("div");
    header.className = "turn-header";

    const author = document.createElement("span");
    author.className = "turn-author";
    author.textContent = "LunAI";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Copiar";
    copyBtn.hidden = true;

    let rawAnswerText = "";
    copyBtn.addEventListener("click", async () => {
      if (!rawAnswerText) return;
      try {
        await navigator.clipboard.writeText(rawAnswerText);
        copyBtn.textContent = "Copiado!";
        setTimeout(() => {
          copyBtn.textContent = "Copiar";
        }, 1800);
      } catch {
        copyBtn.textContent = "Erro ao copiar";
      }
    });

    header.append(author, copyBtn);

    const body = document.createElement("div");
    body.className = "turn-body";
    body.textContent = "Analisando a imagem…";

    article.append(header, body);
    chatThread.appendChild(article);

    return {
      article,
      body,
      updateContent(newText) {
        rawAnswerText = newText;
        renderSafeMarkdown(body, newText);
      },
      finalize(finalText) {
        rawAnswerText = finalText;
        renderSafeMarkdown(body, finalText);
        copyBtn.hidden = !finalText;
      },
    };
  }

  async function parseErrorResponse(response) {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        const payload = await response.json();
        if (payload && typeof payload.detail === "string") {
          return payload.detail;
        }
      } catch {
        // Continua para fallback por status HTTP
      }
    }
    if (response.status === 413) {
      return "A imagem excedeu o limite permitido pelo servidor. Tente uma foto menor.";
    }
    if (response.status === 429) {
      return "Muitas solicitações seguidas. Aguarde alguns segundos e tente novamente.";
    }
    if (response.status === 504) {
      return "O servidor demorou demais para responder. Tente novamente com uma pergunta mais curta.";
    }
    return `Não foi possível processar a solicitação (erro HTTP ${response.status}).`;
  }

  function setLoadingState(isLoading) {
    submitBtn.disabled = isLoading;
    submitSpinner.hidden = !isLoading;
    cancelBtn.hidden = !isLoading;
    submitText.textContent = isLoading
      ? "Analisando…"
      : chatHistory.length > 0
        ? "Enviar pergunta de acompanhamento"
        : "Perguntar à LunAI";
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    if (!activeImageFile) {
      showError("Selecione, arraste ou cole uma imagem (JPG, PNG ou WebP) antes de perguntar.", fileInput);
      return;
    }

    const question = questionInput.value.trim();
    if (!question) {
      showError("Escreva uma pergunta sobre a imagem.", questionInput);
      return;
    }
    if (question.length > MAX_QUESTION_CHARS) {
      showError(`A pergunta deve ter no máximo ${MAX_QUESTION_CHARS} caracteres.`, questionInput);
      return;
    }

    const formData = new FormData();
    formData.append("image", activeImageFile, activeImageFile.name);
    formData.append("question", question);
    if (chatHistory.length > 0) {
      formData.append("history", JSON.stringify(chatHistory));
    }

    emptyResult.hidden = true;
    chatThread.hidden = false;
    const userTurnEl = appendUserTurn(question);
    const assistantTurn = appendAssistantTurn();

    activeAbortController = new AbortController();
    setLoadingState(true);

    let accumulated = "";
    try {
      const response = await fetch("/api/ask/stream", {
        method: "POST",
        body: formData,
        signal: activeAbortController.signal,
      });

      if (!response.ok) {
        const message = await parseErrorResponse(response);
        throw new Error(message);
      }

      const contentType = response.headers.get("content-type") || "";
      if (!response.body || !contentType.includes("text/event-stream")) {
        const jsonData = await response.json();
        accumulated = jsonData.answer || "";
      } else {
        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          let boundaryIndex;
          while ((boundaryIndex = buffer.indexOf("\n\n")) !== -1) {
            const rawEvent = buffer.slice(0, boundaryIndex);
            buffer = buffer.slice(boundaryIndex + 2);

            for (const line of rawEvent.split("\n")) {
              if (!line.startsWith("data:")) continue;
              const jsonStr = line.slice(5).trim();
              if (!jsonStr) continue;
              const evt = JSON.parse(jsonStr);
              if (evt.type === "delta" && typeof evt.text === "string") {
                accumulated += evt.text;
                assistantTurn.updateContent(accumulated);
              } else if (evt.type === "done" && typeof evt.answer === "string") {
                accumulated = evt.answer;
              } else if (evt.type === "error") {
                throw new Error(evt.detail || "Falha ao gerar resposta no provedor de IA.");
              }
            }
          }
        }
      }

      const finalAnswer = accumulated.trim();
      if (!finalAnswer) {
        throw new Error("O modelo não retornou uma resposta em texto.");
      }

      assistantTurn.finalize(finalAnswer);
      emptyResult.textContent = finalAnswer;
      chatHistory.push(
        { role: "user", content: question },
        { role: "assistant", content: finalAnswer }
      );
      questionInput.value = "";
      updateCharCounter();
      clearChatBtn.hidden = false;
    } catch (err) {
      userTurnEl.remove();
      assistantTurn.article.remove();
      if (chatHistory.length === 0) {
        chatThread.hidden = true;
        emptyResult.hidden = false;
      }
      if (err.name === "AbortError") {
        showError("Geração cancelada. Você pode ajustar sua pergunta e tentar novamente.");
      } else {
        showError(err.message || "Não foi possível processar a imagem.");
      }
    } finally {
      activeAbortController = null;
      setLoadingState(false);
    }
  });
})();
