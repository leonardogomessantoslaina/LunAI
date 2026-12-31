# LunAI

Assistente visual em português: envie, arraste ou cole (`Ctrl+V`) uma imagem JPG/PNG/WebP e converse sobre ela em tempo real. O backend **FastAPI** oferece adaptadores independentes para **Google Gemini** (`gemini-helium`), **OpenAI Responses** (`gpt-4o-mini`), **APIs compatíveis com OpenAI Chat Completions** (OpenRouter, Groq, Together, vLLM) e **Ollama** (modelos locais); nenhuma chave fica exposta no navegador.

## Destaques da Versão 0.3

- **Interface 100% em português com Modo Escuro:** Área de *Drag & Drop*, pré-visualização da miniatura, colagem direta da área de transferência (`Ctrl+V`), atalho de câmera para celular e alternância entre tema claro/escuro respeitando a preferência do sistema.
- **Otimização automática de imagem no navegador:** Fotos de alta resolução acima de ~2,8 MB ou `2048 px` são redimensionadas localmente via `<canvas>` antes do envio, economizando tokens de visão, acelerando conexões móveis e evitando o erro `413` do limite de `4,5 MB` de plataformas Serverless como a **Vercel**.
- **Conversa contínua com Streaming (SSE):** Suporte a perguntas de acompanhamento mantendo a imagem e o histórico recente em contexto, respostas transmitidas em tempo real (`/api/ask/stream`), formatação Markdown segura contra XSS e botão **Copiar**.
- **System Prompt anti-alucinação:** Diretrizes calibradas para separar fatos visíveis de inferências, sinalizar incerteza/oclusão, marcar trechos `[ilegível]` em transcrições (OCR) e resistir a *prompt injection* visual.
- **Segurança e CI:** Validação de assinatura binária (*magic bytes*), cabeçalhos HTTP de segurança (`Content-Security-Policy`, `X-Content-Type-Options`, `X-Frame-Options`), `store=False` nos provedores em nuvem e pipeline **GitHub Actions** executando `pytest`.

---

## Como configurar os Provedores (Local ou na Vercel)

Copie o arquivo de exemplo e preencha apenas as variáveis do provedor desejado:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### Opção 1: Google Gemini (Recomendado — rápido e com tier gratuito no Google AI Studio)
```env
MODEL_PROVIDER=gemini
MODEL_NAME=gemini-helium
GEMINI_API_KEY=sua_chave_do_google_ai_studio
```

### Opção 2: OpenAI Responses API (`gpt-4o-mini`)
```env
MODEL_PROVIDER=openai
MODEL_NAME=gpt-4o-mini
OPENAI_API_KEY=sua_chave_da_openai
```

### Opção 3: Qualquer API compatível com `/v1/chat/completions` (OpenRouter, Groq, Together, OpenAI)
> **Dica para produção na Vercel:** Se você usa uma URL compatível (`OPENAI_BASE_URL`) que não implementa `/v1/responses`, utilize `MODEL_PROVIDER=openai_chat`.
```env
MODEL_PROVIDER=openai_chat
MODEL_NAME=gpt-4o-mini
OPENAI_API_KEY=sua_chave
OPENAI_BASE_URL=https://api.openai.com/v1
```

### Opção 4: Execução local com Ollama (`llama3.2-vision:11b`)
```bash
ollama pull llama3.2-vision:11b
```
```env
MODEL_PROVIDER=ollama
MODEL_NAME=llama3.2-vision:11b
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

---

## Executando localmente

```bash
uvicorn src.main:app --reload
```

Acesse `http://127.0.0.1:8000`. Saúde do serviço em `GET /health` e documentação OpenAPI em `/docs`.

## Testes Automatizados

```bash
pytest -q
```

A suíte valida rotas estáticas, cabeçalhos de segurança, verificação de assinaturas binárias (PNG/JPEG/WebP), validação de histórico multi-turno, rate limiting (`Retry-After`), streaming SSE e os quatro adaptadores de provedores de IA.

---

## Solução Rápida do Erro HTTP 502 na Vercel

Se o deploy em `vercel.app` exibir **`"Falha de autenticação no provedor de IA"`**:
1. Abra o painel do projeto na **Vercel → Settings → Environment Variables**.
2. Caso prefira usar o **Google Gemini** gratuitamente, defina `MODEL_PROVIDER=gemini`, `MODEL_NAME=gemini-helium` e `GEMINI_API_KEY=<sua_chave>`.
3. Caso use **OpenAI**, verifique se `OPENAI_API_KEY` não possui espaços ou aspas ao redor e se a conta da API possui saldo/créditos ativos (separados do ChatGPT Plus). Se estiver usando outro provedor compatível em `OPENAI_BASE_URL`, mude `MODEL_PROVIDER` para `openai_chat`.
4. Faça um **Redeploy** na Vercel para aplicar as variáveis atualizadas.

---

## Variáveis de Ambiente

| Variável | Descrição | Padrão |
|---|---|---|
| `MODEL_PROVIDER` | `gemini`, `openai`, `openai_chat` ou `ollama` (vazio = modo demonstração) | `""` |
| `MODEL_NAME` | Identificador do modelo multimodal | Automático por provedor |
| `GEMINI_API_KEY` | Chave do Google AI Studio (quando `MODEL_PROVIDER=gemini`) | `""` |
| `OPENAI_API_KEY` | Chave da OpenAI ou provedor compatível (`openai` / `openai_chat`) | `""` |
| `OPENAI_BASE_URL` | Endpoint HTTPS da API OpenAI/compatível | `https://api.openai.com/v1` |
| `OLLAMA_BASE_URL` | Endpoint local ou HTTPS do Ollama | `http://127.0.0.1:11434` |
| `MAX_UPLOAD_MB` | Limite máximo de upload no servidor (`1`–`20` MB) | `10` |
| `MAX_QUESTION_CHARS` | Limite de caracteres por pergunta (`1`–`10000`) | `2000` |
| `MAX_HISTORY_TURNS` | Pares de turnos anteriores enviados em perguntas de acompanhamento | `6` |
| `MODEL_TIMEOUT_SECONDS` | Timeout HTTP para o provedor (`1`–`300` s) | `60` |
| `MODEL_MAX_OUTPUT_TOKENS` | Máximo de tokens gerados por resposta (`1`–`4096`) | `800` |
| `RATE_LIMIT_REQUESTS` | Máximo de pedidos por janela por cliente | `15` |
| `RATE_LIMIT_WINDOW_SECONDS` | Janela do limitador em segundos | `60` |
| `TRUST_PROXY_HEADERS` | Usa `X-Real-IP` / `X-Forwarded-For` atrás de proxy confiável | `false` |
