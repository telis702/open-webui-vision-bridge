# Open WebUI Vision Bridge (`Qwen2.5-VL` → `Qwen 2.5 32B`)

Lightweight **Open WebUI Pipeline Filter** that lets a strong text-only reasoning model (`qwen2.5:32b`, `deepseek-r1`, etc.) read screenshots, Markdown tables, invoices, and code images in a single chat window — 100% locally inside your own GPU server perimeter.

## Why?

On a typical **2× RTX 3090 (48 GB VRAM)** on-premise AI server:
- **`qwen2.5:32b`** (`Q4_K_M`, ~20 GB VRAM) is great at SQL, Russian/English synthesis, and business logic — but **cannot accept images**.
- **`qwen2.5vl:latest`** (~6–8 GB VRAM) reads 5K Retina screenshots, tables, and code accurately — but is weaker at multi-step reasoning.

Instead of forcing users to switch models manually, this filter intercepts every incoming `image_url`, downscales oversized screenshots with **Pillow**, extracts factual text/tables via local **Ollama `/api/chat`**, strips raw image bytes, and passes structured `<vision_ocr>` context directly to your reasoning model.

## Architecture

```text
User sends screenshot + question in Open WebUI
  -> inlet() filter catches image_url
  -> Pillow downscales 4K/5K Retina image (max_side=1600, JPEG q=86)
  -> Local Ollama (qwen2.5vl:latest, temperature=0.0) extracts text, tables, code
  -> Raw image_url stripped (keep_raw_images=False)
  -> Structured <vision_ocr> block merged into user message
  -> qwen2.5:32b answers with full visual + reasoning context
```

## Installation (Open WebUI Admin Panel)

1. Open **Admin Panel → Functions → + (Add Function)**.
2. Paste the contents of [`vision_bridge_filter.py`](./vision_bridge_filter.py).
3. Ensure `pillow`, `requests`, and `pydantic` are installed in the Open WebUI container (`pip install -r requirements.txt`).
4. Set Valves:
   - `ollama_base_url`: `http://ollama:11434` (or your internal LAN endpoint)
   - `vision_model`: `qwen2.5vl:latest`
   - `max_image_side`: `1600`
5. Enable the filter for your text-only reasoning model (`qwen2.5:32b`).

## Кратко на русском

Лёгкий фильтр для **Open WebUI**, который позволяет текстовой модели **`qwen2.5:32b`** понимать скриншоты, таблицы и код внутри одного окна чата без ручного переключения моделей. Все изображения обрабатываются локально через **Ollama (`qwen2.5vl:latest`)** внутри периметра компании (соответствие требованиям **152-ФЗ**).

- Подробный разбор боевого кейса: [Локальный ИИ-сервер 2× RTX 3090 (YANTYNOV Engineering)](https://damir-it.ru/cases/lokalnyj-ii-server-2x-rtx-3090-qwen-vision-bridge)
- Автор: **Дамир Янтынов** — [damir-it.ru/about](https://damir-it.ru/about)

## License

MIT — © 2026 Damir Yantynov.
