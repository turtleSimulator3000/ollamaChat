# Olchat

Olchat is a minimal, single-file web UI for [Ollama](https://ollama.com),
written in Python using only the standard library — no packages to
install. It gives you streaming chat with any Ollama model from a
browser, including from other machines on your LAN.

## Requirements

- Python 3 (standard library only)
- Ollama running and reachable (default `http://localhost:11434`),
  with at least one model pulled, e.g. `ollama pull qwen3`
- Optional: `ffmpeg`/`ffprobe` on the server, for video metadata and
  frame extraction (everything else works without it)

## Running

```sh
python3 olchat.py                                   # http://localhost:8080
python3 olchat.py --port 8090                       # different port
python3 olchat.py --ollama http://192.168.1.50:11434  # Ollama on another box
python3 olchat.py --host 127.0.0.1                  # this machine only
python3 olchat.py --uploads /path/to/dir            # upload directory
```

| Option      | Default                  | Meaning                                  |
|-------------|--------------------------|------------------------------------------|
| `--host`    | `0.0.0.0`                | Bind address (all interfaces = LAN)      |
| `--port`    | `8080`                   | Port to serve on                         |
| `--ollama`  | `http://localhost:11434` | Ollama base URL (or `$OLLAMA_HOST`)      |
| `--uploads` | `./uploads` next to the script | Where uploaded/saved files are stored |

Environment variables:

| Variable                      | Default | Meaning                                            |
|-------------------------------|---------|----------------------------------------------------|
| `OLCHAT_STALL_SECONDS`        | `60`    | Mid-reply silence after which a reply is ended as incomplete (minimum 5) |
| `OLCHAT_FIRST_CHUNK_TIMEOUT`  | `1800`  | How long to wait for the first chunk (model loading + prompt processing) |

Then open `http://<server>:8080` in a browser. There is no login —
anyone on your LAN who knows the address can use it, like Ollama
itself. Keep it behind your home network; use `--host 127.0.0.1` if
you only want it on the same machine.

## Header controls

| Control | What it does |
|---------|--------------|
| Model picker | Choose the Ollama model (loaded from Ollama's `/api/tags`) |
| Context 4K–64K | Context window sent as `num_ctx` on every request; remembered per session. Larger holds more history but needs more memory and reloads the model, so the first reply at a new size may be slower |
| Session 1–4 | Choose which chat session this tab shows (see Sessions below) |
| New chat | Open a fresh chat in a new browser tab; this tab stays visible for review |
| Model thinking (checkbox) | Controls the model itself: checked sends `"think": true`, unchecked sends `"think": false` in the chat JSON. Remembered per session |
| Show thinking: On/Off | Display only: show or hide the model's thinking block |
| Reload | Fetch this tab's session back from the server (after a refresh or network drop) |
| Files | Open the files page (list / download / upload / delete) |
| Save last reply (.txt) | Download the last reply's raw text |
| Stop model | Unload the selected model from Ollama memory (`keep_alive 0`) |
| Reset | Stop every generating reply in all sessions and free the lock (histories are kept) |
| CPU load | Show the server's CPU load averages and core count |

In the composer: **Enter** sends, **Shift+Enter** makes a new line,
the paperclip attaches files (drag-and-drop onto the composer works
too), and **Stop** cancels the reply in flight.

## Sessions (1–4)

Chat sessions live in **server memory** (128 MB cap in total), so a
dropped network connection or a browser refresh does not lose the
history — press **Reload**, or just reload the page.

- There are at most **4 sessions**, with ids **1, 2, 3 and 4**, chosen
  from the header **Session** selector. The selector labels show what
  is in each slot, e.g. `Session 3 (6 msgs)` or `Session 2 (empty)`.
  Switching loads that session's history and its saved model /
  context / model-thinking settings. The selector is disabled while a
  reply is generating in this tab.
- Opening Olchat plain (no session in the URL) starts on **Session 1**.
  The current session id is kept in the URL (`?session=2`), so a
  refresh or a bookmark returns to the same session.
- **New chat** opens a new tab on the next free session id, inheriting
  the current model, context size and model-thinking checkbox. If all
  4 ids are in use, the **oldest** session (least recently used,
  preferring an empty one, never the tab you clicked from, never one
  that is generating) is removed and its id reused; the new tab shows
  a note saying which session was removed.
- Sessions are lost when the Olchat server restarts.
- Only **one reply generates at a time across all sessions** (Ollama
  runs one model here). Sending while another session is generating
  gives an "another reply is already generating" error — wait, press
  Stop in that tab, or press **Reset**.

### If the connection drops mid-reply

The server keeps generating and draining Ollama even if the browser
disconnects. On reconnect, the tab keeps receiving the rest of the
reply until it is complete. **Stop** is different from a drop: Stop
cancels the generation on the server. If a tab is closed mid-reply,
its generation keeps running and holds the lock — use **Reset** from
any tab to stop all sessions' generations and free it.

## Thinking models

Thinking output (Ollama's separate `thinking` field, or inline
`<think>...</think>` in the reply) is shown in its own capped,
scrollable block above the answer.

- **Model thinking checkbox** — checked sends `"think": true`,
  unchecked sends `"think": false`, so the model answers directly
  without reasoning first. Models that cannot disable thinking use
  their lowest level instead. Models with no thinking capability
  reject `think: true`; Olchat then retries once without the field
  and shows a note in the reply, instead of failing the chat.
- **Show thinking: On/Off** — hides or shows the thinking block. The
  choice is remembered in the browser. Thinking is kept either way.
- Thinking is saved with the session for review, but it is **not sent
  back to Ollama** in later turns, so it does not eat the context on
  every following message.

### Stall / context-limit handling

A thinking model can run into the context limit mid-thought: the
thinking stops, no final answer arrives, and the connection may be
left open. Olchat identifies this instead of waiting forever. A reply
is ended as **incomplete**, with the reason shown in the bubble, when:

- Ollama is silent for 60 seconds mid-reply
  (`OLCHAT_STALL_SECONDS` to change; after 10 s of silence the bubble
  shows "No data from Ollama for Xs…"),
- the stream ends without a done message, or
- Ollama stops with `done_reason=length`, or thinking ends with no
  final answer.

The note includes the token counts, e.g.
`prompt 8092 + generated 100 = 8192 tokens, context 8192`, the partial
reply is saved, and a **Continue reply** button appears. If there was
no answer yet, it asks the model to stop thinking and give the final
answer directly; if the answer was cut off mid-way, it asks to
continue without repeating. Because old thinking is not sent back, the
continuation starts with much more context free. If the context is
truly full, raise the Context size or start a New chat. **Stop** also
works while Ollama is silent, not only when the next token arrives.

## Attachments

Attach up to **5 files** per message with the paperclip or by
drag-and-drop.

| Type | What is sent to the model |
|------|---------------------------|
| Image | Base64 in Ollama's `images` field — needs a vision model (llava, qwen2.5vl, gemma3, …). Images over 1,000,000 pixels are downscaled in the browser first (GIFs untouched) |
| Text (`.txt`, code, …) | File content pasted into the prompt as `[File: name]` context |
| PDF / Word `.docx` / Excel `.xlsx` / PowerPoint `.pptx` / OpenDocument `.odt` | Extracted to text and pasted as context |
| `.zip` | A listing of the archive's contents (names and sizes), not the contents themselves |
| Video (`.mp4`, `.mov`, `.mkv`, …) | Metadata plus up to 4 frames as images for a vision model (needs `ffmpeg` on the server; without it, metadata only) |
| Audio (`.mp3`, `.wav`, …) | Metadata only — there is **no speech transcription**, so the model cannot hear the audio |
| Anything else | Saved on the server and noted to the model, not silently dropped |

Limits: 20 MB per text/document file, 200 MB per video/audio file,
and extracted text is truncated at 200,000 characters per file. PDF
extraction is best-effort: scanned/image-only or encoded-font PDFs may
yield little or no text, and the model is told so.

## Saving replies and the files page

- Each fenced code block in a reply gets a save button that writes it
  to the server as `response-<timestamp>.<ext>` with a Download link.
- Any reply can be saved as a `.txt` file, and the header
  **Save last reply (.txt)** button does the same for the most recent
  reply. Saving uses the answer only (thinking is included only if
  there is no answer).
- The **Files** page lists the upload directory: download, View in a
  browser tab, upload, delete one file, or batch-delete selected
  files.

## Reply stats

Each reply shows its speed stats — tokens, seconds, tokens/s,
time-to-first-token, and context usage (`prompt + generated / num_ctx`,
plus `done_reason` when it is not `stop`). While waiting for the first
token, a live timer counts up.

## Troubleshooting

| Symptom | What to do |
|---------|------------|
| "another reply is already generating (in another tab?)" | A reply is still generating in another session — possibly a tab that was closed mid-reply. Wait for it, press Stop in that tab, or press **Reset** to stop all sessions |
| Reply seems locked up, thinking stopped | Wait for the stall detection (60 s of silence), then use **Continue reply**, raise the Context size, or start a New chat. Unchecking **Model thinking** avoids long thinking entirely |
| "Model … does not support thinking" note | That model has no thinking capability; the request was retried without `think: true` and answered normally. Uncheck **Model thinking** for that model to skip the retry |
| Model picker is empty / "checking Ollama…" | Ollama is not reachable at the `--ollama` URL, or no models are pulled. Check `ollama list` and the server console line `Ollama: …` |
| PDF gives no text | It is probably scanned/image-only; extraction is best-effort and the model is told no text could be read |
| Video has no frames | `ffmpeg` is not installed on the server; only metadata was sent |
| Chat history gone after restart | Sessions are in server memory only and are lost when Olchat restarts |
| New chat tab did not open | Popup blocked — allow popups for this site. The current chat was not cleared |

## Notes and limitations

- Single file, Python standard library only; the only external tool it
  may call is `ffmpeg`/`ffprobe` if installed.
- No login and no TLS: LAN use only, like Ollama itself.
- One generation at a time across all 4 sessions.
- Sessions, generation state and settings are server-memory only.
