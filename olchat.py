#!/usr/bin/env python3
"""
Olchat - a minimal single-file web UI for Ollama (Python stdlib only).

Features
- chat with any Ollama model, streaming replies
- model picker (loaded from Ollama /api/tags)
- image upload: sent to vision models as base64 (llava, qwen2.5vl, gemma3, ...)
- images over 1,000,000 pixels are downscaled in the browser to under 1M
  pixels before upload (same aspect ratio; GIFs are left untouched)
- header buttons: "Stop model" unloads the selected model from Ollama
  memory (keep_alive 0); "CPU load" shows this server's CPU load averages
- text file upload: file content is pasted into the prompt as context
- other files are read too: PDF / Word (.docx) / Excel (.xlsx) /
  PowerPoint (.pptx) / OpenDocument (.odt) are extracted to text,
  .zip files list their contents, video (.mp4, .mov, .mkv, ...) sends
  metadata plus a few frames to vision models (ffmpeg on the server,
  if installed), audio (.mp3, .wav, ...) sends metadata only - no
  transcription - and anything else is noted, not silently dropped
- per-reply speed stats (tokens, seconds, tokens/s)
- live waiting timer while the first token is coming, plus time-to-first-token
- save a code block from a reply (```c, ```html, ```xml, ...) to a file on the server, then download it
- save any reply's raw text as a .txt file
- top-bar button: always-visible "Save last reply (.txt)" that downloads the last reply's raw text
- chat sessions live in server memory (128 MB cap in total): there
  are at most 4 sessions, with ids 1, 2, 3 and 4 chosen from the
  header "Session" selector. A dropped network connection does not
  lose the history - "Reload" fetches this tab's session back from
  the server, and "New chat" opens a fresh chat in a new web tab
  on the next free session id, leaving the existing chat tab
  visible for review; if all 4 ids are in use, the oldest session
  (least recently used, never the tab you clicked from, never one
  that is generating) is removed and its id reused
- if the connection drops mid-reply, the server keeps generating:
  it keeps draining Ollama and the client, on reconnect, keeps
  receiving the rest of the reply (polling /api/generation) until it
  is complete - "Stop" cancels the generation, it does not just drop it
- context size selector (4K / 8K / 16K / 32K / 64K): sent to Ollama as
  num_ctx on every chat request, and remembered in the server session
- thinking models: "thinking" output (the API thinking field, or
  inline <think>...</think>) is shown in its own block, with a
  header "Show thinking: On/Off" toggle to hide it; thinking is
  not sent back to Ollama in later history, so it does not eat
  the context. A separate header "Model thinking" checkbox
  controls the model itself: checked sends "think": true,
  unchecked sends "think": false in the chat JSON (models that
  cannot disable thinking use their lowest level; models with no
  thinking capability reject think:true, so that request is
  retried without it and a note says so). The checkbox is
  remembered in the server session, like the context size
- stall / context-limit handling: if Ollama stops sending data
  mid-reply (60 s of silence, OLCHAT_STALL_SECONDS to change), ends
  the stream without a done message, or stops with
  done_reason=length (context limit, thinking cut off with no final
  answer), Olchat ends the reply as incomplete instead of waiting
  forever, says why (with prompt/generated token counts vs the
  context size), saves the partial reply, and offers a
  "Continue reply" button to resume the chat; "Stop" also works
  while Ollama is silent, not only when the next token arrives
- "Reset" header button: stops every generating reply in every
  session/tab and frees the one-generation-at-a-time lock, for
  when a tab was closed mid-reply and its generation is still
  running on the server; chat histories are kept
- /files page: list, download, upload, and delete files in the server directory
  (batch delete selected files; View link per file opens it in a browser tab)
- LAN reachable: binds 0.0.0.0 by default

Run:
    python3 olchat.py                                  # http://localhost:8080
    python3 olchat.py --port 8090                      # different port
    python3 olchat.py --ollama http://192.168.1.50:11434   # Ollama on another box

Notes
- Images only work with a vision model. Text files work with any model.
- No login: anyone on your LAN who knows the address can use it.
  Keep it behind your home network, like Ollama itself.
"""

import argparse
import base64
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

# ---------------------------------------------------------------- config

DEFAULT_OLLAMA = "http://localhost:11434"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
MAX_UPLOAD_BYTES = 20 * 1024 * 1024          # per file (text / documents)
MAX_MEDIA_UPLOAD_BYTES = 200 * 1024 * 1024   # per file (video / audio)
MAX_TEXT_CONTEXT = 200 * 1024                # chars of a text file sent to the model
MAX_ATTACHMENTS = 5
MAX_VIDEO_FRAMES = 4                         # frames sent to a vision model
SESSION_MAX_BYTES = 128 * 1024 * 1024        # all chat sessions held in server memory
SESSION_IDS = ("1", "2", "3", "4")           # the only session ids; max 4 sessions
MAX_SESSIONS = len(SESSION_IDS)
CONTEXT_SIZES = (4096, 8192, 16384, 32768, 65536)   # selectable context windows
DEFAULT_NUM_CTX = 8192
# Mid-reply silence longer than this is treated as Ollama having
# stalled (e.g. thinking cut off at the context limit with the
# connection left open): the reply is ended as incomplete so the
# chat can be continued, instead of waiting forever. The first
# chunk gets much longer, for model loading + prompt processing.
STREAM_STALL_SECONDS = 60
FIRST_CHUNK_TIMEOUT = 1800

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
TEXT_EXTS = {
    ".txt", ".md", ".py", ".js", ".ts", ".html", ".css", ".json", ".csv",
    ".tsv", ".log", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sh",
    ".c", ".h", ".cpp", ".java", ".go", ".rs", ".sql", ".tex", ".srt",
    ".vtt", ".rst", ".org", ".bat", ".ps1", ".r", ".rb", ".php", ".pl",
    ".swift", ".kt", ".lua",
}
DOC_EXTS = {".pdf", ".docx", ".xlsx", ".pptx", ".odt"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".flv"}
AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma"}

# ---------------------------------------------------------------- html

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Olchat - Ollama</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         background: #171717; color: #e8e8e8; height: 100vh; display: flex; flex-direction: column; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 14px;
           background: #202020; border-bottom: 1px solid #333; flex-wrap: wrap; }
  header h1 { font-size: 19px; margin: 0 8px 0 0; font-weight: 800; color: #6cb0ff; letter-spacing: .5px; }
  header select, header button { background: #2d2d2d; color: #e8e8e8; border: 1px solid #444;
           border-radius: 6px; padding: 6px 10px; font-size: 14px; cursor: pointer; }
  header select { max-width: 260px; }
  header label.check { display: inline-flex; gap: 5px; align-items: center;
           background: #2d2d2d; color: #e8e8e8; border: 1px solid #444;
           border-radius: 6px; padding: 6px 10px; font-size: 14px; cursor: pointer; }
  header label.check input { cursor: pointer; margin: 0; }
  #status { font-size: 12px; color: #999; margin-left: auto; }
  #status.ok { color: #6c9; } #status.bad { color: #e66; }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 820px; width: 100%; margin: 0 auto; padding: 10px 14px; border-radius: 10px;
         line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
  .msg.user { background: #2b4a6b; align-self: flex-end; }
  .msg.assistant { background: #262626; align-self: flex-start; }
  .msg.system { background: #3a2b2b; color: #f0b0b0; align-self: center; font-size: 14px; }
  .msg pre { background: #111; padding: 10px; border-radius: 6px; overflow-x: auto; white-space: pre; }
  .msg code { background: #111; padding: 1px 5px; border-radius: 4px; font-family: ui-monospace, monospace; font-size: 13px; }
  .msg pre code { background: none; padding: 0; }
  .msg img.att { max-width: 220px; max-height: 220px; border-radius: 6px; display: block; margin: 6px 0; }
  .msg video.att { max-width: 320px; max-height: 220px; border-radius: 6px; display: block; margin: 6px 0; }
  .msg audio.att { display: block; margin: 6px 0; max-width: 100%; }
  .stats { font-size: 12px; color: #888; margin-top: 6px; }
  .dlbtn { display: inline-block; margin-top: 8px; background: #2b6cb0; color: #fff; border: none;
           border-radius: 6px; padding: 5px 12px; font-size: 13px; cursor: pointer; }
  .dlbtn:disabled { background: #444; cursor: default; }
  .dllink { display: inline-block; margin-top: 8px; color: #6cb0ff; font-size: 13px; }
  .thinking { color: #888; font-style: italic; }
  .thinking-block { color: #999; font-style: italic; font-size: 14px;
           border-left: 3px solid #444; padding: 6px 10px; margin: 0 0 8px;
           background: #1e1e1e; border-radius: 0 6px 6px 0; }
  .thinking-label { font-size: 12px; color: #777; font-style: normal;
           text-transform: uppercase; letter-spacing: .5px; margin-bottom: 4px; }
  .thinking-body { max-height: 300px; overflow-y: auto; white-space: pre-wrap; }
  body.hide-thinking .thinking-block { display: none; }
  .note { color: #f0c080; font-size: 14px; margin-top: 8px; }
  .continueBtn { display: inline-block; margin-top: 8px; margin-right: 8px;
           background: #2b6cb0; color: #fff; border: none; border-radius: 6px;
           padding: 5px 12px; font-size: 13px; cursor: pointer; }
  .continueBtn:disabled { background: #444; cursor: default; }
  #composer { border-top: 1px solid #333; padding: 10px 14px; background: #202020; }
  #chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .chip { display: flex; align-items: center; gap: 6px; background: #2d2d2d; border: 1px solid #444;
          border-radius: 6px; padding: 4px 8px; font-size: 13px; }
  .chip img { width: 36px; height: 36px; object-fit: cover; border-radius: 4px; }
  .chip button { background: none; border: none; color: #e66; cursor: pointer; font-size: 14px; padding: 0 2px; }
  #row { display: flex; gap: 8px; max-width: 860px; margin: 0 auto; }
  #input { flex: 1; background: #2d2d2d; color: #e8e8e8; border: 1px solid #444; border-radius: 8px;
           padding: 10px 12px; font-size: 15px; font-family: inherit; resize: vertical; min-height: 44px; max-height: 200px; }
  #row button { background: #2b6cb0; color: #fff; border: none; border-radius: 8px; padding: 0 18px;
           font-size: 15px; cursor: pointer; }
  #row button:disabled { background: #444; cursor: default; }
  #attachBtn { background: #2d2d2d !important; color: #e8e8e8 !important; border: 1px solid #444 !important; }
  #hint { max-width: 860px; margin: 6px auto 0; font-size: 12px; color: #777; }
  #composer.dragover { outline: 2px dashed #2b6cb0; outline-offset: -4px; }
</style>
</head>
<body>
<header>
  <h1>Olchat</h1>
  <select id="model"><option value="">loading models...</option></select>
  <select id="ctx" title="Context window sent to Ollama (num_ctx) - larger holds more chat history, but needs more memory and reloads the model">
    <option value="4096">Context 4K</option>
    <option value="8192" selected>Context 8K</option>
    <option value="16384">Context 16K</option>
    <option value="32768">Context 32K</option>
    <option value="65536">Context 64K</option>
  </select>
  <select id="sessionSel" title="Chat session on the server - choose 1, 2, 3 or 4 (max 4 sessions; New chat reuses the oldest session when all 4 are in use)">
    <option value="1">Session 1</option>
    <option value="2">Session 2</option>
    <option value="3">Session 3</option>
    <option value="4">Session 4</option>
  </select>
  <button id="newBtn" title="Open a new chat in a new tab on the next free session id (1-4) - this chat stays here for review; if all 4 sessions are in use, the oldest one is removed and reused">New chat</button>
  <label class="check" title="Model thinking on/off: checked sends think:true, unchecked sends think:false in the chat JSON. Models that cannot disable thinking use their lowest level instead."><input type="checkbox" id="modelThink" checked>Model thinking</label>
  <button id="thinkBtn" title="Show or hide the model's thinking output (display only - the Model thinking checkbox controls the model itself)">Show thinking: On</button>
  <button id="reloadBtn" title="Reload this tab's chat session saved on the server">Reload</button>
  <button id="filesBtn" title="View files on the server">Files</button>
  <button id="saveLastBtn" disabled title="Save the last reply as a .txt file">Save last reply (.txt)</button>
  <button id="stopModelBtn" title="Unload the selected model from Ollama memory">Stop model</button>
  <button id="resetBtn" title="Stop every generating reply in all tabs/sessions and free the lock (chat histories are kept) - use when a closed tab left a reply generating">Reset</button>
  <button id="cpuBtn" title="Show this server's CPU load">CPU load</button>
  <span id="status">checking Ollama...</span>
</header>
<div id="chat"></div>
<div id="composer">
  <div id="chips"></div>
  <div id="row">
    <button id="attachBtn" title="Attach image or file">&#128206;</button>
    <textarea id="input" rows="1" placeholder="Type a message... (Enter to send, Shift+Enter for a new line)"></textarea>
    <button id="sendBtn">Send</button>
    <button id="stopBtn" disabled>Stop</button>
  </div>
  <div id="hint">Images go to vision models. Text, PDF, Word, Excel, PowerPoint and zip files are read as text. Video sends metadata + a few frames to vision models (needs ffmpeg on the server). Audio sends metadata only, no transcription.</div>
  <input type="file" id="fileInput" multiple hidden>
</div>
<script>
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('input');
const modelEl = document.getElementById('model');
const ctxEl = document.getElementById('ctx');
const sessionSel = document.getElementById('sessionSel');
const statusEl = document.getElementById('status');
const chipsEl = document.getElementById('chips');
const sendBtn = document.getElementById('sendBtn');
const stopBtn = document.getElementById('stopBtn');
const saveLastBtn = document.getElementById('saveLastBtn');
const reloadBtn = document.getElementById('reloadBtn');
const thinkBtn = document.getElementById('thinkBtn');
const modelThinkEl = document.getElementById('modelThink');
// Show/hide the model's thinking output (header toggle, remembered
// in this browser). Thinking is kept either way; this only hides it.
let showThinking = true;
try { showThinking = localStorage.getItem('olchat_show_thinking') !== '0'; } catch (e) {}
function applyThinkingToggle(){
  document.body.classList.toggle('hide-thinking', !showThinking);
  thinkBtn.textContent = 'Show thinking: ' + (showThinking ? 'On' : 'Off');
}
thinkBtn.onclick = () => {
  showThinking = !showThinking;
  try { localStorage.setItem('olchat_show_thinking', showThinking ? '1' : '0'); } catch (e) {}
  applyThinkingToggle();
};
applyThinkingToggle();
let messages = [];          // {role, content, images:[{stored,kind,name,url}]}
let attachments = [];       // pending attachments for the next message
let aborter = null;
let lastReply = '';         // raw text of the most recent assistant reply
let currentGenId = null;    // generation id of the reply in flight, if any
let resumeCtx = null;       // {genId, div, body, t0, firstTokenAt, full, pushed}
let resumeTimer = null;
let stopRequested = false;  // Stop button pressed (vs. a network drop)
// Each tab has its own chat session on the server. Session ids are
// only 1, 2, 3 or 4 (max 4 sessions), chosen from the header Session
// selector and kept in the ?session= URL id (also sessionStorage for
// reloads). "New chat" opens a new tab and the server allocates it
// the next free id - or removes the oldest session and reuses its
// id when all 4 are in use - so this tab's dialog stays visible for
// review and tabs do not overwrite each other.
const urlParams = new URLSearchParams(location.search);
const SESSION_IDS = ['1', '2', '3', '4'];
let sessionId = urlParams.get('session')
  || (() => { try { return sessionStorage.getItem('olchat_session_id'); } catch (e) { return null; } })();
if (!SESSION_IDS.includes(sessionId)) sessionId = '1';
const wantNewChat = urlParams.get('newchat') === '1';
const newChatFrom = urlParams.get('from') || '';
let initialModel = urlParams.get('model') || '';
let initialNumCtx = urlParams.get('num_ctx') || '';
let initialThink = urlParams.get('think') || '';
function rememberSession(id){
  if (!id) return;
  sessionId = id;
  if (SESSION_IDS.includes(id)) sessionSel.value = id;
  try { sessionStorage.setItem('olchat_session_id', id); } catch (e) {}
  const u = new URL(location.href);
  u.searchParams.set('session', id);
  u.searchParams.delete('model');
  u.searchParams.delete('num_ctx');
  u.searchParams.delete('think');
  u.searchParams.delete('newchat');
  u.searchParams.delete('from');
  history.replaceState(null, '', u);
}
async function refreshSessionOptions(){
  // Label the Session selector with what is in each of the 4 slots.
  try {
    const r = await fetch('/api/sessions');
    const j = await r.json();
    if (!r.ok) return;
    const byId = {};
    (j.sessions || []).forEach(s => { byId[s.session_id] = s; });
    [...sessionSel.options].forEach(opt => {
      const s = byId[opt.value];
      opt.textContent = 'Session ' + opt.value
        + (!s || !s.exists || !s.count ? ' (empty)'
           : s.generating ? ' (generating, ' + s.count + ' msgs)'
           : ' (' + s.count + ' msgs)');
    });
    if (SESSION_IDS.includes(sessionId)) sessionSel.value = sessionId;
  } catch (e) { /* labels are a nicety; choosing still works */ }
}
sessionSel.addEventListener('focus', refreshSessionOptions);
sessionSel.onchange = () => {
  // Switch this tab to the chosen session (1-4). Disabled while a
  // reply is generating in this tab, so a finishing reply cannot
  // sync into the wrong session; Stop or Reset first.
  const id = sessionSel.value;
  if (id === sessionId) return;
  stopResumePolling();
  currentGenId = null;
  // An empty target session inherits the current header settings.
  initialModel = modelEl.value;
  initialNumCtx = ctxEl.value;
  initialThink = modelThinkEl.checked ? '1' : '0';
  rememberSession(id);
  loadSession(true);
};

// Images over 1M pixels are downscaled in the browser before upload.
const MAX_IMAGE_PIXELS = 1000000;

// Target size for an image: unchanged if it is already <= 1M pixels,
// otherwise scaled down (same aspect ratio) to just under 1M pixels.
function downscaleDims(w, h){
  if (w * h <= MAX_IMAGE_PIXELS) return [w, h];
  const s = Math.sqrt(MAX_IMAGE_PIXELS / (w * h));
  let nw = Math.max(1, Math.floor(w * s));
  let nh = Math.max(1, Math.floor(h * s));
  if (nw * nh >= MAX_IMAGE_PIXELS) { if (nw >= nh) nw--; else nh--; }
  return [nw, nh];
}

// If this is an image over 1M pixels, return a downscaled copy (< 1M px);
// anything else (small images, GIFs, non-images) comes back unchanged.
// Never throws: on any failure the original file is returned.
async function maybeDownscaleImage(file){
  if (!file.type || !file.type.startsWith('image/') || file.type === 'image/gif') return file;
  try {
    const url = URL.createObjectURL(file);
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('cannot load image'));
      im.src = url;
    });
    URL.revokeObjectURL(url);
    const [nw, nh] = downscaleDims(img.naturalWidth, img.naturalHeight);
    if (nw === img.naturalWidth && nh === img.naturalHeight) return file;
    const canvas = document.createElement('canvas');
    canvas.width = nw; canvas.height = nh;
    canvas.getContext('2d').drawImage(img, 0, 0, nw, nh);
    const type = (file.type === 'image/png' || file.type === 'image/webp') ? file.type : 'image/jpeg';
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, type, 0.92));
    if (!blob) return file;
    const resized = new File([blob], file.name, { type: blob.type });
    showSystem('Resized ' + file.name + ' from ' + img.naturalWidth + 'x' + img.naturalHeight
      + ' to ' + nw + 'x' + nh + ' (under 1M pixels)');
    return resized;
  } catch (e) {
    return file;
  }
}

function esc(s){ return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function render(text){
  let e = esc(text);
  e = e.replace(/```(\w*)\n([\s\S]*?)```/g, (m,l,c)=>'<pre><code>'+c.replace(/<br>/g,'\n')+'</code></pre>');
  e = e.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  e = e.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  return e.replace(/\n/g, '<br>');
}
// Split inline <think>...</think> (or <thinking>) out of a reply.
// Returns {thinking, answer, unterminated}. An unterminated block is
// the context-limit case: thinking was cut off before any answer.
function splitThinking(text){
  text = text || '';
  let thinking = '', answer = '', unterminated = false;
  const re = /<(think|thinking)>([\s\S]*?)(?:<\/\1>|$)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    answer += text.slice(last, m.index);
    thinking += m[2];
    if (!m[0].endsWith('</' + m[1] + '>')) unterminated = true;
    last = m.index + m[0].length;
    if (unterminated) break;
  }
  if (!unterminated) answer += text.slice(last);
  return { thinking: thinking, answer: answer, unterminated: unterminated };
}
function ensureThinkingEl(div){
  let el = div.querySelector('.thinking-block');
  if (!el) {
    el = document.createElement('div');
    el.className = 'thinking-block';
    el.innerHTML = '<div class="thinking-label">Thinking</div><div class="thinking-body"></div>';
    div.insertBefore(el, div.querySelector('.body'));
  }
  return el;
}
function setThinking(div, thinking){
  if (!thinking) return;
  const body = ensureThinkingEl(div).querySelector('.thinking-body');
  // Cap what is displayed (the full text is still kept): rendering a
  // huge thinking block on every token can lock the page up itself.
  body.textContent = thinking.length > 20000
    ? '... [earlier thinking not shown]\n' + thinking.slice(-20000)
    : thinking;
  body.scrollTop = body.scrollHeight;
}
function ensureNoteEl(div){
  let el = div.querySelector('.note');
  if (!el) {
    el = document.createElement('div');
    el.className = 'note';
    div.appendChild(el);
  }
  return el;
}
// Why a reply is incomplete, or '' if it finished normally. This is
// how the context-limit / stalled-thinking case is identified:
// done_reason=length, thinking with no final answer, or the server
// reporting that Ollama stopped sending data.
function incompleteNote(o){
  const ctx = o.numCtx || parseInt(ctxEl.value, 10);
  const used = (o.promptEval || 0) + (o.evalCount || 0);
  const usage = used ? ' (prompt ' + (o.promptEval || 0) + ' + generated '
    + (o.evalCount || 0) + ' = ' + used + ' tokens, context ' + ctx + ')' : '';
  if (o.note) return o.note + usage;
  if (o.doneReason === 'length') {
    return 'Reply stopped at the length/context limit (done_reason=length)'
      + usage + '. The thinking/answer may be cut off. Continue below, '
      + 'raise the Context size, or start a New chat if the context is full.';
  }
  if (o.thinking && !(o.full || '').trim()) {
    return 'Thinking ended without a final answer' + usage
      + ' - it may have hit the context limit. Continue below to ask '
      + 'for the final answer directly.';
  }
  if (o.unterminated) {
    return 'Thinking was cut off before it finished' + usage
      + '. Continue below to resume.';
  }
  if (o.status === 'incomplete') {
    return 'Reply ended incomplete' + usage + '. Continue below to resume.';
  }
  return '';
}
function addContinueButton(div, noAnswer){
  if (div.querySelector('.continueBtn')) return;
  const btn = document.createElement('button');
  btn.className = 'continueBtn';
  btn.textContent = 'Continue reply';
  btn.onclick = () => {
    btn.disabled = true;
    inputEl.value = noAnswer
      ? 'Your thinking was cut off, possibly by the context limit. Stop thinking now and give your final answer directly, based on the conversation so far.'
      : 'Continue from where you stopped, without repeating what you already wrote.';
    send();
  };
  div.appendChild(btn);
}
function addMsg(role, content, atts, thinking){
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  let html = '';
  if (atts) for (const a of atts) {
    if (a.kind === 'image') html += '<img class="att" src="'+a.url+'">';
    else if (a.kind === 'video') html += '<video class="att" src="'+a.url+'" controls></video>';
    else if (a.kind === 'audio') html += '<audio class="att" src="'+a.url+'" controls></audio>';
  }
  let answer = content || '';
  if (role === 'assistant' && !thinking) {
    const split = splitThinking(answer);
    thinking = split.thinking; answer = split.answer;
  }
  html += '<div class="body">' + render(answer) + '</div>';
  div.innerHTML = html;
  if (thinking) setThinking(div, thinking);
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}
function showSystem(text){ addMsg('system', text); }

async function loadModels(){
  try {
    const r = await fetch('/api/models');
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    modelEl.innerHTML = '';
    for (const m of j.models) {
      const o = document.createElement('option');
      o.value = m.name; o.textContent = m.name;
      modelEl.appendChild(o);
    }
    statusEl.textContent = 'Ollama connected (' + j.models.length + ' models)';
    statusEl.className = 'ok';
  } catch (e) {
    modelEl.innerHTML = '<option value="">(no models)</option>';
    statusEl.textContent = 'Ollama offline: ' + e.message;
    statusEl.className = 'bad';
  }
}

function chipIcon(a){
  if (a.kind === 'image') return '<img src="'+a.url+'">';
  if (a.kind === 'video') return '&#127916; ';
  if (a.kind === 'audio') return '&#127925; ';
  if (a.kind === 'archive') return '&#128230; ';
  return '&#128196; ';
}
function renderChips(){
  chipsEl.innerHTML = '';
  attachments.forEach((a, i) => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.innerHTML = chipIcon(a) + esc(a.name)
      + ' <button title="Remove">&times;</button>';
    chip.querySelector('button').onclick = () => { attachments.splice(i, 1); renderChips(); };
    chipsEl.appendChild(chip);
  });
}

async function uploadFiles(files){
  const fd = new FormData();
  for (const f of files) fd.append('file', await maybeDownscaleImage(f));
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    for (const f of j.files) attachments.push(f);
    if (attachments.length > 5) attachments = attachments.slice(0, 5);
    renderChips();
  } catch (e) {
    showSystem('Upload failed: ' + e.message);
  }
}

document.getElementById('attachBtn').onclick = () => document.getElementById('fileInput').click();
document.getElementById('fileInput').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };

// Chat sessions live in server memory (128 MB cap in total), not just
// in this page. Each tab has its own session (see sessionId above):
// Reload fetches this tab's session back after a dropped connection
// or refresh, and New chat opens a fresh session in a new tab.
function fmtSessionSize(n){
  if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MB';
  if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
  return n + ' B';
}
function fmtStats(g, t0, firstTokenAt){
  let stats = '';
  if (firstTokenAt) stats = 'first token in ' + ((firstTokenAt - t0) / 1000).toFixed(1) + 's';
  if (g.eval_count && g.eval_duration) {
    const secs = g.eval_duration / 1e9;
    const tps = (g.eval_count / secs).toFixed(1);
    stats += (stats ? ' - ' : '') + g.eval_count + ' tokens in ' + secs.toFixed(1) + 's - ' + tps + ' tokens/s';
    if (g.prompt_eval_count && g.prompt_eval_duration) {
      const p = (g.prompt_eval_count / (g.prompt_eval_duration / 1e9)).toFixed(0);
      stats += ' (prompt ' + p + ' tokens/s)';
    }
  }
  if (g.prompt_eval_count || g.eval_count) {
    const ctx = g.num_ctx || parseInt(ctxEl.value, 10);
    stats += (stats ? ' - ' : '') + 'context ' + ((g.prompt_eval_count || 0) + (g.eval_count || 0)) + '/' + ctx;
  }
  if (g.done_reason && g.done_reason !== 'stop') {
    stats += (stats ? ' - ' : '') + 'done_reason=' + g.done_reason;
  }
  return stats;
}
function stopResumePolling(){
  if (resumeTimer) { clearInterval(resumeTimer); resumeTimer = null; }
  resumeCtx = null;
}
// After a drop, keep receiving the rest of the reply from the server:
// poll /api/generation for the same gen_id until it is done/stopped.
// The server keeps generating after the drop, so this gets the full
// reply, not just what had arrived before the drop.
function startResumePolling(ctx){
  stopResumePolling();
  resumeCtx = ctx;
  currentGenId = ctx.genId;
  sendBtn.disabled = true; stopBtn.disabled = false; sessionSel.disabled = true;
  let failures = 0;
  resumeTimer = setInterval(async () => {
    let g;
    try {
      const r = await fetch('/api/generation?gen_id=' + encodeURIComponent(ctx.genId)
        + (sessionId ? '&session_id=' + encodeURIComponent(sessionId) : ''));
      g = await r.json();
      if (!r.ok) throw new Error(g.error || r.statusText);
      failures = 0;
    } catch (e) {
      failures++;
      if (failures > 5) ensureNoteEl(ctx.div).textContent = 'still reconnecting to the server...';
      return;  // keep polling: the network may still be down
    }
    if (g.reply !== undefined && g.reply !== ctx.full) {
      ctx.full = g.reply;
      if (!ctx.firstTokenAt && ctx.full) ctx.firstTokenAt = Date.now();
      ctx.body.innerHTML = render(ctx.full);
      chatEl.scrollTop = chatEl.scrollHeight;
    }
    if (g.thinking !== undefined && g.thinking !== ctx.thinking) {
      ctx.thinking = g.thinking;
      if (!ctx.firstTokenAt && ctx.thinking) ctx.firstTokenAt = Date.now();
      setThinking(ctx.div, ctx.thinking);
      chatEl.scrollTop = chatEl.scrollHeight;
    }
    if (g.status === 'done' || g.status === 'stopped' || g.status === 'error'
        || g.status === 'incomplete') {
      stopResumePolling();
      if (g.status === 'error' && !ctx.full && !ctx.thinking) {
        ctx.body.innerHTML = render('Error: ' + (g.error || 'generation failed'));
      } else {
        const note = incompleteNote({ note: g.note, doneReason: g.done_reason,
          full: ctx.full, thinking: ctx.thinking, status: g.status,
          promptEval: g.prompt_eval_count, evalCount: g.eval_count,
          numCtx: g.num_ctx });
        if (!ctx.pushed && (ctx.full || ctx.thinking)) {
          messages.push({ role: 'assistant', content: ctx.full,
                          thinking: ctx.thinking || undefined,
                          incomplete: note ? true : undefined,
                          done_reason: g.done_reason || undefined });
          ctx.pushed = true;
        }
        if (ctx.full || ctx.thinking) {
          lastReply = ctx.full || ctx.thinking; saveLastBtn.disabled = false;
          if (ctx.full) addSaveButtons(ctx.div, ctx.full);
        }
        const stats = fmtStats(g, ctx.t0, ctx.firstTokenAt);
        if (stats) {
          const s = document.createElement('div');
          s.className = 'stats'; s.textContent = stats;
          ctx.div.appendChild(s);
        }
        if (note) {
          ensureNoteEl(ctx.div).textContent = note;
          addContinueButton(ctx.div, !ctx.full.trim());
        }
        if (g.status === 'done' || g.status === 'incomplete') syncSession();
      }
      currentGenId = null;
      sendBtn.disabled = false; stopBtn.disabled = true; sessionSel.disabled = false;
      chatEl.scrollTop = chatEl.scrollHeight;
      inputEl.focus();
    } else if (g.status === 'unknown') {
      stopResumePolling();
      if (!ctx.full && !ctx.thinking) ctx.body.innerHTML = render('(generation lost - the server may have restarted)');
      if (!ctx.pushed && (ctx.full || ctx.thinking)) {
        messages.push({ role: 'assistant', content: ctx.full,
                        thinking: ctx.thinking || undefined, incomplete: true });
      }
      if (ctx.full || ctx.thinking) {
        lastReply = ctx.full || ctx.thinking; saveLastBtn.disabled = false;
        if (ctx.full) addSaveButtons(ctx.div, ctx.full);
        ensureNoteEl(ctx.div).textContent = 'Generation was lost (the server may have restarted). Continue below to resume.';
        addContinueButton(ctx.div, !ctx.full.trim());
      }
      currentGenId = null;
      sendBtn.disabled = false; stopBtn.disabled = true; sessionSel.disabled = false;
    }
    // status 'running' or 'idle': keep polling for the rest.
  }, 800);
}
async function loadSession(manual){
  try {
    const r = await fetch('/api/session'
      + (sessionId ? '?session_id=' + encodeURIComponent(sessionId) : ''));
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    stopResumePolling();
    if (j.session_id) rememberSession(j.session_id);
    messages = (j.messages || []).filter(m => m.role === 'user' || m.role === 'assistant');
    if (j.model) {
      const opt = [...modelEl.options].find(o => o.value === j.model);
      if (opt) modelEl.value = j.model;
    } else if (initialModel) {
      // Fresh tab from "New chat": inherit the model from the old tab.
      const opt = [...modelEl.options].find(o => o.value === initialModel);
      if (opt) modelEl.value = initialModel;
    }
    if (j.num_ctx && ['4096', '8192', '16384', '32768', '65536'].includes(String(j.num_ctx))) {
      ctxEl.value = String(j.num_ctx);
    }
    if (!messages.length && initialNumCtx
        && ['4096', '8192', '16384', '32768', '65536'].includes(initialNumCtx)) {
      ctxEl.value = initialNumCtx;
    }
    if (typeof j.think === 'boolean') modelThinkEl.checked = j.think;
    if (!messages.length && (initialThink === '0' || initialThink === '1')) {
      modelThinkEl.checked = initialThink === '1';
    }
    if (!messages.length && (initialModel || initialNumCtx || initialThink)) {
      initialModel = ''; initialNumCtx = ''; initialThink = '';
      syncSession();
    }
    chatEl.innerHTML = '';
    lastReply = '';
    saveLastBtn.disabled = true;
    for (let i = 0; i < messages.length; i++) {
      const m = messages[i];
      const div = addMsg(m.role, m.content, m.images, m.thinking);
      if (m.role === 'assistant' && (m.content || m.thinking)) {
        lastReply = m.content || m.thinking;
        if (m.content) addSaveButtons(div, m.content);
        const note = incompleteNote({ doneReason: m.done_reason, full: m.content,
          thinking: m.thinking, status: m.incomplete ? 'incomplete' : '' });
        if (note) {
          ensureNoteEl(div).textContent = note;
          if (i === messages.length - 1) addContinueButton(div, !(m.content || '').trim());
        }
      }
    }
    if (lastReply) saveLastBtn.disabled = false;
    reloadBtn.title = 'Session on server: ' + messages.length + ' message(s), '
      + fmtSessionSize(j.bytes || 0) + ' / 128 MB - click to reload it';
    if (manual) showSystem('Reloaded ' + messages.length + ' message(s) from the server ('
      + fmtSessionSize(j.bytes || 0) + ' / 128 MB).');
    // A reply was still generating when we (re)loaded: resume
    // receiving the rest of it instead of showing only the part
    // that had arrived before the drop.
    const g = j.generation;
    if (g && g.status === 'running' && g.id) {
      const div = addMsg('assistant', g.reply || '', null, g.thinking || '');
      const ctx = { genId: g.id, div: div, body: div.querySelector('.body'),
                    t0: Date.now(),
                    firstTokenAt: (g.reply || g.thinking) ? Date.now() : 0,
                    full: g.reply || '', thinking: g.thinking || '', pushed: false };
      if (!g.reply && !g.thinking) ctx.body.innerHTML = '<span class="thinking">reply still generating on the server...</span>';
      startResumePolling(ctx);
    }
    chatEl.scrollTop = chatEl.scrollHeight;
    refreshSessionOptions();
  } catch (e) {
    if (manual) showSystem('Reload failed: ' + e.message);
  }
}
// Backup sync after a reply completes cleanly. The server is already
// authoritative (it stores the user message when /api/chat arrives and
// the assistant reply as it streams), so this only runs on success -
// syncing after a network error would overwrite the partial reply the
// server kept with this page's shorter copy.
async function syncSession(){
  try {
    await fetch('/api/session', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, model: modelEl.value, messages: messages,
                             num_ctx: parseInt(ctxEl.value, 10),
                             think: modelThinkEl.checked }) });
  } catch (e) { /* server copy from /api/chat is still there */ }
}
// Changing the context / model-thinking checkbox is a setting, not
// a message: save it right away so a reload before the next send
// still restores it.
ctxEl.onchange = () => syncSession();
modelThinkEl.onchange = () => syncSession();
document.getElementById('newBtn').onclick = () => {
  // Open a fresh chat in a new tab. This tab is left exactly as it
  // is - dialog visible for review, session untouched on the server.
  // The new tab asks the server to allocate it the next free
  // session id of 1..4; if all 4 are in use, the server removes
  // the oldest session (never this tab's) and reuses its id.
  // Opened synchronously here so popup blockers allow it.
  const url = '/?newchat=1&from=' + encodeURIComponent(sessionId)
    + (modelEl.value ? '&model=' + encodeURIComponent(modelEl.value) : '')
    + '&num_ctx=' + encodeURIComponent(ctxEl.value)
    + '&think=' + (modelThinkEl.checked ? '1' : '0');
  const tab = window.open(url, '_blank');
  if (!tab) showSystem('Popup blocked - allow popups for this site to open a new chat tab. This chat was not cleared.');
};
reloadBtn.onclick = () => loadSession(true);
window.addEventListener('online', () => loadSession(true));
document.getElementById('filesBtn').onclick = () => window.open(
  '/files' + (sessionId ? '?session=' + encodeURIComponent(sessionId) : ''), '_blank');
saveLastBtn.onclick = async () => {
  if (!lastReply) return;
  saveLastBtn.disabled = true; saveLastBtn.textContent = 'Saving...';
  try {
    const r = await fetch('/api/save', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: lastReply, ext: 'txt' }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    const a = document.createElement('a');
    a.href = j.url; a.download = j.name;
    document.body.appendChild(a); a.click(); a.remove();
    saveLastBtn.textContent = 'Saved ✓';
  } catch (e) {
    saveLastBtn.textContent = 'Save failed';
  }
  setTimeout(() => { saveLastBtn.textContent = 'Save last reply (.txt)'; saveLastBtn.disabled = false; }, 2000);
};

const stopModelBtn = document.getElementById('stopModelBtn');
const cpuBtn = document.getElementById('cpuBtn');
stopModelBtn.onclick = async () => {
  const model = modelEl.value;
  if (!model) { showSystem('No model selected.'); return; }
  // Cancel the generation on the server first, or it would keep
  // generating after the drop (that is the point of the resume
  // feature) even though the user asked to stop it.
  if (currentGenId) {
    try { await fetch('/api/cancel_generation', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, gen_id: currentGenId }) }); } catch (e) {}
  }
  stopRequested = true;
  if (aborter) aborter.abort();   // stop any reply in flight first
  stopModelBtn.disabled = true; stopModelBtn.textContent = 'Stopping...';
  try {
    const r = await fetch('/api/stop_model', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: model }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    showSystem(j.still_loaded ? ('Model ' + model + ' is still loaded.')
      : ('Model ' + model + ' stopped (unloaded from memory).'));
  } catch (e) {
    showSystem('Stop model failed: ' + e.message);
  }
  stopModelBtn.disabled = false; stopModelBtn.textContent = 'Stop model';
};
const resetBtn = document.getElementById('resetBtn');
resetBtn.onclick = async () => {
  // Free the one-generation lock: stop every generating reply in
  // every session, e.g. one left running by a tab that was closed
  // mid-reply. Chat histories are kept.
  if (!confirm('Stop all generating replies in all tabs? Chat histories are kept.')) return;
  resetBtn.disabled = true; resetBtn.textContent = 'Resetting...';
  try {
    const r = await fetch('/api/reset', { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: '{}' });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    stopRequested = true;
    if (aborter) aborter.abort();
    stopResumePolling();
    currentGenId = null;
    sendBtn.disabled = false; stopBtn.disabled = true; sessionSel.disabled = false;
    showSystem(j.stopped
      ? ('Reset: stopped ' + j.stopped + ' generating repl'
         + (j.stopped === 1 ? 'y' : 'ies')
         + ' - the lock is free, you can send now.')
      : 'Reset: nothing was generating - the lock is free, you can send now.');
  } catch (e) {
    showSystem('Reset failed: ' + e.message);
  }
  resetBtn.disabled = false; resetBtn.textContent = 'Reset';
};
cpuBtn.onclick = async () => {
  cpuBtn.disabled = true; cpuBtn.textContent = 'Checking...';
  try {
    const r = await fetch('/api/cpu');
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    showSystem('Server CPU load (1m / 5m / 15m): ' + j.load1.toFixed(2) + ' / '
      + j.load5.toFixed(2) + ' / ' + j.load15.toFixed(2) + ' (' + j.cores + ' cores)');
  } catch (e) {
    showSystem('CPU load failed: ' + e.message);
  }
  cpuBtn.disabled = false; cpuBtn.textContent = 'CPU load';
};

// Map a fenced-code language tag to a file extension.
const LANG_EXT = {
  c: 'c', h: 'h', cpp: 'cpp', 'c++': 'cpp', cxx: 'cpp', 'c#': 'cs',
  python: 'py', py: 'py', html: 'html', css: 'css',
  javascript: 'js', js: 'js', typescript: 'ts', ts: 'ts',
  json: 'json', xml: 'xml', sql: 'sql', bash: 'sh', sh: 'sh', shell: 'sh',
  java: 'java', go: 'go', rust: 'rs', rs: 'rs', yaml: 'yaml', yml: 'yaml',
  toml: 'toml', markdown: 'md', md: 'md', txt: 'txt', text: 'txt', svg: 'svg',
};
const DISPLAY = { xml: 'XML', html: 'HTML', css: 'CSS', js: 'JS', ts: 'TS',
  sql: 'SQL', c: 'C', 'c++': 'C++', cpp: 'C++' };
function displayLang(lang){ return DISPLAY[lang] || (lang.charAt(0).toUpperCase() + lang.slice(1)); }

// Does this text look like XML? Starts with <?xml or a <tag> and has a closing tag.
function looksLikeXml(s){
  const t = s.trim();
  return (t.startsWith('<?xml') || /^<[A-Za-z][\w:.-]*(\s[^>]*)?>/.test(t))
      && /<\/[A-Za-z][\w:.-]*\s*>/.test(t);
}

// Does this text look like a whole HTML document?
function looksLikeHtml(s){
  const t = s.trim().toLowerCase();
  return (t.startsWith('<!doctype html') || t.startsWith('<html'))
      && t.includes('</html>');
}

// Find saveable code in a reply: {content, ext, label} per block.
// 1. fenced code blocks with a known language tag (```c, ```html, ...)
// 2. a plain fence whose content is XML or HTML
// 3. bare XML / HTML anywhere in the text, even with prose before/after it
function findSaveableBlocks(text){
  const blocks = [];
  const fenceRe = /```\s*([A-Za-z0-9_+#-]*)[ \t]*\r?\n?([\s\S]*?)```/g;
  let m;
  while ((m = fenceRe.exec(text))) {
    const lang = (m[1] || '').toLowerCase();
    const body = m[2].trim();
    if (!body) continue;
    const ext = LANG_EXT[lang];
    if (ext) { blocks.push({ content: body, ext: ext, label: displayLang(lang) }); continue; }
    if (looksLikeXml(body)) { blocks.push({ content: body, ext: 'xml', label: 'XML' }); continue; }
    if (looksLikeHtml(body)) { blocks.push({ content: body, ext: 'html', label: 'HTML' }); continue; }
  }
  if (blocks.length) return blocks;
  const start = text.search(/<\?xml[\s>]|<[A-Za-z][\w:.-]*(\s[^>]*)?>|<!doctype html/i);
  if (start >= 0) {
    const tail = text.slice(start);
    const closes = tail.match(/<\/[A-Za-z][\w:.-]*\s*>/g);
    if (closes) {
      const last = closes[closes.length - 1];
      const candidate = tail.slice(0, tail.lastIndexOf(last) + last.length).trim();
      if (looksLikeXml(candidate)) blocks.push({ content: candidate, ext: 'xml', label: 'XML' });
      else if (looksLikeHtml(candidate)) blocks.push({ content: candidate, ext: 'html', label: 'HTML' });
    }
  }
  return blocks;
}

function attachSaveHandler(btn, content, ext){
  btn.onclick = async () => {
    btn.disabled = true; btn.textContent = 'Saving...';
    try {
      const r = await fetch('/api/save', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: content, ext: ext }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.statusText);
      const a = document.createElement('a');
      a.href = j.url; a.download = j.name;
      a.className = 'dllink'; a.textContent = 'Download ' + j.name;
      btn.replaceWith(a);
    } catch (e) {
      btn.disabled = false; btn.textContent = 'Save failed: ' + e.message;
    }
  };
}

function addSaveButtons(div, text){
  const blocks = findSaveableBlocks(text);
  blocks.forEach((b, i) => {
    const btn = document.createElement('button');
    btn.className = 'dlbtn';
    btn.textContent = 'Save ' + b.label + (blocks.length > 1 ? ' ' + (i + 1) : '') + ' to server';
    attachSaveHandler(btn, b.content, b.ext);
    div.appendChild(btn);
  });
  // Always offer the whole raw reply as a .txt file.
  const txtBtn = document.createElement('button');
  txtBtn.className = 'dlbtn';
  txtBtn.textContent = 'Save reply as .txt';
  attachSaveHandler(txtBtn, text, 'txt');
  div.appendChild(txtBtn);
}
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
const composer = document.getElementById('composer');
composer.addEventListener('dragover', (e) => { e.preventDefault(); composer.classList.add('dragover'); });
composer.addEventListener('dragleave', () => composer.classList.remove('dragover'));
composer.addEventListener('drop', (e) => {
  e.preventDefault(); composer.classList.remove('dragover');
  if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
});

stopBtn.onclick = async () => {
  // Intentional stop: tell the server to cancel the generation, so
  // it does not keep running in the background like a dropped
  // connection would. Then abort the local stream.
  if (currentGenId) {
    try { await fetch('/api/cancel_generation', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, gen_id: currentGenId }) }); } catch (e) {}
  }
  stopRequested = true;
  if (aborter) aborter.abort();
  // If we were already resuming after a drop (no live stream), the
  // poller will see 'stopped' and finalise the partial reply.
};
sendBtn.onclick = send;

async function send(){
  const text = inputEl.value.trim();
  if (!text && !attachments.length) return;
  if (!modelEl.value) { showSystem('No model selected - is Ollama running?'); return; }
  if (aborter || resumeTimer) { showSystem('A reply is still generating - wait for it, or press Stop.'); return; }
  const genId = (crypto.randomUUID ? crypto.randomUUID()
    : 'gen-' + Date.now() + '-' + Math.random().toString(36).slice(2));
  currentGenId = genId; stopRequested = false;
  const atts = attachments; attachments = []; renderChips();
  const userMsg = { role: 'user', content: text, images: atts };
  messages.push(userMsg);
  addMsg('user', text || '(attachment)', atts);
  inputEl.value = '';
  sendBtn.disabled = true; stopBtn.disabled = false; sessionSel.disabled = true;
  const div = addMsg('assistant', '');
  const body = div.querySelector('.body');
  const t0 = Date.now();
  let firstTokenAt = 0;
  let lastChunkAt = 0;
  let full = '';            // final answer text (thinking split out)
  let thinking = '';        // thinking text (API field + inline <think>)
  let thinkingField = '';
  let rawFull = '';         // content exactly as streamed
  let unterminated = false;
  let completed = false;
  let pushed = false;
  let assistantMsg = null;
  let doneReason = '';
  let promptEval = 0, evalCount = 0;
  let serverNote = '';
  let infoNote = '';
  let streamStarted = false;
  let resuming = false;
  let aborted = false;
  // Throttled rendering: re-rendering a huge thinking/answer block on
  // every token is O(n^2) and can lock the page up by itself.
  let renderPending = false;
  function renderNow(){
    renderPending = false;
    if (thinking) setThinking(div, thinking);
    body.innerHTML = render(full);
    chatEl.scrollTop = chatEl.scrollHeight;
  }
  function scheduleRender(){
    if (renderPending) return;
    renderPending = true;
    setTimeout(renderNow, 120);
  }
  const waitTimer = setInterval(() => {
    if (!firstTokenAt) {
      const s = ((Date.now() - t0) / 1000).toFixed(1);
      body.innerHTML = '<span class="thinking">waiting... ' + s + 's</span>';
    } else if (lastChunkAt && Date.now() - lastChunkAt > 10000) {
      const s = Math.round((Date.now() - lastChunkAt) / 1000);
      ensureNoteEl(div).textContent = 'No data from Ollama for ' + s
        + 's - if this continues, Olchat will end the reply as incomplete '
        + 'and you can continue it. Stop works while it is silent, too.';
    }
  }, 250);
  aborter = new AbortController();
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, model: modelEl.value, messages: messages, gen_id: genId,
                             num_ctx: parseInt(ctxEl.value, 10),
                             think: modelThinkEl.checked }),
      signal: aborter.signal,
    });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      throw new Error(j.error || ('HTTP ' + res.status));
    }
    streamStarted = true;
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const j = JSON.parse(line);
        lastChunkAt = Date.now();
        if (j.olchat_note) serverNote = j.olchat_note;
        if (j.olchat_info) infoNote = j.olchat_info;
        if (j.message && j.message.thinking) {
          if (!firstTokenAt) firstTokenAt = Date.now();
          thinkingField += j.message.thinking;
          thinking = thinkingField + splitThinking(rawFull).thinking;
          scheduleRender();
        }
        if (j.message && j.message.content) {
          if (!firstTokenAt) firstTokenAt = Date.now();
          rawFull += j.message.content;
          const split = splitThinking(rawFull);
          full = split.answer; unterminated = split.unterminated;
          thinking = thinkingField + split.thinking;
          scheduleRender();
        }
        if (j.done && !completed) {
          completed = true;
          doneReason = j.done_reason || '';
          promptEval = j.prompt_eval_count || 0;
          evalCount = j.eval_count || 0;
          if ((full || thinking) && !pushed) {
            assistantMsg = { role: 'assistant', content: full,
                             thinking: thinking || undefined,
                             done_reason: doneReason || undefined };
            messages.push(assistantMsg);
            pushed = true;
          }
          const stats = fmtStats(Object.assign({}, j,
            { num_ctx: parseInt(ctxEl.value, 10) }), t0, firstTokenAt);
          if (stats) {
            const s = document.createElement('div');
            s.className = 'stats'; s.textContent = stats;
            div.appendChild(s);
          }
        }
      }
    }
    renderNow();
    if (!full && !thinking && completed) body.innerHTML = render('(empty reply)');
  } catch (e) {
    if (e.name === 'AbortError') {
      // Intentional Stop: keep the partial reply as the stopped reply.
      aborted = true;
      renderNow();
      if (!full && !thinking) body.innerHTML = render('(stopped)');
      if ((full || thinking) && !pushed) {
        assistantMsg = { role: 'assistant', content: full,
                         thinking: thinking || undefined, incomplete: true };
        messages.push(assistantMsg);
        pushed = true;
      }
      ensureNoteEl(div).textContent = 'Stopped. Continue below to resume, or send a new message.';
      addContinueButton(div, !full.trim());
    } else if (streamStarted && !stopRequested) {
      // Network drop mid-reply, not a Stop: the server keeps
      // generating this gen_id, so resume receiving the rest of it.
      // Do not push the partial reply yet - the poller finalises it
      // once the generation is done, with the full text.
      resuming = true;
      renderNow();
      ensureNoteEl(div).textContent = 'Connection dropped - reply is still generating on the server, reconnecting...';
      startResumePolling({ genId: genId, div: div, body: body, t0: t0,
                           firstTokenAt: firstTokenAt, full: full,
                           thinking: thinking, pushed: pushed });
    } else {
      body.innerHTML = render('Error: ' + e.message);
    }
  } finally {
    clearInterval(waitTimer);
    aborter = null;
    if (resuming) {
      // Poller owns this reply now: it updates the bubble, adds the
      // save buttons and stats, and re-enables Send when done.
      chatEl.scrollTop = chatEl.scrollHeight;
      return;
    }
    // Stream ended without a done message (Ollama closed it early,
    // or the server ended a stalled reply): that is incomplete, not
    // a lock-up - save the partial reply and offer to continue.
    let endedIncomplete = false;
    if (streamStarted && !completed && !aborted) {
      endedIncomplete = true;
      if (!serverNote) serverNote = 'Ollama stream ended without a done message - the reply may be incomplete (thinking cut off at the context limit can do this).';
      if ((full || thinking) && !pushed) {
        assistantMsg = { role: 'assistant', content: full,
                         thinking: thinking || undefined, incomplete: true };
        messages.push(assistantMsg);
        pushed = true;
      }
    }
    const note = aborted ? '' : incompleteNote({ note: serverNote,
      doneReason: doneReason, full: full, thinking: thinking,
      unterminated: unterminated,
      status: endedIncomplete ? 'incomplete' : '',
      promptEval: promptEval, evalCount: evalCount });
    if (note) {
      ensureNoteEl(div).textContent = note;
      addContinueButton(div, !full.trim());
      if (assistantMsg) assistantMsg.incomplete = true;
    } else if (infoNote) {
      ensureNoteEl(div).textContent = infoNote;
    }
    if (full || thinking) {
      lastReply = full || thinking; saveLastBtn.disabled = false;
      if (full) addSaveButtons(div, full);
    }
    if (completed || endedIncomplete || aborted) { currentGenId = null; syncSession(); }
    sendBtn.disabled = false; stopBtn.disabled = true; sessionSel.disabled = false;
    chatEl.scrollTop = chatEl.scrollHeight;
    inputEl.focus();
  }
}

loadModels().then(async () => {
  if (wantNewChat) {
    // New chat tab: ask the server for the next free session id
    // of 1..4 (oldest session removed and reused if all 4 are in
    // use, never the tab this was opened from).
    try {
      const r = await fetch('/api/session/new', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ exclude: newChatFrom }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.statusText);
      rememberSession(j.session_id);
      await loadSession(false);
      if (j.reused && j.cleared_messages) {
        showSystem('All 4 sessions were in use, so the oldest session ('
          + j.session_id + ', ' + j.cleared_messages
          + ' message(s)) was removed and reused for this new chat.');
      }
      return;
    } catch (e) {
      showSystem('New chat session allocation failed: ' + e.message);
    }
  }
  loadSession(false);
});
inputEl.focus();
</script>
</body>
</html>
"""

FILES_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Olchat - Files</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         background: #171717; color: #e8e8e8; }
  header { display: flex; gap: 16px; align-items: center; padding: 12px 16px;
           background: #202020; border-bottom: 1px solid #333; }
  header h1 { font-size: 17px; margin: 0; }
  header a { color: #6cb0ff; text-decoration: none; font-size: 14px; }
  #wrap { max-width: 860px; margin: 0 auto; padding: 16px; }
  #uploadRow { display: flex; gap: 8px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }
  #uploadRow button { background: #2b6cb0; color: #fff; border: none; border-radius: 6px;
           padding: 7px 14px; font-size: 14px; cursor: pointer; }
  #msg { font-size: 13px; color: #999; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #333; }
  th { color: #999; font-weight: 600; }
  td a { color: #6cb0ff; text-decoration: none; }
  button.del { background: #5a2b2b; color: #f0b0b0; border: 1px solid #7a3a3a;
           border-radius: 6px; padding: 4px 10px; font-size: 13px; cursor: pointer; }
</style>
</head>
<body>
<header><h1>Server files</h1><a id="backLink" href="/">&larr; Back to chat</a></header>
<script>
(function(){
  var s = new URLSearchParams(location.search).get('session');
  if (s) document.getElementById('backLink').href = '/?session=' + encodeURIComponent(s);
})();
</script>
<div id="wrap">
  <div id="uploadRow">
    <input type="file" id="fileInput" multiple>
    <button id="uploadBtn">Upload</button>
    <button id="delSelBtn" disabled>Delete selected</button>
    <span id="msg"></span>
  </div>
  <table>
    <thead><tr><th><input type="checkbox" id="selAll" title="Select all"></th><th>Name</th><th>Size</th><th>Modified</th><th></th><th></th><th></th></tr></thead>
    <tbody id="rows"><tr><td colspan="7">loading...</td></tr></tbody>
  </table>
</div>
<script>
function fmtSize(n){
  if (n > 1048576) return (n / 1048576).toFixed(1) + ' MB';
  if (n > 1024) return (n / 1024).toFixed(1) + ' KB';
  return n + ' B';
}
function updateDelBtn(){
  const n = document.querySelectorAll('.sel:checked').length;
  const b = document.getElementById('delSelBtn');
  b.disabled = n === 0;
  b.textContent = n ? 'Delete selected (' + n + ')' : 'Delete selected';
}
async function refresh(){
  const r = await fetch('/api/files');
  const j = await r.json();
  const rows = document.getElementById('rows');
  rows.innerHTML = '';
  if (!j.files.length) { rows.innerHTML = '<tr><td colspan="7">No files yet.</td></tr>'; updateDelBtn(); return; }
  for (const f of j.files) {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td><input type="checkbox" class="sel"></td><td></td><td>' + fmtSize(f.size) + '</td><td>'
      + new Date(f.mtime * 1000).toLocaleString() + '</td>'
      + '<td><a href="' + f.url + '" target="_blank">View</a></td>'
      + '<td><a href="' + f.url + '" download>Download</a></td>'
      + '<td><button class="del">Delete</button></td>';
    tr.children[1].textContent = f.name;
    tr.querySelector('.sel').value = f.stored;
    tr.querySelector('.sel').onchange = updateDelBtn;
    tr.querySelector('.del').onclick = async () => {
      if (!confirm('Delete ' + f.name + '?')) return;
      await fetch('/api/delete', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ stored: f.stored }) });
      refresh();
    };
    rows.appendChild(tr);
  }
  updateDelBtn();
}
document.getElementById('selAll').onchange = (e) => {
  document.querySelectorAll('.sel').forEach(c => { c.checked = e.target.checked; });
  updateDelBtn();
};
document.getElementById('delSelBtn').onclick = async () => {
  const sel = [...document.querySelectorAll('.sel:checked')];
  if (!sel.length) return;
  if (!confirm('Delete ' + sel.length + ' selected file(s)?')) return;
  for (const c of sel) {
    await fetch('/api/delete', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stored: c.value }) });
  }
  document.getElementById('selAll').checked = false;
  refresh();
};
document.getElementById('uploadBtn').onclick = async () => {
  const inp = document.getElementById('fileInput');
  if (!inp.files.length) return;
  const fd = new FormData();
  for (const f of inp.files) fd.append('file', f);
  const msg = document.getElementById('msg');
  msg.textContent = 'Uploading...';
  const r = await fetch('/api/upload', { method: 'POST', body: fd });
  const j = await r.json();
  msg.textContent = r.ok ? 'Uploaded ' + j.files.length + ' file(s).'
                         : ('Failed: ' + (j.error || r.statusText));
  inp.value = '';
  refresh();
};
refresh();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------- helpers


def safe_filename(name):
    name = os.path.basename(name or "file")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name[:100] or "file"


def file_kind(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in TEXT_EXTS:
        return "text"
    if ext in DOC_EXTS:
        return "document"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext == ".zip":
        return "archive"
    mime, _ = mimetypes.guess_type(filename)
    if mime and mime.startswith("image/"):
        return "image"
    if mime and mime.startswith("text/"):
        return "text"
    if mime and mime.startswith("video/"):
        return "video"
    if mime and mime.startswith("audio/"):
        return "audio"
    return "other"


def _truncate_text(text, name=""):
    if len(text) > MAX_TEXT_CONTEXT:
        return (text[:MAX_TEXT_CONTEXT]
                + "\n... [truncated, %d chars in total]" % len(text))
    return text


def _xml_tag_end(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


# -- document text extraction (stdlib only, best effort for PDF) ------
def _docx_text(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for el in root.iter():
        if _xml_tag_end(el.tag) == "p":
            parts = []
            for sub in el.iter():
                t = _xml_tag_end(sub.tag)
                if t == "t" and sub.text:
                    parts.append(sub.text)
                elif t == "tab":
                    parts.append("\t")
                elif t == "br":
                    parts.append("\n")
            paras.append("".join(parts))
    return "\n".join(paras)


def _pptx_text(path):
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist()
                       if re.fullmatch(r"ppt/slides/slide\d+\.xml", n))
        slides = []
        for i, name in enumerate(names, 1):
            root = ET.fromstring(z.read(name))
            lines = [el.text for el in root.iter()
                     if _xml_tag_end(el.tag) == "t" and el.text]
            slides.append("--- Slide %d ---\n%s" % (i, "\n".join(lines)))
    return "\n".join(slides)


def _xlsx_text(path):
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if _xml_tag_end(si.tag) == "si":
                    shared.append("".join(
                        t.text or "" for t in si.iter()
                        if _xml_tag_end(t.tag) == "t"))
        names = sorted(n for n in z.namelist()
                       if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        out = []
        for name in names:
            root = ET.fromstring(z.read(name))
            rows = {}
            for row in root.iter():
                if _xml_tag_end(row.tag) != "row":
                    continue
                rnum = int(row.get("r", "1"))
                cells = {}
                for c in row:
                    if _xml_tag_end(c.tag) != "c":
                        continue
                    ref = c.get("r", "A1")
                    col = 0
                    for ch in re.match(r"([A-Z]+)", ref).group(1):
                        col = col * 26 + (ord(ch) - ord("A") + 1)
                    val = ""
                    for sub in c:
                        t = _xml_tag_end(sub.tag)
                        if t == "v":
                            val = sub.text or ""
                        elif t == "is":
                            val = "".join(x.text or "" for x in sub.iter()
                                          if _xml_tag_end(x.tag) == "t")
                    if c.get("t") == "s" and val.isdigit():
                        val = shared[int(val)] if int(val) < len(shared) else val
                    cells[col] = val
                if cells:
                    rows[rnum] = cells
            for rnum in sorted(rows):
                cells = rows[rnum]
                out.append("\t".join(cells.get(c, "")
                                     for c in range(1, max(cells) + 1)))
    return "\n".join(out)


def _odt_text(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    paras = []
    for el in root.iter():
        if _xml_tag_end(el.tag) == "p":
            paras.append("".join(t for t in el.itertext()))
    return "\n".join(paras)


def _pdf_string(data):
    """Decode one PDF literal string (bytes between parens)."""
    if data.startswith(b"\xfe\xff"):
        try:
            return data[2:].decode("utf-16-be")
        except UnicodeDecodeError:
            pass
    out = bytearray()
    i = 0
    while i < len(data):
        c = data[i:i + 1]
        if c == b"\\" and i + 1 < len(data):
            n = data[i + 1:i + 2]
            if n in b"nrtbf":
                out += {"n": b"\n", "r": b"\r", "t": b"\t",
                        "b": b"\b", "f": b"\f"}[n.decode()]
                i += 2
            elif n.isdigit():
                j = i + 1
                while j < len(data) and j < i + 4 and data[j:j + 1].isdigit():
                    j += 1
                try:
                    out.append(int(data[i + 1:j], 8) & 0xFF)
                except ValueError:
                    pass
                i = j
            else:
                out += n
                i += 2
        else:
            out += c
            i += 1
    return bytes(out).decode("utf-8", "replace")


def _pdf_stream_text(raw):
    """Text from one (decompressed) PDF content stream."""
    parts = []
    for m in re.finditer(rb"\((?:[^()\\]|\\.)*\)\s*Tj", raw):
        s = m.group(0)
        inner = s[1:s.rindex(b")")]
        parts.append(_pdf_string(inner))
    for m in re.finditer(rb"\[(?:[^\[\]\\]|\\.)*\]\s*TJ", raw):
        for s in re.findall(rb"\((?:[^()\\]|\\.)*\)", m.group(0)):
            parts.append(_pdf_string(s[1:-1]))
    return " ".join(parts)


def _pdf_text(path):
    # Best effort: most PDFs store text in Flate-compressed content
    # streams. Encoded / subset fonts and scanned (image-only) PDFs
    # will come back thin or empty - the caller says so.
    with open(path, "rb") as f:
        data = f.read()
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            try:
                raw = zlib.decompress(raw, -15)
            except zlib.error:
                pass
        chunks.append(_pdf_stream_text(raw))
    return "\n".join(c for c in chunks if c.strip())


def _zip_text(path):
    with zipfile.ZipFile(path) as z:
        lines = []
        for info in z.infolist()[:200]:
            lines.append("%s (%d bytes)" % (info.filename, info.file_size))
        if len(z.infolist()) > 200:
            lines.append("... and %d more entries"
                         % (len(z.infolist()) - 200))
    return "Files in this archive:\n" + "\n".join(lines)


def extract_document_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _pdf_text(path)
    if ext == ".docx":
        return _docx_text(path)
    if ext == ".xlsx":
        return _xlsx_text(path)
    if ext == ".pptx":
        return _pptx_text(path)
    if ext == ".odt":
        return _odt_text(path)
    return ""


# -- media (video / audio): ffprobe metadata, ffmpeg frames -----------
def _run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return b""


def _media_info(path):
    """One-line-ish description: duration, size, codecs, resolution."""
    size_mb = os.path.getsize(path) / (1024 * 1024) if os.path.exists(path) else 0
    if shutil.which("ffprobe"):
        out = _run(["ffprobe", "-v", "error", "-show_format",
                    "-show_streams", "-of", "json", path], timeout=30)
        try:
            info = json.loads(out or b"{}")
            fmt = info.get("format", {})
            dur = fmt.get("duration")
            lines = ["Format: %s, %.1f MB%s"
                     % (fmt.get("format_name", "?"), size_mb,
                        (", %s s" % float(dur)) if dur else "")]
            for s in info.get("streams", []):
                if s.get("codec_type") == "video":
                    lines.append("Video: %s %sx%s%s"
                                 % (s.get("codec_name", "?"),
                                    s.get("width", "?"), s.get("height", "?"),
                                    (", %s fps" % s.get("avg_frame_rate", ""))
                                    if s.get("avg_frame_rate") not in (None, "0/0") else ""))
                elif s.get("codec_type") == "audio":
                    lines.append("Audio: %s, %s Hz, %s channel(s)"
                                 % (s.get("codec_name", "?"),
                                    s.get("sample_rate", "?"),
                                    s.get("channels", "?")))
            return "\n".join(lines)
        except (ValueError, TypeError):
            pass
    # No ffprobe: fall back to the MP4 mvhd box for duration, if present.
    dur = None
    try:
        with open(path, "rb") as f:
            head = f.read(1024 * 1024)
        i = head.find(b"mvhd")
        if i > 0:
            ver = head[i + 4]
            if ver == 0:
                timescale, duration = struct.unpack(">II", head[i + 12:i + 20])
            else:
                timescale, duration = struct.unpack(">II", head[i + 20:i + 28])
            if timescale:
                dur = duration / timescale
    except OSError:
        pass
    return "%.1f MB%s (install ffmpeg for full details)" % (
        size_mb, (", %s s" % round(dur, 1)) if dur else "")


def _media_duration(path):
    if shutil.which("ffprobe"):
        out = _run(["ffprobe", "-v", "error", "-show_entries",
                    "format=duration", "-of", "csv=p=0", path], timeout=30)
        try:
            return float(out.decode().strip())
        except ValueError:
            return 0
    return 0


def _video_frames(path):
    """Up to MAX_VIDEO_FRAMES JPEG frames, base64, for a vision model.

    Needs ffmpeg on the server; returns [] without it. Frames are
    held in memory only, not saved to the uploads directory.
    """
    if not shutil.which("ffmpeg"):
        return []
    dur = _media_duration(path)
    if dur and dur > 1:
        times = sorted({0.5, dur * 0.25, dur * 0.5, dur * 0.75})
    else:
        times = [0.5, 2.0, 5.0, 10.0]
    frames = []
    for t in times[:MAX_VIDEO_FRAMES]:
        out = _run(["ffmpeg", "-v", "error", "-ss", str(round(t, 2)),
                    "-i", path, "-vframes", "1", "-vf", "scale=1280:-2",
                    "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                   timeout=60)
        if out.startswith(b"\xff\xd8"):
            frames.append(base64.b64encode(out).decode())
    return frames


# ---------------------------------------------------------------- session
# Chat sessions live in server memory only (lost on server restart),
# capped at SESSION_MAX_BYTES (128 MB) in total across all sessions.
# Each browser tab has its own session, identified by a session_id in
# its URL: "New chat" opens a new tab with a fresh id, leaving the
# existing tab's dialog visible for review, and the two sessions do
# not overwrite each other. A request with no session_id uses the
# most recently used session, so a plain reconnect / refresh still
# restores the last chat. Messages store text plus attachment
# references (name/stored/url) - the image bytes themselves stay in
# the uploads directory, not in memory.

def _new_gen():
    return {"id": None, "status": "idle", "model": "",
            "num_ctx": DEFAULT_NUM_CTX,
            "reply": "", "thinking": "", "error": "",
            "done_reason": "", "incomplete": False, "note": "",
            "think": True, "info": "",
            "eval_count": 0,
            "eval_duration": 0, "prompt_eval_count": 0,
            "prompt_eval_duration": 0, "cancel": False,
            "cleared": False}


def _split_thinking(text):
    """Split inline <think>...</think> out of a reply.

    Returns (thinking, answer, unterminated). An unterminated block
    is the context-limit case: thinking was cut off before any
    final answer (Ollama's own client shows this as thinking that
    ends without a "done thinking" line).
    """
    text = text or ""
    thinking, answer, unterminated = [], [], False
    last = 0
    for m in re.finditer(r"<(think|thinking)>(.*?)(?:</\1>|$)",
                         text, re.S):
        answer.append(text[last:m.start()])
        thinking.append(m.group(2))
        if not m.group(0).endswith("</%s>" % m.group(1)):
            unterminated = True
            last = len(text)
            break
        last = m.end()
    if not unterminated:
        answer.append(text[last:])
    return "".join(thinking), "".join(answer), unterminated


def _new_session():
    return {"messages": [], "model": "", "num_ctx": DEFAULT_NUM_CTX,
            "think": True,
            "gen": _new_gen(), "last_access": time.time()}


def clean_session_id(value):
    """Return a valid session id ("1".."4"), or None for 'use the
    latest session'. Ids outside 1-4 (e.g. from an older version's
    URL) are not accepted, so there are never more than 4 sessions."""
    if isinstance(value, str) and value in SESSION_IDS:
        return value
    if isinstance(value, int) and str(value) in SESSION_IDS:
        return str(value)
    return None


def _session_bytes(messages):
    try:
        return len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
    except Exception:
        return 0


def clean_num_ctx(value, default=DEFAULT_NUM_CTX):
    """Return value if it is one of the selectable sizes, else default."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n in CONTEXT_SIZES else default


def _clean_message(msg):
    """Keep only what the session needs; drop anything unexpected."""
    if not isinstance(msg, dict):
        return None
    if msg.get("role") not in ("user", "assistant"):
        return None
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    clean = {"role": msg["role"], "content": content}
    thinking = msg.get("thinking")
    if isinstance(thinking, str) and thinking:
        clean["thinking"] = thinking
    if msg.get("incomplete"):
        clean["incomplete"] = True
    if isinstance(msg.get("done_reason"), str) and msg["done_reason"]:
        clean["done_reason"] = msg["done_reason"][:50]
    images = msg.get("images") or []
    if isinstance(images, list) and images:
        atts = []
        for att in images:
            if not isinstance(att, dict):
                continue
            stored = safe_filename(att.get("stored", ""))
            if not stored:
                continue
            atts.append({"name": att.get("name") or stored, "stored": stored,
                         "kind": att.get("kind") or file_kind(stored),
                         "url": "/uploads/" + stored})
        if atts:
            clean["images"] = atts
    return clean


def _trim_messages(messages):
    """Drop oldest messages until the session fits in SESSION_MAX_BYTES.

    Returns (messages, dropped_count). A single message larger than the
    whole cap is truncated instead of dropped, so the session never
    grows past the cap.
    """
    messages = list(messages)
    dropped = 0
    while messages and _session_bytes(messages) > SESSION_MAX_BYTES:
        if len(messages) == 1:
            content = messages[0].get("content", "")
            excess = _session_bytes(messages) - SESSION_MAX_BYTES
            cut = max(0, len(content) - excess - 128)
            messages[0]["content"] = (
                content[:cut] + "\n... [truncated to fit 128 MB session limit]")
            break
        messages.pop(0)
        dropped += 1
    return messages, dropped


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Olchat/1.0"

    # -- plumbing ------------------------------------------------------
    def log_message(self, *args):
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    # -- routes --------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/files":
            body = FILES_PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/models":
            self.proxy_models()
        elif parsed.path == "/api/session":
            self.session_get()
        elif parsed.path == "/api/sessions":
            self.sessions_list()
        elif parsed.path == "/api/generation":
            self.generation_get()
        elif parsed.path == "/api/cpu":
            self.cpu_load()
        elif parsed.path == "/api/files":
            self.list_files()
        elif parsed.path.startswith("/uploads/"):
            self.serve_upload(unquote(parsed.path[len("/uploads/"):]))
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/chat":
            self.handle_chat()
        elif parsed.path == "/api/session":
            self.session_set()
        elif parsed.path == "/api/session/new":
            self.session_new()
        elif parsed.path == "/api/session/clear":
            self.session_clear()
        elif parsed.path == "/api/cancel_generation":
            self.cancel_generation()
        elif parsed.path == "/api/reset":
            self.reset_generations()
        elif parsed.path == "/api/upload":
            self.handle_upload()
        elif parsed.path == "/api/stop_model":
            self.handle_stop_model()
        elif parsed.path == "/api/save":
            self.handle_save()
        elif parsed.path == "/api/delete":
            self.handle_delete()
        else:
            self.send_json({"error": "not found"}, 404)

    # -- chat sessions (server memory, 128 MB cap in total) -------------
    def _get_session_locked(self, sid):
        """Return (sid, session), creating it if needed. Caller holds
        sessions_lock. sid is one of "1".."4"; sid=None means the most
        recently used session (or a fresh session "1"), for a plain
        reconnect / refresh."""
        sessions = self.server.sessions
        if sid is None:
            if sessions:
                sid = max(sessions, key=lambda s: sessions[s]["last_access"])
            else:
                sid = SESSION_IDS[0]
        if sid not in sessions:
            # Keep at most MAX_SESSIONS tabs: evict least recently used
            # idle sessions first. A generating session is never evicted.
            while len(sessions) >= MAX_SESSIONS:
                idle = [s for s in sessions
                        if sessions[s]["gen"].get("status") != "running"]
                if not idle:
                    break
                del sessions[min(idle, key=lambda s: sessions[s]["last_access"])]
            sessions[sid] = _new_session()
        sess = sessions[sid]
        sess["last_access"] = time.time()
        return sid, sess

    def _trim_total_locked(self, keep_sid):
        """Keep all sessions together within SESSION_MAX_BYTES by
        dropping the oldest messages from the least recently used
        idle sessions (never the one just written to)."""
        sessions = self.server.sessions
        def total():
            return sum(_session_bytes(s["messages"]) for s in sessions.values())
        while total() > SESSION_MAX_BYTES:
            candidates = [s for s in sessions if s != keep_sid
                          and sessions[s]["messages"]
                          and sessions[s]["gen"].get("status") != "running"]
            if not candidates:
                break
            oldest = min(candidates,
                         key=lambda s: sessions[s]["last_access"])
            sessions[oldest]["messages"].pop(0)
            if not sessions[oldest]["messages"]:
                del sessions[oldest]

    def _gen_snapshot(self, sess):
        g = dict(sess["gen"])
        g.pop("cancel", None)
        g.pop("cleared", None)
        return g

    def session_get(self):
        parsed = urlparse(self.path)
        wanted = clean_session_id(
            (parse_qs(parsed.query).get("session_id") or [None])[0])
        with self.server.sessions_lock:
            sid, sess = self._get_session_locked(wanted)
            messages = list(sess["messages"])
            result = {"session_id": sid, "messages": messages,
                      "model": sess["model"], "num_ctx": sess["num_ctx"],
                      "think": sess.get("think", True),
                      "count": len(messages),
                      "bytes": _session_bytes(messages),
                      "limit_bytes": SESSION_MAX_BYTES,
                      "generation": self._gen_snapshot(sess)}
        self.send_json(result)

    def sessions_list(self):
        """The 4 session slots and what is in each, for the header
        Session selector labels."""
        with self.server.sessions_lock:
            result = []
            for sid in SESSION_IDS:
                sess = self.server.sessions.get(sid)
                result.append({
                    "session_id": sid,
                    "exists": sess is not None,
                    "count": len(sess["messages"]) if sess else 0,
                    "model": sess["model"] if sess else "",
                    "generating": bool(sess and sess["gen"].get("status")
                                       == "running"),
                    "last_access": sess["last_access"] if sess else 0,
                })
        self.send_json({"sessions": result, "max_sessions": MAX_SESSIONS})

    def session_new(self):
        """Allocate a session id for a New chat tab: the first free
        id of 1..4; if all 4 are in use, remove the oldest session
        (least recently used - preferring an empty one, never the
        tab the user clicked from, never one that is generating)
        and reuse its id. Max 4 sessions, always."""
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            data = {}
        exclude = clean_session_id(data.get("exclude"))
        with self.server.sessions_lock:
            sessions = self.server.sessions
            free = [sid for sid in SESSION_IDS if sid not in sessions]
            reused = False
            cleared = 0
            if free:
                sid = free[0]
                sessions[sid] = _new_session()
            else:
                pool = [s for s in SESSION_IDS if s != exclude
                        and sessions[s]["gen"].get("status") != "running"]
                if not pool:
                    pool = [s for s in SESSION_IDS if s != exclude] \
                        or list(SESSION_IDS)
                empty = [s for s in pool if not sessions[s]["messages"]]
                sid = min(empty or pool,
                          key=lambda s: sessions[s]["last_access"])
                cleared = len(sessions[sid]["messages"])
                # Remove the oldest session; keep its settings until
                # the new tab syncs the ones it inherited.
                keep_ctx = sessions[sid]["num_ctx"]
                keep_think = sessions[sid].get("think", True)
                sessions[sid] = _new_session()
                sessions[sid]["num_ctx"] = keep_ctx
                sessions[sid]["think"] = keep_think
                reused = True
            sessions[sid]["last_access"] = time.time()
        self.send_json({"ok": True, "session_id": sid, "reused": reused,
                        "cleared_messages": cleared,
                        "max_sessions": MAX_SESSIONS})

    def session_set(self):
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        cleaned = [m for m in (_clean_message(m) for m in (data.get("messages") or []))
                   if m is not None]
        model = data.get("model") or ""
        if not isinstance(model, str):
            model = ""
        cleaned, dropped = _trim_messages(cleaned)
        with self.server.sessions_lock:
            sid, sess = self._get_session_locked(
                clean_session_id(data.get("session_id")))
            num_ctx = clean_num_ctx(data.get("num_ctx"), sess["num_ctx"])
            sess["messages"] = cleaned
            sess["model"] = model
            sess["num_ctx"] = num_ctx
            if isinstance(data.get("think"), bool):
                sess["think"] = data["think"]
            think = sess.get("think", True)
            sess["last_access"] = time.time()
            self._trim_total_locked(sid)
        self.send_json({"ok": True, "session_id": sid, "count": len(cleaned),
                        "num_ctx": num_ctx, "think": think,
                        "bytes": _session_bytes(cleaned),
                        "limit_bytes": SESSION_MAX_BYTES,
                        "dropped": dropped})

    def session_clear(self):
        # Kept for API compatibility: clears only the named session.
        # The "New chat" button no longer calls this - it opens a new
        # tab with a fresh session instead, leaving this one visible.
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        with self.server.sessions_lock:
            sid, sess = self._get_session_locked(
                clean_session_id(data.get("session_id")))
            sess["messages"] = []
            sess["model"] = ""
            # num_ctx and think are settings, not chat content: keep
            # them, so a cleared chat does not reset them.
            if sess["gen"].get("status") == "running":
                # A generation in flight is cancelled, not orphaned:
                # its handler thread sees cancel+cleared and drops its
                # reply instead of appending it to the empty session.
                sess["gen"]["cancel"] = True
                sess["gen"]["cleared"] = True
            else:
                sess["gen"] = _new_gen()
            sess["last_access"] = time.time()
        self.send_json({"ok": True, "session_id": sid, "count": 0, "bytes": 0,
                        "limit_bytes": SESSION_MAX_BYTES})

    def generation_get(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        wanted = (qs.get("gen_id") or [None])[0]
        wanted_sid = clean_session_id((qs.get("session_id") or [None])[0])
        with self.server.sessions_lock:
            if wanted_sid:
                sess = self.server.sessions.get(wanted_sid)
                if sess and (not wanted or sess["gen"].get("id") == wanted):
                    snap = self._gen_snapshot(sess)
                    snap["session_id"] = wanted_sid
                    return self.send_json(snap)
            elif wanted:
                for sid, sess in self.server.sessions.items():
                    if sess["gen"].get("id") == wanted:
                        snap = self._gen_snapshot(sess)
                        snap["session_id"] = sid
                        return self.send_json(snap)
            else:
                sid, sess = self._get_session_locked(None)
                snap = self._gen_snapshot(sess)
                snap["session_id"] = sid
                return self.send_json(snap)
        # No such generation here (finished long ago, cancelled and
        # cleared, or the server restarted): tell the poller so it
        # can stop instead of waiting forever.
        self.send_json({"id": wanted, "status": "unknown",
                        "session_id": wanted_sid,
                        "model": "", "reply": "", "thinking": "", "error": "",
                        "done_reason": "", "incomplete": True, "note": "",
                        "num_ctx": DEFAULT_NUM_CTX})

    def cancel_generation(self):
        """Stop a generation in flight. This is what the Stop button
        uses - different from a network drop, which must NOT stop it."""
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        gen_id = data.get("gen_id")
        wanted_sid = clean_session_id(data.get("session_id"))
        cancelled = False
        found_sid = wanted_sid
        with self.server.sessions_lock:
            candidates = ([wanted_sid] if wanted_sid
                          else list(self.server.sessions))
            for sid in candidates:
                sess = self.server.sessions.get(sid)
                if (sess and gen_id and sess["gen"].get("id") == gen_id
                        and sess["gen"].get("status") == "running"):
                    sess["gen"]["cancel"] = True
                    cancelled = True
                    found_sid = sid
                    break
        self.send_json({"ok": True, "cancelled": cancelled,
                        "session_id": found_sid})

    def reset_generations(self):
        """Stop every generating reply in every session and free the
        one-generation-at-a-time lock. For the case where a tab was
        closed mid-reply: by design the server keeps generating so
        the reply can be resumed, but with nobody left to press Stop
        in that tab, every new chat then gets a 409. Chat histories
        are kept; partial replies are saved as stopped."""
        try:
            self.read_body()
        except Exception:
            pass
        with self.server.sessions_lock:
            targets = [(sid, sess["gen"].get("id"))
                       for sid, sess in self.server.sessions.items()
                       if sess["gen"].get("status") == "running"]
            for sid, gen_id in targets:
                self.server.sessions[sid]["gen"]["cancel"] = True
        # Give the handler threads a moment to notice the cancel,
        # save their partial replies, and mark themselves stopped.
        deadline = time.time() + 3
        while time.time() < deadline:
            with self.server.sessions_lock:
                still = [(sid, gen_id) for sid, gen_id in targets
                         if (self.server.sessions.get(sid) or {})
                         .get("gen", {}).get("id") == gen_id
                         and self.server.sessions[sid]["gen"]
                         .get("status") == "running"]
            if not still:
                break
            time.sleep(0.1)
        # Anything still marked running after that has no handler
        # able to finish it (stuck before streaming, or gone):
        # force its generation state back to idle so the lock is
        # free regardless. A late handler for it sees its gen id is
        # no longer current and drops its reply instead of
        # appending it or holding Ollama.
        forced = 0
        with self.server.sessions_lock:
            for sid, gen_id in targets:
                sess = self.server.sessions.get(sid)
                if (sess and sess["gen"].get("id") == gen_id
                        and sess["gen"].get("status") == "running"):
                    sess["gen"] = _new_gen()
                    forced += 1
        self.send_json({"ok": True, "stopped": len(targets),
                        "forced": forced})

    def _session_append_assistant(self, sid, content, thinking="",
                                  incomplete=False, done_reason=""):
        if not content and not thinking:
            return
        with self.server.sessions_lock:
            sess = self.server.sessions.get(sid)
            if not sess:
                return
            msgs = list(sess["messages"])
            msg = {"role": "assistant", "content": content}
            if thinking:
                msg["thinking"] = thinking
            if incomplete:
                msg["incomplete"] = True
            if done_reason:
                msg["done_reason"] = done_reason
            msgs.append(msg)
            msgs, _ = _trim_messages(msgs)
            sess["messages"] = msgs
            sess["last_access"] = time.time()
            self._trim_total_locked(sid)

    # -- ollama proxy --------------------------------------------------
    def proxy_models(self):
        try:
            with urllib.request.urlopen(self.server.ollama + "/api/tags", timeout=10) as r:
                data = json.loads(r.read())
            models = [
                {"name": m["name"], "size": m.get("size", 0)}
                for m in data.get("models", [])
            ]
            self.send_json({"models": models})
        except Exception as e:
            self.send_json({"error": "cannot reach Ollama at %s: %s"
                            % (self.server.ollama, e)}, 502)

    def cpu_load(self):
        # 1/5/15-minute load averages for this machine (Unix only).
        try:
            load1, load5, load15 = os.getloadavg()
        except OSError:
            return self.send_json(
                {"error": "CPU load is not available on this system"}, 501)
        self.send_json({"load1": round(load1, 2), "load5": round(load5, 2),
                        "load15": round(load15, 2),
                        "cores": os.cpu_count() or 0})

    def handle_chat(self):
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        model = data.get("model")
        messages = data.get("messages") or []
        if not model or not messages:
            return self.send_json({"error": "model and messages are required"}, 400)
        gen_id = data.get("gen_id") or secrets.token_hex(8)
        if not isinstance(gen_id, str):
            gen_id = str(gen_id)
        wanted_sid = clean_session_id(data.get("session_id"))
        cleaned, _ = _trim_messages(
            [m for m in (_clean_message(m) for m in messages) if m is not None])

        # One generation at a time across all tabs: Ollama runs one
        # model here, and a second send while one is running would
        # race the first. The client disables Send while generating
        # in its own tab; this is the guard for another tab.
        with self.server.sessions_lock:
            for other_sid, other in self.server.sessions.items():
                if other["gen"].get("status") == "running":
                    return self.send_json(
                        {"error": "another reply is already generating "
                                  "(in another tab?) - wait for it, press "
                                  "Stop in that tab, or press Reset to "
                                  "stop all sessions",
                         "gen_id": other["gen"].get("id"),
                         "session_id": other_sid}, 409)
            sid, sess = self._get_session_locked(wanted_sid)
            num_ctx = clean_num_ctx(data.get("num_ctx"), sess["num_ctx"])
            # Model thinking on/off ("Model thinking" checkbox):
            # checked sends "think": true, unchecked "think": false.
            think = data.get("think")
            if not isinstance(think, bool):
                think = sess.get("think", True)
            sess["gen"] = _new_gen()
            sess["gen"].update({"id": gen_id, "status": "running",
                                "model": model, "num_ctx": num_ctx,
                                "think": think})
            # Save the history (including this new user message) in
            # this tab's server session now, so it survives even if
            # the client drops mid-reply. The assistant reply is
            # appended below, as it streams in.
            sess["messages"] = cleaned
            sess["model"] = model
            sess["num_ctx"] = num_ctx
            sess["think"] = think
            sess["last_access"] = time.time()
            self._trim_total_locked(sid)

        # Resolve attachments on the last user message.
        ollama_messages = []
        for msg in messages:
            # Thinking is never sent back to Ollama: it would eat the
            # context on every later turn and bring the context limit
            # closer. Strip inline <think> blocks too (older sessions).
            _think, content, _unterm = _split_thinking(
                msg.get("content", "") or "")
            entry = {"role": msg.get("role", "user"),
                     "content": content}
            atts = msg.get("images") or []
            images_b64, text_parts = [], []
            for att in atts:
                stored = safe_filename(att.get("stored", ""))
                path = os.path.join(self.server.upload_dir, stored)
                if not stored or not os.path.isfile(path):
                    continue
                kind = file_kind(stored)
                name = att.get("name", stored)
                try:
                    if kind == "image":
                        with open(path, "rb") as f:
                            images_b64.append(base64.b64encode(f.read()).decode())
                    elif kind == "text":
                        with open(path, "r", encoding="utf-8", errors="replace") as f:
                            text = f.read(MAX_TEXT_CONTEXT + 1)
                        text_parts.append("[File: %s]\n%s"
                                          % (name, _truncate_text(text)))
                    elif kind == "document":
                        text = extract_document_text(path)
                        if text.strip():
                            text_parts.append("[File: %s]\n%s"
                                              % (name, _truncate_text(text)))
                        else:
                            text_parts.append(
                                "[File: %s] - no readable text could be "
                                "extracted (it may be a scanned / "
                                "image-only file)." % name)
                    elif kind == "video":
                        info = _media_info(path)
                        frames = _video_frames(path)
                        images_b64.extend(frames)
                        note = ("Frames are for a vision model; use one "
                                "to describe what is in them.") if frames else (
                                "No frames were extracted (ffmpeg is not "
                                "installed on the server).")
                        text_parts.append("[Video: %s]\n%s\n%s"
                                          % (name, info, note))
                    elif kind == "audio":
                        text_parts.append(
                            "[Audio: %s]\n%s\nNote: only metadata is sent "
                            "- there is no speech transcription in this "
                            "app, so the model cannot hear the audio."
                            % (name, _media_info(path)))
                    elif kind == "archive":
                        text_parts.append("[File: %s]\n%s"
                                          % (name, _truncate_text(_zip_text(path))))
                    else:
                        text_parts.append(
                            "[File: %s] - this file type is saved on the "
                            "server but its content was not sent to the "
                            "model." % name)
                except Exception as e:
                    text_parts.append("[File: %s] - could not be read: %s"
                                      % (name, e))
                    continue
            if images_b64:
                entry["images"] = images_b64
            if text_parts:
                entry["content"] = (entry["content"] + "\n\n"
                                    + "\n\n".join(text_parts)).strip()
            # An assistant turn that was only cut-off thinking has no
            # answer to send back; sending an empty message can also
            # confuse some models/templates.
            if entry["role"] == "assistant" and not entry["content"].strip() \
                    and not images_b64:
                continue
            ollama_messages.append(entry)

        def _cancelled_before_start():
            # Reset/Stop while attachments were resolving or Ollama
            # was being contacted: do not start (or keep) a
            # generation nobody wants, and do not hold Ollama.
            with self.server.sessions_lock:
                sess = self.server.sessions.get(sid)
                if sess and sess["gen"].get("id") == gen_id \
                        and not sess["gen"].get("cancel"):
                    return False
                if sess and sess["gen"].get("id") == gen_id:
                    sess["gen"]["status"] = "stopped"
                return True

        if _cancelled_before_start():
            try:
                return self.send_json(
                    {"error": "generation was stopped (Reset) before "
                              "it started"}, 409)
            except (BrokenPipeError, ConnectionResetError):
                return

        payload_obj = {
            "model": model,
            "messages": ollama_messages,
            "stream": True,
            "think": think,
            "options": {"num_ctx": num_ctx},
        }
        info_note = ""

        def _open_upstream(obj):
            req = urllib.request.Request(
                self.server.ollama + "/api/chat",
                data=json.dumps(obj).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            return urllib.request.urlopen(req, timeout=1800)

        try:
            upstream = _open_upstream(payload_obj)
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read() or b"{}").get("error", e.reason)
            except Exception:
                detail = e.reason
            # think:true is rejected (400) for a model with no
            # thinking capability, while think:false is accepted.
            # Retry once without the field, so the checkbox being
            # checked does not break plain models, and tell the
            # client why no thinking will appear.
            if think and ("does not support thinking" in str(detail)
                          or "invalid think" in str(detail)):
                retry_obj = dict(payload_obj)
                retry_obj.pop("think", None)
                try:
                    upstream = _open_upstream(retry_obj)
                    info_note = ("Model %s does not support thinking, "
                                 "so think:true was dropped for this "
                                 "request." % model)
                    with self.server.sessions_lock:
                        sess = self.server.sessions.get(sid)
                        if sess and sess["gen"].get("id") == gen_id:
                            sess["gen"]["info"] = info_note
                except urllib.error.HTTPError as e2:
                    try:
                        detail = json.loads(
                            e2.read() or b"{}").get("error", e2.reason)
                    except Exception:
                        detail = e2.reason
                    with self.server.sessions_lock:
                        sess = self.server.sessions.get(sid)
                        if sess and sess["gen"].get("id") == gen_id:
                            sess["gen"]["status"] = "error"
                            sess["gen"]["error"] = "Ollama: %s" % detail
                    return self.send_json(
                        {"error": "Ollama: %s" % detail}, e2.code)
                except Exception as e2:
                    with self.server.sessions_lock:
                        sess = self.server.sessions.get(sid)
                        if sess and sess["gen"].get("id") == gen_id:
                            sess["gen"]["status"] = "error"
                            sess["gen"]["error"] = \
                                "cannot reach Ollama: %s" % e2
                    return self.send_json(
                        {"error": "cannot reach Ollama: %s" % e2}, 502)
            else:
                with self.server.sessions_lock:
                    sess = self.server.sessions.get(sid)
                    if sess and sess["gen"].get("id") == gen_id:
                        sess["gen"]["status"] = "error"
                        sess["gen"]["error"] = "Ollama: %s" % detail
                return self.send_json({"error": "Ollama: %s" % detail}, e.code)
        except Exception as e:
            with self.server.sessions_lock:
                sess = self.server.sessions.get(sid)
                if sess and sess["gen"].get("id") == gen_id:
                    sess["gen"]["status"] = "error"
                    sess["gen"]["error"] = "cannot reach Ollama: %s" % e
            return self.send_json({"error": "cannot reach Ollama: %s" % e}, 502)

        if _cancelled_before_start():
            try:
                upstream.close()
            except Exception:
                pass
            try:
                return self.send_json(
                    {"error": "generation was stopped (Reset) before "
                              "it started"}, 409)
            except (BrokenPipeError, ConnectionResetError):
                return

        client_gone = False
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            # No Content-Length on a stream: close the connection when the
            # stream ends, or the client waits forever for end-of-body.
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            client_gone = True
        if info_note and not client_gone:
            try:
                self.wfile.write((json.dumps(
                    {"message": {"role": "assistant", "content": "",
                                 "thinking": ""},
                     "done": False, "olchat_info": info_note}) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                client_gone = True
        reply = ""              # final answer (thinking split out)
        thinking = ""           # API thinking field + inline <think>
        thinking_field = ""
        raw_content = ""
        unterminated = False
        eval_info = {}
        cancelled = False
        stalled = False
        stream_error = ""
        saw_done = False
        done_reason = ""
        stall_seconds = getattr(self.server, "stall_seconds",
                                STREAM_STALL_SECONDS)
        first_timeout = getattr(self.server, "first_chunk_timeout",
                                FIRST_CHUNK_TIMEOUT)
        # Read upstream in a thread and poll a queue, so this handler
        # can act while Ollama is silent: Stop must work during a
        # stall, and a stall itself (thinking cut off at the context
        # limit, connection left open, no more data) must end the
        # reply as incomplete instead of locking the chat up forever.
        # (Setting a short socket timeout instead would poison the
        # buffered reader: it cannot be read again after a timeout.)
        lines_q = queue.Queue()

        def _reader():
            try:
                for raw_line in upstream:
                    lines_q.put(raw_line)
            except Exception as e:  # upstream closed / reset
                lines_q.put(("__error__", e))
            finally:
                lines_q.put(None)

        threading.Thread(target=_reader, daemon=True).start()
        started = time.time()
        last_chunk = started
        saw_chunk = False
        while True:
            try:
                item = lines_q.get(timeout=1)
            except queue.Empty:
                with self.server.sessions_lock:
                    sess = self.server.sessions.get(sid)
                    if sess and sess["gen"].get("cancel"):
                        cancelled = True
                        break
                now = time.time()
                if saw_chunk and now - last_chunk > stall_seconds:
                    stalled = True
                    break
                if not saw_chunk and now - started > first_timeout:
                    stalled = True
                    break
                continue
            if item is None:
                break
            if isinstance(item, tuple):
                stream_error = str(item[1])
                break
            line = item
            saw_chunk = True
            last_chunk = time.time()
            with self.server.sessions_lock:
                sess = self.server.sessions.get(sid)
                if sess and sess["gen"].get("cancel"):
                    cancelled = True
                    break
            try:
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    thinking_field += msg["thinking"]
                if msg.get("content"):
                    raw_content += msg["content"]
                inline, reply, unterminated = _split_thinking(raw_content)
                thinking = thinking_field + inline
                if chunk.get("done"):
                    saw_done = True
                    eval_info = chunk
                    done_reason = chunk.get("done_reason") or ""
                # Publish progress for a reconnecting client polling
                # /api/generation, even while this client is gone.
                with self.server.sessions_lock:
                    sess = self.server.sessions.get(sid)
                    if sess and sess["gen"].get("id") == gen_id:
                        sess["gen"]["reply"] = reply
                        sess["gen"]["thinking"] = thinking
                        if done_reason:
                            sess["gen"]["done_reason"] = done_reason
                        if eval_info:
                            for k in ("eval_count", "eval_duration",
                                      "prompt_eval_count",
                                      "prompt_eval_duration"):
                                if k in eval_info:
                                    sess["gen"][k] = eval_info[k]
            except Exception:
                pass
            if not client_gone:
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    # Client dropped (network, not Stop - Stop sets the
                    # cancel flag): keep draining Ollama so the full
                    # reply is still produced and saved, subject to
                    # the same stall watchdog above.
                    client_gone = True
            if saw_done:
                # Done chunk received (with the stats): do not wait
                # for Ollama to close the connection as well.
                break
        # Stop the reader thread / free the Ollama connection.
        try:
            sock = upstream.fp.raw._sock
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            upstream.close()
        except Exception:
            pass
        # Identify an incomplete reply: stalled, stream ended with
        # no done message, done_reason=length (context limit), or
        # thinking that ended with no final answer.
        prompt_eval = eval_info.get("prompt_eval_count") or 0
        eval_count = eval_info.get("eval_count") or 0
        usage = ""
        if prompt_eval or eval_count:
            usage = (" (prompt %d + generated %d = %d tokens, context %d)"
                     % (prompt_eval, eval_count,
                        prompt_eval + eval_count, num_ctx))
        note = ""
        incomplete = False
        if not cancelled:
            if stalled:
                incomplete = True
                note = ("Ollama stopped sending data for %d seconds - "
                        "the reply may be incomplete (thinking cut off "
                        "at the context limit can do this)%s. "
                        "Continue below to resume the chat, raise the "
                        "Context size, or start a New chat."
                        % (stall_seconds, usage))
            elif stream_error or not saw_done:
                incomplete = True
                note = ("Ollama stream ended without a done message - "
                        "the reply may be incomplete (thinking cut off "
                        "at the context limit can do this)%s. "
                        "Continue below to resume the chat."
                        % usage)
            elif done_reason == "length":
                incomplete = True
                note = ("Reply stopped at the length/context limit "
                        "(done_reason=length)%s. The thinking/answer "
                        "may be cut off. Continue below, raise the "
                        "Context size, or start a New chat if the "
                        "context is full." % usage)
            elif unterminated or (thinking and not reply.strip()):
                incomplete = True
                note = ("Thinking ended without a final answer%s - it "
                        "may have hit the context limit. Continue "
                        "below to ask for the final answer directly."
                        % usage)
        if incomplete and not client_gone and not saw_done:
            # Tell the waiting client the reply has ended, with the
            # reason and whatever stats are known, instead of
            # leaving it waiting for more data forever.
            try:
                final = {"message": {"role": "assistant", "content": "",
                                     "thinking": ""},
                         "done": True,
                         "done_reason": done_reason or (
                             "stalled" if stalled else "incomplete"),
                         "olchat_incomplete": True,
                         "olchat_note": note,
                         "eval_count": eval_count,
                         "eval_duration": eval_info.get("eval_duration", 0),
                         "prompt_eval_count": prompt_eval,
                         "prompt_eval_duration":
                             eval_info.get("prompt_eval_duration", 0)}
                self.wfile.write((json.dumps(final) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                client_gone = True
        # Finalise this generation. If this session was cleared
        # while it ran, drop the reply instead of appending it to
        # the empty session, and reset the generation state.
        with self.server.sessions_lock:
            sess = self.server.sessions.get(sid)
            cleared = bool(sess and sess["gen"].get("cleared"))
            still_mine = bool(sess and sess["gen"].get("id") == gen_id)
        if not still_mine or cleared:
            with self.server.sessions_lock:
                sess = self.server.sessions.get(sid)
                if sess and sess["gen"].get("id") == gen_id:
                    sess["gen"] = _new_gen()
            return
        # Save the reply - full if the client stayed or if it dropped
        # and we drained Ollama to the end, partial if Stop cancelled
        # it or it stalled / hit the context limit. Thinking is saved
        # with it for review, but is not sent back to Ollama later.
        if reply or thinking:
            self._session_append_assistant(
                sid, reply, thinking=thinking,
                incomplete=incomplete or cancelled,
                done_reason=done_reason)
        with self.server.sessions_lock:
            sess = self.server.sessions.get(sid)
            if sess and sess["gen"].get("id") == gen_id:
                if cancelled:
                    status = "stopped"
                elif incomplete and not saw_done:
                    status = "incomplete"
                else:
                    status = "done"
                sess["gen"]["status"] = status
                sess["gen"]["reply"] = reply
                sess["gen"]["thinking"] = thinking
                sess["gen"]["done_reason"] = done_reason
                sess["gen"]["incomplete"] = incomplete
                sess["gen"]["note"] = note
                for k in ("eval_count", "eval_duration", "prompt_eval_count",
                          "prompt_eval_duration"):
                    if k in eval_info:
                        sess["gen"][k] = eval_info[k]

    def handle_stop_model(self):
        """Unload a model from Ollama memory right now (keep_alive 0)."""
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        model = data.get("model")
        if not model:
            return self.send_json({"error": "no model given"}, 400)
        payload = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request(
            self.server.ollama + "/api/generate", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                r.read()
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read() or b"{}").get("error", e.reason)
            except Exception:
                detail = e.reason
            return self.send_json({"error": "Ollama: %s" % detail}, e.code)
        except Exception as e:
            return self.send_json({"error": "cannot reach Ollama: %s" % e}, 502)
        # Confirm it is really gone from the loaded list.
        still_loaded = False
        try:
            with urllib.request.urlopen(self.server.ollama + "/api/ps",
                                        timeout=10) as r:
                for m in json.loads(r.read()).get("models", []):
                    if m.get("name") == model:
                        still_loaded = True
        except Exception:
            pass
        self.send_json({"ok": True, "model": model,
                        "still_loaded": still_loaded})

    # -- uploads -------------------------------------------------------
    def handle_upload(self):
        ctype = self.headers.get("Content-Type", "")
        m = re.search(r"multipart/form-data;\s*boundary=(.+)", ctype)
        if not m:
            return self.send_json({"error": "expected multipart/form-data"}, 400)
        boundary = m.group(1).strip().strip('"').encode()
        body = self.read_body()
        if len(body) > MAX_MEDIA_UPLOAD_BYTES * MAX_ATTACHMENTS:
            return self.send_json({"error": "upload too large"}, 413)

        saved = []
        for part in body.split(b"--" + boundary):
            part = part.strip(b"\r\n")
            if not part or part == b"--":
                continue
            head, sep, content = part.partition(b"\r\n\r\n")
            if not sep:
                continue
            dm = re.search(rb'Content-Disposition: form-data;[^;]*; filename="([^"]*)"',
                           head)
            if not dm:
                continue
            orig = dm.group(1).decode("utf-8", "replace")
            if not orig:
                continue
            # Video / audio files are usually much bigger than text
            # files, so they get the higher per-file limit.
            limit = (MAX_MEDIA_UPLOAD_BYTES
                     if file_kind(orig) in ("video", "audio")
                     else MAX_UPLOAD_BYTES)
            if len(content) > limit:
                return self.send_json(
                    {"error": "%s is over the %d MB limit"
                     % (orig, limit // (1024 * 1024))}, 413)
            stored = "%d_%s_%s" % (int(time.time()), secrets.token_hex(4),
                                   safe_filename(orig))
            path = os.path.join(self.server.upload_dir, stored)
            try:
                with open(path, "wb") as f:
                    f.write(content)
            except OSError as e:
                return self.send_json({"error": "cannot save upload: %s" % e}, 500)
            kind = file_kind(stored)
            saved.append({"name": orig, "stored": stored, "kind": kind,
                          "size": len(content), "url": "/uploads/" + stored})
        if not saved:
            return self.send_json({"error": "no file received"}, 400)
        self.send_json({"files": saved[:MAX_ATTACHMENTS]})

    # -- server files --------------------------------------------------
    def display_name(self, stored):
        # stored names are "<ts>_<hex>_<original>"; show the original part.
        parts = stored.split("_", 2)
        return parts[2] if len(parts) == 3 else stored

    def list_files(self):
        try:
            names = os.listdir(self.server.upload_dir)
        except OSError:
            names = []
        files = []
        for stored in sorted(
                names,
                key=lambda n: os.path.getmtime(os.path.join(self.server.upload_dir, n)),
                reverse=True):
            path = os.path.join(self.server.upload_dir, stored)
            if not os.path.isfile(path):
                continue
            files.append({"name": self.display_name(stored), "stored": stored,
                          "size": os.path.getsize(path),
                          "mtime": int(os.path.getmtime(path)),
                          "kind": file_kind(stored),
                          "url": "/uploads/" + stored})
        self.send_json({"files": files})

    def handle_save(self):
        """Save text (an XML block from a reply) as a file for download."""
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        content = data.get("content", "")
        if not isinstance(content, str) or not content.strip():
            return self.send_json({"error": "no content to save"}, 400)
        if len(content.encode()) > 5 * 1024 * 1024:
            return self.send_json({"error": "content too large (5 MB max)"}, 413)
        ext = (data.get("ext") or "xml").lower()
        if not re.fullmatch(r"[a-z0-9]{1,10}", ext):
            return self.send_json({"error": "bad file extension"}, 400)
        name = data.get("name") or "response-%s.%s" % (
            time.strftime("%Y%m%d-%H%M%S"), ext)
        if not name.lower().endswith("." + ext):
            name += "." + ext
        stored = "%d_%s_%s" % (int(time.time()), secrets.token_hex(4),
                               safe_filename(name))
        path = os.path.join(self.server.upload_dir, stored)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError as e:
            return self.send_json({"error": "cannot save file: %s" % e}, 500)
        self.send_json({"name": self.display_name(stored), "stored": stored,
                        "size": len(content.encode()), "url": "/uploads/" + stored})

    def handle_delete(self):
        try:
            data = json.loads(self.read_body() or b"{}")
        except json.JSONDecodeError:
            return self.send_json({"error": "bad JSON body"}, 400)
        stored = safe_filename(data.get("stored", ""))
        path = os.path.join(self.server.upload_dir, stored)
        if not stored or not os.path.isfile(path):
            return self.send_json({"error": "file not found"}, 404)
        try:
            os.remove(path)
        except OSError as e:
            return self.send_json({"error": "cannot delete file: %s" % e}, 500)
        self.send_json({"ok": True, "stored": stored})

    def serve_upload(self, name):
        name = safe_filename(name)
        path = os.path.join(self.server.upload_dir, name)
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        mime, _ = mimetypes.guess_type(path)
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            return self.send_json({"error": "cannot read file"}, 500)
        ctype = mime or "application/octet-stream"
        if ctype.startswith("text/"):
            # Tell the browser the file is UTF-8, or it guesses (usually
            # Windows-1252) and shows Chinese/emoji/etc. as mojibake.
            # Only when the bytes really are UTF-8; otherwise leave the
            # charset off and let the browser guess as before.
            try:
                body.decode("utf-8")
                ctype += "; charset=utf-8"
            except UnicodeDecodeError:
                pass
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="Olchat - minimal web UI for Ollama")
    ap.add_argument("--host", default=DEFAULT_HOST, help="bind address (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="port (default 8080)")
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA),
                    help="Ollama base URL (default http://localhost:11434)")
    ap.add_argument("--uploads", default=None, help="upload directory (default ./uploads)")
    args = ap.parse_args()

    upload_dir = args.uploads or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    server = Server((args.host, args.port), Handler)
    server.ollama = args.ollama.rstrip("/")
    server.upload_dir = upload_dir
    # Chat sessions held in server memory (128 MB cap in total, see
    # SESSION_MAX_BYTES), one per browser tab, keyed by session_id.
    # Each session carries its own generation state, so a reconnecting
    # tab can resume its reply without touching another tab's chat.
    server.sessions = {}
    server.sessions_lock = threading.RLock()
    # Stall watchdog (see STREAM_STALL_SECONDS); env override mainly
    # so the timeout can be tuned / tested without editing the file.
    try:
        server.stall_seconds = max(
            5, int(os.environ.get("OLCHAT_STALL_SECONDS",
                                  STREAM_STALL_SECONDS)))
    except ValueError:
        server.stall_seconds = STREAM_STALL_SECONDS
    try:
        server.first_chunk_timeout = max(
            10, int(os.environ.get("OLCHAT_FIRST_CHUNK_TIMEOUT",
                                   FIRST_CHUNK_TIMEOUT)))
    except ValueError:
        server.first_chunk_timeout = FIRST_CHUNK_TIMEOUT
    print("Olchat running at http://%s:%d" % (
        "localhost" if args.host == "0.0.0.0" else args.host, args.port))
    print("Ollama: %s   uploads: %s" % (server.ollama, upload_dir))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
