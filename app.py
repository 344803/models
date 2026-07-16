"""
FastAPI 后端 + 前端一体化。

前端页面直接内嵌在这个文件里（HTML字符串），不需要单独的前端文件。
启动方式：
    uvicorn app:app --reload --port 8000
然后浏览器打开：http://127.0.0.1:8000
"""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uuid

from agent_core import run_agent, get_session, clear_session
from config import ZHIPUAI_API_KEY

app = FastAPI(title="辐射源定位智能Agent问答系统")

# 允许跨域（开发阶段用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 数据模型 ──

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


class StepInfo(BaseModel):
    tool: str
    input: str
    output: str


class ChatResponse(BaseModel):
    answer: str
    steps: List[StepInfo]  # Agent调用了哪些工具
    session_id: str


# ── API 接口 ──

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    主对话接口。
    输入用户问题，返回Agent的回答和中间步骤（调用了哪些工具）。
    """
    if not ZHIPUAI_API_KEY:
        return ChatResponse(
            answer="错误：未配置 ZHIPUAI_API_KEY，请检查 .env 文件。",
            steps=[],
            session_id=req.session_id,
        )

    try:
        result = run_agent(
            user_input=req.message,
            session_id=req.session_id,
        )

        steps = [
            StepInfo(
                tool=s["tool"],
                input=s["input"],
                output=s["output"],
            )
            for s in result.get("steps", [])
        ]

        return ChatResponse(
            answer=result.get("answer", "未获得回答"),
            steps=steps,
            session_id=req.session_id,
        )
    except Exception as e:
        return ChatResponse(
            answer=f"处理失败：{str(e)}",
            steps=[],
            session_id=req.session_id,
        )


@app.post("/clear/{session_id}")
async def clear_history(session_id: str):
    """清空指定session的对话历史。"""
    clear_session(session_id)
    return {"status": "ok", "message": "对话历史已清空"}


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── 前端页面（内嵌HTML）──

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>辐射源定位智能Agent</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #f0f2f5;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }

  /* 顶部标题栏 */
  .header {
    background: #1a1a2e;
    color: white;
    padding: 16px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
  }
  .header h1 { font-size: 18px; font-weight: 600; }
  .header .subtitle { font-size: 12px; color: #aaa; margin-top: 2px; }
  .clear-btn {
    background: #e74c3c;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
  }
  .clear-btn:hover { background: #c0392b; }

  /* 主体区域：左侧对话 + 右侧思考过程 */
  .main {
    display: flex;
    flex: 1;
    overflow: hidden;
    gap: 0;
  }

  /* 左侧：对话区 */
  .chat-panel {
    flex: 1;
    display: flex;
    flex-direction: column;
    border-right: 1px solid #ddd;
  }

  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  /* 消息气泡 */
  .message {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    max-width: 85%;
  }
  .message.user { align-self: flex-end; flex-direction: row-reverse; }
  .message.assistant { align-self: flex-start; }

  .avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
  }
  .message.user .avatar { background: #3498db; }
  .message.assistant .avatar { background: #1a1a2e; }

  .bubble {
    padding: 12px 16px;
    border-radius: 12px;
    line-height: 1.6;
    font-size: 14px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .message.user .bubble {
    background: #3498db;
    color: white;
    border-bottom-right-radius: 4px;
  }
  .message.assistant .bubble {
    background: white;
    color: #333;
    border-bottom-left-radius: 4px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.1);
  }

  /* 加载动画 */
  .loading {
    display: flex;
    gap: 4px;
    padding: 12px 16px;
    background: white;
    border-radius: 12px;
    border-bottom-left-radius: 4px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.1);
  }
  .dot {
    width: 8px; height: 8px;
    background: #999;
    border-radius: 50%;
    animation: bounce 1.4s infinite ease-in-out;
  }
  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce {
    0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
    40% { transform: scale(1); opacity: 1; }
  }

  /* 输入区 */
  .input-area {
    padding: 16px;
    background: white;
    border-top: 1px solid #eee;
    display: flex;
    gap: 10px;
  }
  .input-area textarea {
    flex: 1;
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 14px;
    resize: none;
    outline: none;
    font-family: inherit;
    line-height: 1.5;
    max-height: 120px;
  }
  .input-area textarea:focus { border-color: #3498db; }
  .send-btn {
    background: #1a1a2e;
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 14px;
    align-self: flex-end;
    white-space: nowrap;
  }
  .send-btn:hover { background: #16213e; }
  .send-btn:disabled { background: #aaa; cursor: not-allowed; }

  /* 右侧：Agent思考过程 */
  .think-panel {
    width: 340px;
    display: flex;
    flex-direction: column;
    background: #fafafa;
  }
  .think-header {
    padding: 14px 16px;
    font-size: 13px;
    font-weight: 600;
    color: #555;
    border-bottom: 1px solid #eee;
    background: white;
  }
  .think-content {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  /* 工具调用卡片 */
  .tool-card {
    background: white;
    border-radius: 8px;
    border: 1px solid #eee;
    overflow: hidden;
    font-size: 12px;
  }
  .tool-header {
    padding: 8px 12px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .tool-header.kb    { background: #e8f4f8; color: #2980b9; }
  .tool-header.web   { background: #e8f8e8; color: #27ae60; }
  .tool-header.calc  { background: #fff8e8; color: #e67e22; }
  .tool-header.other { background: #f0f0f0; color: #555; }

  .tool-body { padding: 8px 12px; color: #555; }
  .tool-label { font-weight: 600; color: #888; font-size: 11px; margin-bottom: 2px; }
  .tool-text {
    background: #f5f5f5;
    border-radius: 4px;
    padding: 6px 8px;
    margin-bottom: 6px;
    word-break: break-word;
    line-height: 1.4;
    max-height: 80px;
    overflow-y: auto;
  }

  .think-placeholder {
    color: #bbb;
    font-size: 13px;
    text-align: center;
    margin-top: 40px;
  }

  /* 欢迎消息 */
  .welcome {
    text-align: center;
    padding: 40px 20px;
    color: #999;
  }
  .welcome h2 { font-size: 20px; color: #333; margin-bottom: 8px; }
  .welcome p  { font-size: 13px; line-height: 1.6; }

  /* 示例问题 */
  .examples {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 20px;
  }
  .example-btn {
    background: white;
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    color: #555;
    cursor: pointer;
    text-align: left;
    transition: border-color 0.2s;
  }
  .example-btn:hover { border-color: #3498db; color: #3498db; }
</style>
</head>
<body>

<!-- 顶部标题栏 -->
<div class="header">
  <div>
    <h1>🔍 辐射源定位智能Agent</h1>
    <div class="subtitle">知识库检索 · 联网搜索 · CRLB计算 · 多轮对话</div>
  </div>
  <button class="clear-btn" onclick="clearHistory()">清空对话</button>
</div>

<!-- 主体 -->
<div class="main">

  <!-- 左侧：对话区 -->
  <div class="chat-panel">
    <div class="messages" id="messages">
      <div class="welcome">
        <h2>你好，我是辐射源定位智能Agent</h2>
        <p>我可以检索专业论文知识库、搜索最新研究、计算定位精度<br>试着问我一个问题吧</p>
        <div class="examples">
          <button class="example-btn" onclick="fillInput('辐射源定位有哪些主要方法？')">
            💡 辐射源定位有哪些主要方法？
          </button>
          <button class="example-btn" onclick="fillInput('信噪比10dB、带宽1MHz、基线10km时TDOA定位精度是多少？')">
            📐 信噪比10dB、带宽1MHz、基线10km时TDOA定位精度是多少？
          </button>
          <button class="example-btn" onclick="fillInput('深度学习在辐射源定位中有哪些最新应用？')">
            🔬 深度学习在辐射源定位中有哪些最新应用？
          </button>
          <button class="example-btn" onclick="fillInput('TDOA和AOA联合定位相比单一方法有什么优势？')">
            ⚡ TDOA和AOA联合定位相比单一方法有什么优势？
          </button>
        </div>
      </div>
    </div>

    <div class="input-area">
      <textarea
        id="inputBox"
        placeholder="输入你的问题，Shift+Enter换行，Enter发送..."
        rows="1"
        onkeydown="handleKey(event)"
        oninput="autoResize(this)"
      ></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMessage()">发送</button>
    </div>
  </div>

  <!-- 右侧：Agent思考过程 -->
  <div class="think-panel">
    <div class="think-header">⚡ Agent 思考过程</div>
    <div class="think-content" id="thinkContent">
      <div class="think-placeholder">发送问题后，这里会显示Agent调用了哪些工具</div>
    </div>
  </div>

</div>

<script>
// 当前session ID
const sessionId = 'session_' + Date.now();
let isLoading = false;

// 工具名映射
const TOOL_CONFIG = {
  'search_knowledge_base': { label: '📚 检索知识库', cls: 'kb' },
  'search_latest_papers':  { label: '🌐 联网搜索', cls: 'web' },
  'calculate_tdoa_crlb':   { label: '📐 CRLB计算', cls: 'calc' },
};

function fillInput(text) {
  document.getElementById('inputBox').value = text;
  document.getElementById('inputBox').focus();
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

function scrollToBottom() {
  const el = document.getElementById('messages');
  el.scrollTop = el.scrollHeight;
}

// 添加消息气泡
function addMessage(role, content) {
  const messages = document.getElementById('messages');

  // 移除欢迎页
  const welcome = messages.querySelector('.welcome');
  if (welcome) welcome.remove();

  const div = document.createElement('div');
  div.className = `message ${role}`;
  div.innerHTML = `
    <div class="avatar">${role === 'user' ? '👤' : '🤖'}</div>
    <div class="bubble">${escapeHtml(content)}</div>
  `;
  messages.appendChild(div);
  scrollToBottom();
  return div;
}

// 添加加载动画
function addLoading() {
  const messages = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = 'message assistant';
  div.id = 'loadingMsg';
  div.innerHTML = `
    <div class="avatar">🤖</div>
    <div class="loading">
      <div class="dot"></div>
      <div class="dot"></div>
      <div class="dot"></div>
    </div>
  `;
  messages.appendChild(div);
  scrollToBottom();
}

// 移除加载动画
function removeLoading() {
  const el = document.getElementById('loadingMsg');
  if (el) el.remove();
}

// 渲染思考过程（工具调用步骤）
function renderSteps(steps) {
  const container = document.getElementById('thinkContent');
  if (!steps || steps.length === 0) {
    container.innerHTML = '<div class="think-placeholder">本次回答未调用额外工具</div>';
    return;
  }

  container.innerHTML = '';
  steps.forEach((step, i) => {
    const config = TOOL_CONFIG[step.tool] || { label: '🔧 ' + step.tool, cls: 'other' };
    const card = document.createElement('div');
    card.className = 'tool-card';
    card.innerHTML = `
      <div class="tool-header ${config.cls}">${config.label}</div>
      <div class="tool-body">
        <div class="tool-label">输入</div>
        <div class="tool-text">${escapeHtml(
          typeof step.input === 'object' ? JSON.stringify(step.input) : String(step.input)
        )}</div>
        <div class="tool-label">返回结果</div>
        <div class="tool-text">${escapeHtml(step.output)}</div>
      </div>
    `;
    container.appendChild(card);
  });
}

// 发送消息
async function sendMessage() {
  if (isLoading) return;
  const inputBox = document.getElementById('inputBox');
  const msg = inputBox.value.trim();
  if (!msg) return;

  isLoading = true;
  document.getElementById('sendBtn').disabled = true;
  inputBox.value = '';
  inputBox.style.height = 'auto';

  // 显示用户消息
  addMessage('user', msg);

  // 显示加载动画
  addLoading();

  // 清空思考面板
  document.getElementById('thinkContent').innerHTML =
    '<div class="think-placeholder">Agent正在思考...</div>';

  try {
    const resp = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg, session_id: sessionId }),
    });
    const data = await resp.json();

    removeLoading();
    addMessage('assistant', data.answer);
    renderSteps(data.steps);
  } catch (e) {
    removeLoading();
    addMessage('assistant', '请求失败，请检查后端服务是否正常运行。');
  }

  isLoading = false;
  document.getElementById('sendBtn').disabled = false;
  inputBox.focus();
}

// 清空对话
async function clearHistory() {
  try {
    await fetch(`/clear/${sessionId}`, { method: 'POST' });
  } catch (e) {}

  const messages = document.getElementById('messages');
  messages.innerHTML = `
    <div class="welcome">
      <h2>对话已清空</h2>
      <p>重新开始一个新的对话吧</p>
      <div class="examples">
        <button class="example-btn" onclick="fillInput('辐射源定位有哪些主要方法？')">
          💡 辐射源定位有哪些主要方法？
        </button>
        <button class="example-btn" onclick="fillInput('信噪比10dB、带宽1MHz、基线10km时TDOA定位精度是多少？')">
          📐 信噪比10dB、带宽1MHz时TDOA定位精度是多少？
        </button>
      </div>
    </div>`;

  document.getElementById('thinkContent').innerHTML =
    '<div class="think-placeholder">发送问题后，这里会显示Agent调用了哪些工具</div>';
}

// HTML转义（防XSS）
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
    .replace(/\\n/g, '<br>');
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面。"""
    return HTML_PAGE