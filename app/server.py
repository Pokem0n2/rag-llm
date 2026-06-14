#!/usr/bin/env python3
"""
RAG-LLM Server — FastAPI 后端
=============================
提供:
  - SSE 流式问答 (/api/chat)
  - 文件上传 (/api/upload)
  - 文档管理 (/api/documents)
  - 索引重建 (/api/rebuild)
"""

import os, sys, json, time, asyncio, shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import httpx
import uvicorn

# 路径设置
BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets-lib"
CONFIG_PATH = BASE_DIR / "model-config.json"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_engine import RAGEngine

app = FastAPI(title="RAG-LLM")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# ============================================================
# 全局 RAG 引擎
# ============================================================
rag = RAGEngine(str(DATASETS_DIR), progress_callback=lambda m: None)


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {"model": "", "api_key": "", "base_url": ""}


@app.on_event("startup")
async def startup_event():
    """启动时构建索引"""
    print("=" * 60)
    print("  RAG-LLM 启动中...")
    print("=" * 60)
    rag.progress_callback = lambda m: print(f"  {m}")
    rag.build_index()
    print("=" * 60)
    print("  ✅ 系统就绪")
    print("=" * 60)


# ============================================================
# API 路由
# ============================================================

class ChatRequest(BaseModel):
    question: str


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """流式问答：SSE 推送检索进度 + LLM 回答"""
    config = load_config()
    if not config.get("api_key"):
        raise HTTPException(400, "model-config.json 中未配置 api_key")

    async def event_stream():
        # Phase 1: 检索
        t_start = time.time()
        yield f"data: {json.dumps({'type': 'status', 'message': '🔍 正在检索知识库...'})}\n\n"
        await asyncio.sleep(0.01)

        results, retrieve_time = rag.search(req.question, top_k=5)

        # 发送检索结果
        sources = [{"source": r["source"], "score": round(r["score"], 4),
                     "preview": r["text"][:120].replace("\n", " ")} for r in results]
        yield f"data: {json.dumps({'type': 'retrieval', 'sources': sources, 'time': round(retrieve_time, 2)})}\n\n"
        await asyncio.sleep(0.01)

        if not results:
            yield f"data: {json.dumps({'type': 'answer', 'content': '知识库中未找到相关内容。'})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'total_time': round(time.time() - t_start, 2)})}\n\n"
            return

        # Phase 2: 构建 prompt
        context = ""
        for i, r in enumerate(results):
            context += f"\n\n【参考条文 {i+1} - {r['source']}】\n{r['text']}"

        prompt = f"""你是一个建筑工程质量检验专家。请根据以下规范条文资料，准确回答问题。

要求：
1. 必须明确引用标准号和条文号
2. 如果资料中有具体数值，必须引用
3. 只使用参考资料中的信息，不要编造
4. 如果资料中没有相关信息，请明确说明"现有资料中未收录相关条文"
5. 如果使用LaTeX公式，请用 $...$ 或 $$...$$ 格式

参考资料：
{context}

问题：{req.question}

回答："""

        # Phase 3: 调用 LLM (流式)
        yield f"data: {json.dumps({'type': 'status', 'message': '🤖 正在生成回答...'})}\n\n"
        await asyncio.sleep(0.01)

        full_answer = ""
        in_think_block = False
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                async with client.stream(
                    "POST",
                    config["base_url"],
                    json={
                        "model": config["model"],
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                        "max_tokens": 4096,
                        "stream": True,
                    },
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {config['api_key']}",
                    },
                ) as resp:
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                                delta = chunk.get("choices", [{}])[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    # 过滤 MiniMax <think>...</think> 思考过程
                                    if in_think_block:
                                        if "</think>" in content:
                                            in_think_block = False
                                            content = content.split("</think>", 1)[1]
                                        else:
                                            continue
                                    elif "<think>" in content:
                                        if "</think>" in content:
                                            content = content.split("<think>", 1)[1]
                                            content = content.split("</think>", 1)[1]
                                        else:
                                            in_think_block = True
                                            continue
                                    if content.strip():
                                        full_answer += content
                                    yield f"data: {json.dumps({'type': 'chunk', 'content': content})}\n\n"
                                    await asyncio.sleep(0.001)
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            # 非流式 fallback
            try:
                async with httpx.AsyncClient(timeout=300.0) as client:
                    resp = await client.post(
                        config["base_url"],
                        json={
                            "model": config["model"],
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.3,
                            "max_tokens": 4096,
                        },
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {config['api_key']}",
                        },
                    )
                    data = resp.json()
                    full_answer = data["choices"][0]["message"]["content"]
                    # 过滤 <think> 思考过程
                    import re as _re
                    full_answer = _re.sub(r'<think>.*?</think>\s*', '', full_answer, flags=_re.DOTALL)

                    # 模拟流式输出
                    chunk_size = 20
                    for i in range(0, len(full_answer), chunk_size):
                        chunk = full_answer[i:i+chunk_size]
                        yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"
                        await asyncio.sleep(0.02)
            except Exception as e2:
                yield f"data: {json.dumps({'type': 'error', 'message': f'API调用失败: {str(e2)}'})}\n\n"

        total_time = time.time() - t_start
        yield f"data: {json.dumps({'type': 'answer_done', 'full_content': full_answer})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'total_time': round(total_time, 2)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    """上传文件到 datasets-lib"""
    saved = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in (".txt", ".md", ".csv", ".markdown"):
            continue
        dest = DATASETS_DIR / f.filename
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(f.filename)

    if saved:
        # 文件变更后全量重建索引 + 保存缓存
        rag.rebuild_index()

    return {"saved": saved, "total_files": len(list(DATASETS_DIR.glob("*"))), "chunks": len(rag.all_chunks)}


@app.get("/api/documents")
async def list_documents():
    """列出 datasets-lib 中的所有文件"""
    files = []
    supported = (".txt", ".md", ".csv", ".markdown")
    for f in sorted(DATASETS_DIR.iterdir()):
        if f.is_file() and f.suffix.lower() in supported:
            stat = f.stat()
            files.append({
                "name": f.name,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
            })
    return {"files": files, "total": len(files)}


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """删除 datasets-lib 中的文件"""
    filepath = DATASETS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "文件不存在")

    # 安全检查：确保路径在 datasets-lib 内
    if not filepath.resolve().parent == DATASETS_DIR.resolve():
        raise HTTPException(400, "非法路径")

    filepath.unlink()

    # 文件变更后全量重建索引 + 保存缓存
    rag.rebuild_index()

    return {"deleted": filename, "remaining": len(list(DATASETS_DIR.glob("*"))), "chunks": len(rag.all_chunks)}


@app.get("/api/status")
async def status():
    """系统状态"""
    config = load_config()
    return {
        "ready": rag.is_ready(),
        "chunks": len(rag.all_chunks),
        "files": len(list(DATASETS_DIR.glob("*"))),
        "model": config.get("model", ""),
    }


@app.get("/api/config")
async def get_config():
    """获取当前配置（隐藏 key 中间部分）"""
    config = load_config()
    key = config.get("api_key", "")
    masked_key = key[:8] + "***" + key[-4:] if len(key) > 12 else "***"
    return {
        "model": config.get("model", ""),
        "base_url": config.get("base_url", ""),
        "api_key_masked": masked_key,
    }


# ============================================================
# 前端页面
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = TEMPLATES_DIR / "index.html"
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8507)
