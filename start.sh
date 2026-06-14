#!/bin/bash
# ============================================================
# RAG-LLM 一键启动脚本
# 双击即可运行，自动构建索引并打开浏览器
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="/home/spark/comfyui-env/bin/python3"
PORT=8507

# GPU 支持
export LD_LIBRARY_PATH="/home/spark/.unsloth/llama.cpp/build/bin:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda"

# 模型离线模式（模型已缓存，避免联网验证失败）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "╔══════════════════════════════════════════════╗"
echo "║       RAG-LLM 建筑工程规范知识问答          ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# 检查 Python 环境
if [ ! -f "$PYTHON" ]; then
    echo "❌ Python 环境不存在: $PYTHON"
    exit 1
fi

# 检查 model-config.json
if [ ! -f "$SCRIPT_DIR/model-config.json" ]; then
    echo "❌ 配置文件不存在: model-config.json"
    exit 1
fi

# 检查端口是否被占用
if lsof -i :$PORT >/dev/null 2>&1; then
    echo "⚠️  端口 $PORT 已被占用，正在关闭旧进程..."
    kill $(lsof -t -i :$PORT) 2>/dev/null
    sleep 2
fi

echo "🚀 启动服务..."
echo "   端口: $PORT"
echo "   Python: $PYTHON"
echo ""

# 启动服务器
cd "$SCRIPT_DIR/app"
$PYTHON server.py &

SERVER_PID=$!

# 等待服务就绪
echo "⏳ 等待索引构建（首次启动需要约 1 分钟）..."
for i in $(seq 1 120); do
    if curl -s "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1; then
        echo "✅ 服务已就绪！"
        break
    fi
    sleep 2
done

# 打开浏览器
URL="http://127.0.0.1:$PORT"
echo ""
echo "🌐 正在打开浏览器: $URL"
xdg-open "$URL" 2>/dev/null || sensible-browser "$URL" 2>/dev/null &

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  服务运行中... PID: $SERVER_PID"
echo "  浏览器: $URL"
echo "  按 Ctrl+C 停止"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

wait $SERVER_PID
