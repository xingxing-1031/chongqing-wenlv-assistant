"""
一键启动脚本
使用：python run.py
"""
import sys
import subprocess
import os

def check_env():
    """检查环境"""
    print("=" * 50)
    print("🔍 环境检查")
    print("=" * 50)

    # 检查 venv 环境（不再强依赖 conda）
    in_venv = sys.prefix != sys.base_prefix
    if in_venv:
        print(f"✅ Python 虚拟环境: {sys.prefix}")
    else:
        print("⚠️  未激活虚拟环境，建议先运行: venv\\Scripts\\activate")
        return False

    # 检查 Ollama
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=5,
            shell=True
        )
        if "qwen3" in result.stdout:
            print("✅ Ollama 服务运行中，qwen3 模型可用")
        else:
            print("⚠️  Ollama 已安装但找不到 qwen3 模型")
            print("   请运行: ollama pull qwen3:4b")
            return False
    except Exception as e:
        print(f"❌ Ollama 检查失败: {e}")
        print("   请确保 Ollama 已安装并运行")
        return False

    # 检查知识库
    docs_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    if os.path.exists(docs_dir):
        files = [f for f in os.listdir(docs_dir) if f.endswith(('.md', '.txt'))]
        print(f"✅ 知识库文档: {len(files)} 个文件")
    else:
        print(f"⚠️  知识库目录不存在: {docs_dir}")

    return True


def main():
    print("\n🌟 重庆文旅智能助手 - 后端启动")
    print("=" * 50)

    if not check_env():
        print("\n❌ 环境检查未通过，请先解决上面的问题")
        sys.exit(1)

    print("\n🚀 启动 FastAPI 服务...")
    print("   访问地址: http://localhost:8000")
    print("   API 文档: http://localhost:8000/docs")
    print("   按 Ctrl+C 停止服务\n")

    # 启动服务
    try:
        import uvicorn
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
    except ImportError:
        print("❌ 缺少 uvicorn，请先安装: pip install uvicorn fastapi")
        sys.exit(1)


if __name__ == "__main__":
    main()
