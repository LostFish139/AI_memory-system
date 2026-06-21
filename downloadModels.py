#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AI 记忆系统 - 模型下载与管理工具

用法:
  python downloadModels.py                          # 下载默认模型 (all-MiniLM-L6-v2)
  python downloadModels.py --model bge-small-zh-v1.5  # 下载指定模型
  python downloadModels.py --list                    # 查看可用模型列表
  python downloadModels.py --list-local              # 查看已下载的本地模型
  python downloadModels.py --remove all-MiniLM-L6-v2 # 删除本地模型
"""

import os
import sys
import shutil
import argparse

# 支持的模型列表，按语言和用途分类
AVAILABLE_MODELS = {
    # ============ 英文模型 ============
    "all-MiniLM-L6-v2": {
        "desc": "轻量英文模型，384维，速度快，内存小",
        "dim": 384,
        "lang": "en",
        "size": "~90MB",
        "source": "sentence-transformers",
        "recommended": "默认模型，适合英文为主的场景",
    },
    "all-MiniLM-L12-v2": {
        "desc": "中等英文模型，384维，精度比L6更高",
        "dim": 384,
        "lang": "en",
        "size": "~130MB",
        "source": "sentence-transformers",
        "recommended": "英文场景下追求更高精度",
    },
    "all-mpnet-base-v2": {
        "desc": "高质量英文模型，768维，精度最高",
        "dim": 768,
        "lang": "en",
        "size": "~420MB",
        "source": "sentence-transformers",
        "recommended": "英文场景下追求最佳效果，对速度不敏感",
    },

    # ============ 中文模型 ============
    "shibing624/text2vec-base-chinese": {
        "desc": "轻量中文模型，768维，适合中文语义",
        "dim": 768,
        "lang": "zh",
        "size": "~400MB",
        "source": "sentence-transformers",
        "recommended": "中文为主场景的入门选择",
    },
    "BAAI/bge-small-zh-v1.5": {
        "desc": "BGE中文小模型，512维，C-MTEB排名高",
        "dim": 512,
        "lang": "zh",
        "size": "~100MB",
        "source": "sentence-transformers",
        "recommended": "中文场景首选，精度高且轻量",
    },
    "BAAI/bge-base-zh-v1.5": {
        "desc": "BGE中文基础模型，768维，精度更高",
        "dim": 768,
        "lang": "zh",
        "size": "~400MB",
        "source": "sentence-transformers",
        "recommended": "中文场景追求最佳效果",
    },
    "BAAI/bge-large-zh-v1.5": {
        "desc": "BGE中文大模型，1024维，精度最高",
        "dim": 1024,
        "lang": "zh",
        "size": "~1.3GB",
        "source": "sentence-transformers",
        "recommended": "中文场景极致效果，需较多内存",
    },

    # ============ 中英双语模型 ============
    "BAAI/bge-m3": {
        "desc": "BGE多语言模型，1024维，支持100+语言",
        "dim": 1024,
        "lang": "multilingual",
        "size": "~2.2GB",
        "source": "sentence-transformers",
        "recommended": "中英混合场景首选，多语言支持",
    },
    "paraphrase-multilingual-MiniLM-L12-v2": {
        "desc": "多语言轻量模型，384维，支持50+语言",
        "dim": 384,
        "lang": "multilingual",
        "size": "~480MB",
        "source": "sentence-transformers",
        "recommended": "多语言场景的轻量选择",
    },
    "intfloat/multilingual-e5-small": {
        "desc": "E5多语言小模型，384维，跨语言检索强",
        "dim": 384,
        "lang": "multilingual",
        "size": "~470MB",
        "source": "sentence-transformers",
        "recommended": "跨语言检索场景",
    },
    "intfloat/multilingual-e5-base": {
        "desc": "E5多语言基础模型，768维，效果更好",
        "dim": 768,
        "lang": "multilingual",
        "size": "~1.1GB",
        "source": "sentence-transformers",
        "recommended": "跨语言检索追求更高精度",
    },
}

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def list_available():
    """列出所有可用模型"""
    print("\n" + "=" * 80)
    print("📦 可下载的嵌入模型")
    print("=" * 80)

    categories = {"en": "🇬🇧 英文模型", "zh": "🇨🇳 中文模型", "multilingual": "🌐 多语言模型"}
    for lang_key, lang_name in categories.items():
        print(f"\n{lang_name}")
        print("-" * 60)
        for name, info in AVAILABLE_MODELS.items():
            if info["lang"] != lang_key:
                continue
            tag = " ⭐默认" if name == "all-MiniLM-L6-v2" else ""
            print(f"  {name}{tag}")
            print(f"    {info['desc']}")
            print(f"    维度: {info['dim']} | 大小: {info['size']} | 推荐: {info['recommended']}")

    print(f"\n💡 用法: python downloadModels.py --model <模型名>")
    print(f"💡 示例: python downloadModels.py --model BAAI/bge-small-zh-v1.5")


def list_local():
    """列出已下载的本地模型"""
    print("\n" + "=" * 80)
    print("📂 已下载的本地模型")
    print("=" * 80)

    if not os.path.exists(MODELS_DIR):
        print("  (无)")
        return

    found = False
    for name in os.listdir(MODELS_DIR):
        model_path = os.path.join(MODELS_DIR, name)
        if not os.path.isdir(model_path):
            continue
        found = True
        # 尝试读取模型配置
        config_path = os.path.join(model_path, "config.json")
        dim = "?"
        if os.path.exists(config_path):
            try:
                import json
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    dim = cfg.get("hidden_size", "?")
            except Exception:
                pass

        # 计算目录大小
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(model_path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                total_size += os.path.getsize(fp)
        size_mb = total_size / (1024 * 1024)

        info = AVAILABLE_MODELS.get(name, {})
        desc = info.get("desc", "自定义模型")

        print(f"\n  {name}")
        print(f"    {desc}")
        print(f"    维度: {dim} | 大小: {size_mb:.1f}MB | 路径: {model_path}")

    if not found:
        print("  (无)")

    print(f"\n💡 切换模型: 修改 config.local.yaml 中 embedder.model 为 ./models/<模型名>")


def download_model(model_name: str, mirror: str = None, no_ssl: bool = False):
    """下载指定模型
    
    Args:
        model_name: 模型名称
        mirror: HuggingFace镜像站地址，如 https://hf-mirror.com
        no_ssl: 是否跳过SSL证书验证
    """
    if model_name not in AVAILABLE_MODELS:
        print(f"\n❌ 未知模型: {model_name}")
        print(f"   使用 --list 查看可用模型列表")
        sys.exit(1)

    info = AVAILABLE_MODELS[model_name]
    save_dir = os.path.join(MODELS_DIR, model_name.replace("/", "_"))

    if os.path.exists(save_dir):
        print(f"\n⚠️  模型已存在: {save_dir}")
        choice = input("   是否重新下载？(y/N): ").strip().lower()
        if choice != "y":
            print("   已跳过")
            return
        print("   删除旧模型...")
        shutil.rmtree(save_dir)

    print(f"\n📥 正在下载模型: {model_name}")
    print(f"   {info['desc']}")
    print(f"   维度: {info['dim']} | 大小: {info['size']}")
    print(f"   保存到: {save_dir}")

    # 设置镜像站
    if mirror:
        print(f"   🪞 使用镜像站: {mirror}")
        os.environ['HF_ENDPOINT'] = mirror
    elif 'HF_ENDPOINT' not in os.environ:
        # 默认尝试使用国内镜像站
        default_mirror = 'https://hf-mirror.com'
        print(f"   🪞 自动使用国内镜像站: {default_mirror}")
        os.environ['HF_ENDPOINT'] = default_mirror

    # 跳过SSL证书验证
    if no_ssl:
        print(f"   ⚠️  已跳过SSL证书验证")
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context

    print(f"   请耐心等待...\n")

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        model.save(save_dir)
        print(f"\n✅ 模型下载完成！已保存到 {save_dir}")
        print(f"\n📋 切换步骤:")
        print(f"   1. 编辑 config.local.yaml")
        print(f"   2. 将 embedder.model 改为: ./models/{os.path.basename(save_dir)}")
        print(f"   3. 将 embedder.dimension 改为: {info['dim']}")
        print(f"   4. 重启服务")
    except Exception as e:
        print(f"\n❌ 下载失败: {e}")
        print(f"\n💡 解决方案:")
        print(f"   1. 使用镜像站: python downloadModels.py --model {model_name} --mirror https://hf-mirror.com")
        print(f"   2. 跳过SSL验证: python downloadModels.py --model {model_name} --no-ssl")
        print(f"   3. 两者结合: python downloadModels.py --model {model_name} --mirror https://hf-mirror.com --no-ssl")
        print(f"   4. 手动下载: 浏览器访问 https://hf-mirror.com/{model_name} 下载所有文件到 {save_dir}")
        sys.exit(1)


def remove_model(model_name: str):
    """删除本地模型"""
    local_name = model_name.replace("/", "_")
    model_path = os.path.join(MODELS_DIR, local_name)

    if not os.path.exists(model_path):
        print(f"\n❌ 本地未找到模型: {model_name} (查找路径: {model_path})")
        sys.exit(1)

    print(f"\n⚠️  即将删除模型: {model_name}")
    print(f"   路径: {model_path}")

    # 计算大小
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(model_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    size_mb = total_size / (1024 * 1024)
    print(f"   释放空间: {size_mb:.1f}MB")

    choice = input("   确认删除？(y/N): ").strip().lower()
    if choice != "y":
        print("   已取消")
        return

    shutil.rmtree(model_path)
    print(f"\n✅ 模型已删除: {model_name}")


def main():
    parser = argparse.ArgumentParser(
        description="AI 记忆系统 - 模型下载与管理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python downloadModels.py --list              查看可用模型
  python downloadModels.py --list-local        查看已下载模型
  python downloadModels.py --model BAAI/bge-small-zh-v1.5   下载中文模型
  python downloadModels.py --remove all-MiniLM-L6-v2        删除模型
        """
    )
    parser.add_argument("--model", type=str, help="要下载的模型名称")
    parser.add_argument("--mirror", type=str, help="HuggingFace镜像站地址，如 https://hf-mirror.com")
    parser.add_argument("--no-ssl", action="store_true", help="跳过SSL证书验证（解决证书错误）")
    parser.add_argument("--list", action="store_true", help="列出所有可用模型")
    parser.add_argument("--list-local", action="store_true", help="列出已下载的本地模型")
    parser.add_argument("--remove", type=str, help="删除本地模型")

    args = parser.parse_args()

    if args.list:
        list_available()
    elif args.list_local:
        list_local()
    elif args.remove:
        remove_model(args.remove)
    elif args.model:
        download_model(args.model, mirror=args.mirror, no_ssl=args.no_ssl)
    else:
        # 无参数时下载默认模型
        print("📥 未指定模型，下载默认模型 all-MiniLM-L6-v2")
        download_model("all-MiniLM-L6-v2", mirror=args.mirror, no_ssl=args.no_ssl)


if __name__ == "__main__":
    main()
