---
title: 好友蒸馏 Bot
emoji: 💬
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 好友蒸馏 Bot (v0.1 MVP)

对应《好友蒸馏Bot_最终PRD》与《好友蒸馏Bot_技术方案_v0.1》的手机浏览器可访问 Web 应用实现，已预置 Hugging Face Spaces（Docker）部署配置。

## Hugging Face Spaces 环境变量（在 Settings -> Secrets 中配置）

- `OPENAI_API_KEY`：大模型 API Key（如 DeepSeek 或硅基流动免费 Key）
- `OPENAI_BASE_URL`：接口地址（例如 DeepSeek 填 `https://api.deepseek.com/v1`，硅基流动填 `https://api.siliconflow.cn/v1`）
- `OPENAI_MODEL`：模型名（例如 `deepseek-chat` 或 `Qwen/Qwen2.5-7B-Instruct`）

*(若暂不填 API Key，应用也会正常启动并使用内置离线规则引擎，方便先体验完整页面与上传流程。)*

## 本地运行与测试

```bash
pip install -r requirements.txt rapidocr-onnxruntime
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
python3 -m unittest discover -s tests -v
```
