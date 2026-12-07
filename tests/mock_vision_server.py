"""Test-only OpenAI-compatible HTTP fixture; never used by the application by default."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        messages = body.get("messages", [])
        has_image = any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]) for m in messages)
        REQUESTS.append({"has_image": has_image, "model": body.get("model"), "message_count": len(messages)})
        (ROOT / "logs" / "vision-mock-requests.json").write_text(json.dumps(REQUESTS, indent=2), encoding="utf-8")
        if has_image:
            content = json.dumps({"summary": "画面为绿色测试图形，未见可确认的动物。", "subject": "other", "topic": "environment",
                                  "observations": ["可见大面积绿色区域。"], "uncertainties": ["测试图不支持判断蜥蜴个体或健康。"],
                                  "search_query": "leopard gecko enclosure temperature hides"}, ensure_ascii=False)
        else:
            content = "### 画面里看到了什么\n这是一张用于验收的绿色测试图形，不能据此判断动物状态。\n\n### 结合已有记录\n程序已经读取当前测试档案的记录，图片不代表其中的真实事件。\n\n### 资料支持的解释\n联网来源是一般饲养参考，应核对适用条件。[N1]\n\n### 接下来一起确认\n请换成实际拍摄的清晰图片，并补充现场观察后再判断。"
        response = {"id": "test-completion", "object": "chat.completion", "created": 0, "model": body.get("model"),
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}
        data = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8524), Handler).serve_forever()
