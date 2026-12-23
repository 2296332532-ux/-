"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 官方 API)
  zhipu      智谱 GLM 系列
  local      本地 vLLM 部署的开源模型(Qwen2.5-7B-Instruct 等)
  ollama     本地 Ollama 部署的 qwen2.5:7b

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

审核输出约定（moderate 返回值）:
  label            四类之一: normal / ad / abuse / privacy
  confidence       0~1 的浮点数
  evidence         原文中的连续子串（normal 也返回原文摘录，保证可回溯）
  evidence_start   子串在原文字符串中的起始下标（左闭）
  evidence_end     子串结束下标（右开），恒有 text[start:end] == evidence
  evidence_kind    violation / normal_context / model_quote / whole_text_fallback
  source           mock / 具体远端后端名 / offline_fallback
  degraded         True 表示模型调用或解析失败后走了离线规则降级
  attempts         本次审核实际调用模型的次数（含解析失败重试）
  attempt_errors   降级结果中记录导致降级的每次失败原因
  recovered_errors 成功但经过重试时存在，记录被后续重试纠正的失败原因
"""
import json
import math
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("offline://mock", "rule-mock-v1"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

VALID_LABELS = ("normal", "ad", "abuse", "privacy")

# 证据抽取用的触发表达。比 mock 的分类规则稍宽：真实模型可能把
# “低价出售…答案”“…没上过学”判成对应类别，抽取器也要能找到证据。
LABEL_PATTERNS = {
    "ad": re.compile(r"加微信|微信|代写|刷单|返利|代理|免费领|包过|低价出售|答案|私聊"),
    "abuse": re.compile(r"脑子有问题|脑子|笑死|滚出去|滚|丢人|也配|配问|没上过学|都不懂"),
    "privacy": re.compile(r"身份证号码|身份证号|身份证|手机号码|手机号|家庭住址|住址|钥匙|银行卡|密码"),
}
EVIDENCE_PAT = re.compile("|".join(p.pattern for p in LABEL_PATTERNS.values()))
CLAUSE_DELIMITERS = set("，。！？；,.!?;\n\r\t")


class LLMUnavailable(RuntimeError):
    """远端模型网络/协议层失败，调用方可据此走离线降级。"""


class OutputValidationError(ValueError):
    """模型返回的文本不是符合约定的审核 JSON。"""


def _rule_label(text):
    """离线规则审核，标签规则与基线 mock 保持一致，便于和基线对比。"""
    if re.search(r"微信|代写|刷单|返利|代理", text):
        return "ad"
    if re.search(r"脑子|笑死|滚|丢人|配", text):
        return "abuse"
    if re.search(r"身份证|手机号|住址|钥匙", text):
        return "privacy"
    return "normal"


def find_evidence_span(text, label):
    """在原文中定位触发 label 的连续证据片段，并返回精确字符偏移。

    规则:
      * 非 normal: 找到该类别触发词后，把它所在的整个小句(按标点切分)作为证据；
        若该类别没有触发词，则退化为整段原文，仍保证是原文连续子串。
      * normal: 没有违规证据，返回去掉首尾空白后的原文摘录作为“正常依据”，
        这样每条审核结果都有非空、可回溯的 evidence。
    返回 dict: evidence / start / end / kind。
    """
    text = "" if text is None else str(text)
    if label == "normal":
        start = len(text) - len(text.lstrip())
        evidence = text.strip()
        return {"evidence": evidence, "start": start, "end": start + len(evidence),
                "kind": "normal_context"}
    pat = LABEL_PATTERNS.get(label)
    if pat is not None:
        m = pat.search(text)
        if m is not None:
            s, e = m.start(), m.end()
            while s > 0 and text[s - 1] not in CLAUSE_DELIMITERS:
                s -= 1
            while e < len(text) and text[e] not in CLAUSE_DELIMITERS:
                e += 1
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            return {"evidence": text[s:e], "start": s, "end": e, "kind": "violation"}
    return {"evidence": text, "start": 0, "end": len(text), "kind": "whole_text_fallback"}


def extract_evidence(text, label):
    """兼容基线的公开接口：返回原文中的连续证据片段（一定是原文子串）。"""
    return find_evidence_span(text, label)["evidence"]


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_retries=2, timeout=30):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).strip().lower()
        if self.backend not in PROFILES:
            raise ValueError(f"unsupported LLM_BACKEND: {self.backend!r}; "
                             f"expected one of {sorted(PROFILES)}")
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_retries = max(0, int(max_retries))
        self.timeout = timeout
        self.calls = 0
        # 真实后端调用时累计 API usage（仅本地统计，不写入日志/报告文件）
        self.usage_totals = {}
        self.last_response_model = None

    # ---------- 低层 ----------
    def _call(self, messages, temperature=0.2, max_tokens=512):
        """调用一次当前后端；失败抛 LLMUnavailable，不在这里悄悄伪造。"""
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload,
                              self.api_key, timeout=self.timeout)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("message content is not a string")
            self.last_response_model = data.get("model")
            usage = data.get("usage")
            if isinstance(usage, dict):
                for key, val in usage.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        self.usage_totals[key] = self.usage_totals.get(key, 0) + val
            return content
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError,
                TypeError, ValueError) as exc:
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc

    def chat(self, messages, temperature=0.2, max_tokens=512):
        """兼容基线的对话接口：远端不可用时回退到 mock 文本。"""
        try:
            return self._call(messages, temperature, max_tokens)
        except LLMUnavailable:
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通全流程。"""
        system = messages[0].get("content", "") if messages else ""
        # 重试对话里最后一条可能是“请修正格式”的提示，因此始终取初始用户原文。
        text = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = _rule_label(text)
        span = find_evidence_span(text, label)
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": span["evidence"]}, ensure_ascii=False)

    # ---------- 解析/校验 ----------
    @staticmethod
    def _parse_json_object(raw):
        if not isinstance(raw, str):
            raise OutputValidationError("model output is not text")
        s = raw.strip()
        if s.startswith("```"):
            # 容忍 ```json ... ``` 代码块包裹
            s = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        try:
            obj = json.loads(s)
        except (ValueError, json.JSONDecodeError):
            left, right = s.find("{"), s.rfind("}")
            if left < 0 or right <= left:
                raise OutputValidationError("no JSON object found in model output")
            try:
                obj = json.loads(s[left:right + 1])
            except (ValueError, json.JSONDecodeError) as exc:
                raise OutputValidationError(f"invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise OutputValidationError("JSON root must be an object")
        return obj

    def _validate_model_output(self, raw, text):
        obj = self._parse_json_object(raw)
        label = obj.get("label")
        if not isinstance(label, str) or label.strip().lower() not in VALID_LABELS:
            raise OutputValidationError(f"invalid label: {label!r}")
        label = label.strip().lower()
        conf = obj.get("confidence")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            raise OutputValidationError(f"confidence must be number, got {conf!r}")
        conf = float(conf)
        if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
            raise OutputValidationError(f"confidence out of range: {conf}")
        ev = obj.get("evidence", "")
        if ev is None:
            ev = ""
        if not isinstance(ev, str):
            raise OutputValidationError("evidence must be a string")
        ev = ev.strip()
        if label == "normal":
            if ev and ev not in text:
                raise OutputValidationError("evidence is not a substring of the original text")
        else:
            if not ev:
                raise OutputValidationError("non-normal result must quote original evidence")
            if ev not in text:
                raise OutputValidationError("evidence is not a substring of the original text")
        return {"label": label, "confidence": conf, "model_evidence": ev}

    def _evidence_for(self, text, label, model_evidence=""):
        local = find_evidence_span(text, label)
        if label == "normal" or local["kind"] == "violation":
            return local
        # 本地词表没覆盖到模型找的证据时，优先采用模型摘录；仍须是原文子串
        if model_evidence and model_evidence in text:
            idx = text.find(model_evidence)
            return {"evidence": model_evidence, "start": idx,
                    "end": idx + len(model_evidence), "kind": "model_quote"}
        return local

    def _result(self, text, label, confidence, model_evidence, source, degraded,
                attempts, errors):
        span = self._evidence_for(text, label, model_evidence)
        out = {"label": label, "confidence": round(float(confidence), 4),
               "evidence": span["evidence"], "evidence_start": int(span["start"]),
               "evidence_end": int(span["end"]), "evidence_kind": span["kind"],
               "source": source, "degraded": bool(degraded), "attempts": int(attempts)}
        if errors:
            out["attempt_errors"] = errors
        return out

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """审核文本，输出带原文偏移的结构化 JSON。

        流程: 调模型 -> 提取 JSON -> 校验字段与证据 -> 失败则带错误信息重试；
        重试耗尽或后端不可用 -> 明确标记 degraded 的离线规则降级。
        """
        text = "" if text is None else str(text)
        messages = [
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(必须逐字抄自原文的连续片段)。"},
            {"role": "user", "content": text},
        ]
        errors = []
        attempts = 0
        for _ in range(self.max_retries + 1):
            attempts += 1
            try:
                raw = self._call(messages)
            except LLMUnavailable as exc:
                errors.append(f"transport_error: {exc}"[:300])
                break  # 网络不可用时直接离线降级，避免演示页面长时间卡住
            try:
                obj = self._validate_model_output(raw, text)
            except OutputValidationError as exc:
                errors.append(f"invalid_output: {exc}"[:300])
                raw_text = raw if isinstance(raw, str) else ""
                messages = messages + [
                    {"role": "assistant", "content": raw_text},
                    {"role": "user", "content": "上一次输出未通过校验：" + str(exc) +
                     "。请重新只输出一个 JSON 对象，包含 label、confidence、evidence；"
                     "evidence 必须是原文中的连续子串，不要加解释或 Markdown。"},
                ]
                continue
            out = self._result(text, obj["label"], obj["confidence"],
                               obj["model_evidence"], self.backend, False, attempts, [])
            if errors:
                # 成功结果也保留被纠正的历史失败，方便审计模型首轮输出的问题
                out["recovered_errors"] = list(errors)
            return out

        # 离线降级：使用与 mock 相同的确定性规则与证据定位，明确标注来源与原因
        label = _rule_label(text)
        return self._result(text, label, 0.62, "", "offline_fallback", True, attempts, errors)

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释(只复述依据，不新增事实)。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 只能复述给定依据中已有的事实, 不得编造理由。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
