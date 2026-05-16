# ==========================================
# 环境变量自动注入 (必须放在最前面)
# 作用：从 .env 文件中加载敏感配置（如 API 密钥），确保代码在不同环境下能安全运行。
# ==========================================
from dotenv import load_dotenv
load_dotenv()

import re
import logging
from typing import Dict, Any, List, Optional
from PIL import Image, ImageDraw

from agent_base import (
    BaseAgent, AgentInput, AgentOutput, UsageInfo,
    ACTION_COMPLETE
)

logger = logging.getLogger(__name__)

# ==========================================
# 坐标体系常量
# ==========================================
COORD_MIN = 0
COORD_MAX = 1000


# ==========================================
# 知识库引擎：GUI Action Common-Sense Graph
# ==========================================
class KnowledgeBase:
    """GUI 操作知识库：通用规则 + 领域模式描述（不绑定具体 App）"""

    def __init__(self):
        # —— 通用操作规则（不包含任何 App 专属铁律） ——
        self.universal_rules = (
            "【通用 GUI 操作常识】（极其重要）：\n"
            "- ⌨️【软键盘物理审查】：TYPE 前必须在截图中亲眼看到屏幕下方 1/3 处有虚拟键盘的物理按键格子！若没看到真实的按键键盘 → 键盘未激活 → 必须先 CLICK 输入框！\n"
            "- 🔍【搜索优先法则】：如果任务涉及搜索，优先寻找屏幕上的放大镜图标或搜索框进行 CLICK\n"
            "- 🎯【文本锚点点击法】：点击图标、按钮或选项时，优先以其内部或正下方文字的正中心为坐标锚点\n"
            "- 📝【所见即所得法则】：TYPE 时严格提取屏幕上已有显示的文字，不要自行脑补扩展前缀\n"
            "- 🔍 输入文字后下方弹出联想列表 → 建议优先 CLICK 列表第一项\n"
            "- ❌ 遇广告/弹窗 → 优先找 X / 跳过 / 关闭 按钮\n"
            "- 🚫 已 OPEN 过的应用 → 禁止再次 OPEN，直接用 CLICK 交互\n"
            "- 👁️ 视觉优先：每一帧截图是独立的视觉证据，禁止用记忆推断当前界面状态\n\n"
            "【任务终点判断】（满足任一即可 COMPLETE）：\n"
            "- 外卖/电商：进入订单确认页（看到「提交订单」「确认支付」「立即支付」）→ 任务已完成，应 COMPLETE\n"
            "- 出行：看到「立即呼叫」「确认呼叫」→ 已到达叫车确认阶段，应 COMPLETE\n"
            "- 视频/音频：目标内容正在播放 → 应 COMPLETE\n"
            "- 筛选：已选完所有筛选条件并点击了「确定」→ 应 COMPLETE\n"
            "⚠️ 截图中确实看不到上述任何条件 → 禁止 COMPLETE"
        )

        # —— 领域模式描述（按 UI 模式分类，不绑定具体 App 名称） ——
        self.domains = {
            "AGGREGATION": {
                "rules": (
                    "【聚合平台模式】（如美团、饿了么等）：\n"
                    "此类 App 首页通常有多个子频道入口（外卖、酒店、电影等）。\n"
                    "若任务目标属于某个子频道，优先通过子频道入口进入，而非使用首页全局搜索框。\n"
                    "进入店铺后，优先使用店内搜索功能查找具体商品，而非手动翻找分类标签。\n"
                    "加购选规格后点击「去结算」→ 进入支付页即可 COMPLETE。"
                ),
                "keywords": ["外卖", "团购", "店铺", "下单", "加购", "购物车", "美团", "饿了么"],
            },
            "SHORT_VIDEO": {
                "rules": (
                    "【短视频/信息流模式】（如抖音、快手等）：\n"
                    "搜索入口通常在右上角放大镜图标。\n"
                    "搜索结果页筛选时，优先使用右上角「筛选」图标，而非切换顶部内容标签（如「视频」「综合」）。\n"
                    "输入搜索词后，优先点击下拉联想词，而非搜索按钮。"
                ),
                "keywords": ["抖音", "快手", "短视频", "跳舞", "点赞", "直播"],
            },
            "LONG_VIDEO": {
                "rules": (
                    "【长视频/流媒体模式】（如腾讯视频、爱奇艺、哔哩哔哩等）：\n"
                    "选集时若目标集数未显示，可能需要点击「...」展开完整列表。\n"
                    "搜索输入后优先选择下拉联想词。\n"
                    "遇全屏广告或 VIP 弹窗，优先找右上角关闭按钮。"
                ),
                "keywords": ["看", "视频", "播放", "电影", "电视剧", "剧集", "动漫", "综艺", "收藏", "爱奇艺", "腾讯视频", "哔哩哔哩", "芒果TV", "优酷"],
            },
            "TRAVEL": {
                "rules": (
                    "【出行/地图模式】（如百度地图、高德、携程、去哪儿等）：\n"
                    "选城市或目的地时，优先通过顶部搜索框输入，搜索比翻历史记录更可靠。\n"
                    "输入地址后若弹出联想列表，优先选择列表中的匹配项。\n"
                    "打车功能通常在屏幕中上方的功能卡片区域，而非底部导航栏。\n"
                    "日期选择以日历上标注「今天」的日期为基准进行推算。"
                ),
                "keywords": ["去", "导航", "地图", "打车", "机票", "酒店", "出发", "到达", "路线", "航班", "火车票", "高铁", "民宿"],
            },
            "E_COMMERCE": {
                "rules": (
                    "【电商购物模式】（如淘宝、京东、拼多多等）：\n"
                    "搜索商品优先使用搜索框。\n"
                    "选规格后加入购物车，点击「去结算」→ 进入支付页即可 COMPLETE。"
                ),
                "keywords": ["买", "购买", "商品", "淘宝", "京东", "拼多多", "下单"],
            },
            "AUDIO": {
                "rules": (
                    "【音频/有声读物模式】（如喜马拉雅、蜻蜓 FM 等）：\n"
                    "搜索内容时优先使用搜索框。\n"
                    "输入后优先点击下拉联想词。\n"
                    "音频开始播放（进度条在动、有暂停按钮）→ 即可 COMPLETE，即使屏幕有弹窗广告。"
                ),
                "keywords": ["听", "有声", "音频", "广播", "播客", "小说", "评书", "喜马拉雅", "蜻蜓"],
            },
        }

    def retrieve_knowledge(self, instruction: str, history_actions: list) -> str:
        """按指令关键词匹配领域模式，不依赖具体 App 名称"""
        blocks = [self.universal_rules]

        # 关键词匹配领域（多领域可同时匹配）
        matched_domains = []
        for domain_key, domain_data in self.domains.items():
            if any(kw in instruction for kw in domain_data["keywords"]):
                matched_domains.append(domain_key)

        # 从历史动作中提取当前 App 名，辅助匹配
        app_name = ""
        if history_actions:
            for act in history_actions:
                if act.get("action") == "OPEN":
                    app_name = act.get("parameters", {}).get("app_name", "")
                    break

        # 用 App 名补充关键词匹配（App 名本身也在 keywords 列表中）
        if app_name:
            for domain_key, domain_data in self.domains.items():
                if domain_key not in matched_domains and any(kw in app_name for kw in domain_data["keywords"]):
                    matched_domains.append(domain_key)

        for dk in matched_domains:
            blocks.append(self.domains[dk]["rules"])

        return "\n".join(blocks)


# ==========================================
# Agent 类定义
# ==========================================
class Agent(BaseAgent):

    def _initialize(self):
        self.history = []
        self.kb = KnowledgeBase()

    def reset(self):
        self.history = []

    # ——— 视觉网格绘制 ———
    def _draw_grid_on_image(self, image: Image.Image) -> Image.Image:
        img = image.copy()
        draw = ImageDraw.Draw(img, "RGBA")
        width, height = img.size

        # —— 100 步长主刻度（红色） ——
        for i in range(1, 10):
            x = int(width * (i / 10))
            y = int(height * (i / 10))

            # 顶部边缘刻度 + 数字
            draw.rectangle([x - 2, 0, x + 2, 14], fill=(220, 30, 30, 190))
            draw.text((x - 12, 16), str(i * 100), fill=(220, 30, 30, 210))

            # 左侧边缘刻度 + 数字
            draw.rectangle([0, y - 2, 14, y + 2], fill=(220, 30, 30, 190))
            draw.text((16, y - 7), str(i * 100), fill=(220, 30, 30, 210))

            # 内部弱交叉点（仅 100 步长交叉处）
            for j in range(1, 10):
                ix = int(width * (j / 10))
                draw.ellipse(
                    [ix - 2, y - 2, ix + 2, y + 2],
                    fill=(220, 30, 30, 55),
                )

        # —— 50 步长辅刻度（绿色，仅边缘短刻度） ——
        for i in range(1, 20):
            if i % 2 == 1:  # 奇数索引 = 50, 150, 250...
                x = int(width * (i / 20))
                y = int(height * (i / 20))
                draw.rectangle([x - 1, 0, x + 1, 8], fill=(30, 180, 30, 110))
                draw.rectangle([0, y - 1, 8, y + 1], fill=(30, 180, 30, 110))

        return img.convert("RGB")

    # ——— 系统提示词 ———
    def _build_system_prompt(self) -> str:
        return (
            "你是一个手机 GUI 智能助手。根据用户指令和带网格的截图决定下一步操作。\n\n"
            "## 网格坐标体系\n"
            "红色边缘刻度 + 数字 = 100 步长主参考线（0, 100, 200...1000）\n"
            "绿色边缘短刻度 = 50 步长辅参考线（50, 150, 250...950）\n"
            "内部微弱红点 = 100 步长交叉辅助点\n"
            "你输出的坐标必须是 0-1000 归一化坐标，以目标元素「文字正中心」为锚点\n\n"
            "## 动作格式规范\n"
            "先写 Thought 推理，最后以 Action: 开头输出动作。必须严格使用以下格式：\n"
            "✅ 正确示例：Action: CLICK:[[100, 200]]\n"
            "❌ 错误示例：Action: CLICK(point=[100, 200])\n"
            "❌ 错误示例：Action: CLICK(x=914, y=73)\n\n"
            "✅ 正确示例：Action: TYPE:['输入内容']\n"
            "❌ 错误示例：Action: TYPE(content='输入内容')\n\n"
            "✅ 正确示例：Action: SCROLL:[[500, 800], [500, 400]]\n"
            "❌ 错误示例：Action: SCROLL(direction='down')\n\n"
            "✅ 正确示例：Action: OPEN:['应用名']\n"
            "❌ 错误示例：Action: OPEN:应用名\n\n"
            "✅ 正确示例：Action: COMPLETE:[]\n\n"
            "## ⚠️ 关键提醒\n"
            "- 看到终点按钮（立即支付、立即呼叫、提交订单等）→ 不要点击，应直接 COMPLETE\n"
            "- 需要输入文字但键盘未弹出 → 必须先 CLICK 输入框激活键盘，不要直接 TYPE\n"
            "- 内容已在播放但屏幕有弹窗/广告 → 优先判断任务是否已完成，不要盲目去关弹窗\n"
            "- 选城市/地址时 → 优先使用顶部输入框搜索，比翻历史记录更准确\n\n"
            "## 坐标推理要求\n"
            "Thought 中必须包含以下内容：\n"
            "1. 确认截图中看到的实际 UI 状态\n"
            "2. 判断当前处于任务的哪个阶段（已完成了什么，这一步要完成什么）\n"
            "3. 坐标推导：「目标[元素名]，位于屏幕[上/中/下]+[左/中/右]，"
            "参考网格刻度，其文字正中心约在 [x, y]」\n"
            "注意：x 和 y 必须是 0-1000 之间的整数，不能带小数点。"
        )

    @staticmethod
    def _summarize_history(input_data: AgentInput) -> str:
        if not hasattr(input_data, "history_actions") or not input_data.history_actions:
            return "无（当前是第一步）"

        lines = ["【已执行操作记录】"]
        for i, act in enumerate(input_data.history_actions):
            raw = act.get("raw_output", "")
            thought_match = re.search(
                r"Thought:\s*(.*?)(?:Action:|$)",
                raw, re.DOTALL | re.IGNORECASE,
            )
            if thought_match:
                # 取 Thought 中最关键的一句话（通常末尾包含操作目标）
                thought_text = thought_match.group(1).strip()
                # 优先提取「目标...」或最后一句作为摘要
                target_match = re.search(r"目标[：:]\s*(.+?)(?:[。，,\.]|$)", thought_text)
                if target_match:
                    summary = target_match.group(1).strip()[:80]
                else:
                    sentences = re.split(r"[。！!]", thought_text)
                    summary = sentences[-1].strip()[:80] if sentences else thought_text[:80]
            else:
                summary = "执行动作"
            action = act.get("action", "?")
            params = act.get("parameters", {})
            lines.append(f"S{i + 1}: {action} {params} | {summary}")
        return "\n".join(lines)

    @staticmethod
    def _detect_keyboard(image: Image.Image) -> bool:
        """检测截图底部是否可能存在虚拟键盘。

        裁剪底部 40% 区域，缩小后计算像素标准差。
        高方差 → 可能存在键盘（大量按键边缘），低方差 → 大概率无键盘。
        返回 True 表示可能检测到键盘，False 表示大概率无键盘。
        """
        try:
            w, h = image.size
            keyboard_region = image.crop((0, int(h * 0.6), w, h))
            thumb = keyboard_region.resize((60, 30))
            pixels = list(thumb.getdata())
            n = len(pixels)
            if n == 0:
                return False
            # 计算亮度标准差（取 RGB 均值作为亮度）
            mean_brightness = sum(sum(p[:3]) / 3 for p in pixels) / n
            variance = sum(((sum(p[:3]) / 3) - mean_brightness) ** 2 for p in pixels) / n
            std = variance ** 0.5
            return std > 25
        except Exception:
            return True  # 检测失败时保守假设有键盘，避免误判

    def generate_messages(self, input_data: AgentInput) -> List[Dict[str, Any]]:
        messages = []

        messages.append({"role": "user", "content": self._build_system_prompt()})
        messages.append({
            "role": "assistant",
            "content": (
                "明白。我将严格遵守：软键盘物理审查（看不到按键不TYPE）、"
                "搜索前置法则、文本锚点点击法、所见即所得法则、"
                "任务绝对终点线。每步写出坐标推理过程。"
            ),
        })

        if hasattr(input_data, "history_messages") and input_data.history_messages:
            messages.extend(input_data.history_messages)

        dynamic_knowledge = self.kb.retrieve_knowledge(
            input_data.instruction,
            getattr(input_data, "history_actions", []),
        )
        history_text = self._summarize_history(input_data)
        processed_image = self._draw_grid_on_image(input_data.current_image)

        # 键盘检测
        keyboard_hint = ""
        if not self._detect_keyboard(input_data.current_image):
            keyboard_hint = (
                "\n⚠️【键盘状态】自动检测：截图底部未发现虚拟键盘按键特征。"
                "如果需要 TYPE，请务必先 CLICK 输入框激活键盘！\n"
            )

        current_text = (
            f"====================\n"
            f"💡 全局规则与专家知识提示：\n"
            f"{dynamic_knowledge}\n"
            f"====================\n"
            f"{keyboard_hint}\n"
            f"{history_text}\n\n"
            f"【当前指令】: {input_data.instruction}\n"
            f"【当前步数】: {input_data.step_count}\n\n"
            f"请在 Thought 中按以下步骤推理：\n"
            f"① 确认截图实际状态 → ② 判断任务进度（已完成/待完成）→ ③ 坐标推理 → ④ 输出 Action。"
        )

        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": current_text},
                {
                    "type": "image_url",
                    "image_url": {"url": self._encode_image(processed_image)},
                },
            ],
        })
        return messages

    # ==========================================
    # 动作解析器
    # ==========================================

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"```[^`]*```", "", text)
        return text.strip()

    @staticmethod
    def _find_action_candidates(text: str) -> List[tuple]:
        pattern = (
            r"(?:^|\n|[。！])\s*"
            r"(?:Action\s*[:：]\s*)?"
            r"(CLICK|SCROLL|TYPE|OPEN|COMPLETE)"
            r"\s*[:：(（]\s*"
        )
        candidates = []
        for m in re.finditer(pattern, text, re.IGNORECASE):
            action = m.group(1).upper()
            start = m.end()
            # 找到下一个动作声明的位置作为参数文本的边界
            next_pat = (
                r"(?:Action\s*[:：]\s*)?"
                r"(?:CLICK|SCROLL|TYPE|OPEN|COMPLETE)"
                r"\s*[:：(（]"
            )
            next_m = re.search(next_pat, text[start:], re.IGNORECASE)
            rest = text[start:start + next_m.start()] if next_m else text[start:]
            candidates.append((action, rest.strip()))
        return candidates

    def _extract_click_params(self, text: str) -> Optional[Dict]:
        patterns = [
            # [[x, y]] 或 [x, y]，支持整数和小数
            r"\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]",
            # (x, y) 或 (x=..., y=...) 或 CLICK(x=914, y=73)
            r"\(?\s*x\s*=\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*y\s*=\s*(\d{1,4}(?:\.\d+)?)\s*\)?",
            # point=[x, y]
            r"point\s*=\s*\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?",
        ]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                x = int(round(float(m.group(1))))
                y = int(round(float(m.group(2))))
                if COORD_MIN <= x <= COORD_MAX and COORD_MIN <= y <= COORD_MAX:
                    return {"point": [x, y]}
        return None

    def _extract_scroll_params(self, text: str) -> Optional[Dict]:
        # 四坐标形式: [[x1, y1], [x2, y2]]
        m = re.search(
            r"\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]"
            r"\s*[,，]\s*"
            r"\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]",
            text,
        )
        if m:
            x1 = int(round(float(m.group(1))))
            y1 = int(round(float(m.group(2))))
            x2 = int(round(float(m.group(3))))
            y2 = int(round(float(m.group(4))))
            if all(COORD_MIN <= v <= COORD_MAX for v in (x1, y1, x2, y2)):
                return {"start_point": [x1, y1], "end_point": [x2, y2]}

        # 单坐标形式：默认向上滚动 400 单位
        m = re.search(
            r"\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]", text
        )
        if m:
            x = int(round(float(m.group(1))))
            y = int(round(float(m.group(2))))
            if COORD_MIN <= x <= COORD_MAX and COORD_MIN <= y <= COORD_MAX:
                return {
                    "start_point": [x, y],
                    "end_point": [x, max(0, y - 400)],
                }
        return None

    def _extract_type_params(self, text: str) -> Optional[Dict]:
        patterns = [
            # content='xxx' 或 text='xxx'
            r"""(?:content|text)\s*=\s*['\"]([^'\"]+)['\"]""",
            # ['xxx'] 或 ["xxx"]
            r"""\[['\"]?([^'\"\[\]]+?)['\"]?\]""",
            # 'xxx' 或 "xxx"
            r"""['\"]([^'\"]+)['\"]""",
            # : xxx（冒号后直接跟文本）
            r"""[:：]\s*(.+?)(?:$|\n|[。！])""",
        ]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                content = m.group(1).strip().strip("'\"")
                if content and len(content) <= 200:
                    return {"text": content}
        return None

    def _extract_open_params(self, text: str) -> Optional[Dict]:
        patterns = [
            r"""['\"](.+?)['\"]""",
            r"""\[['\"]?(.+?)['\"]?\]""",
            r"""[:：]\s*([a-zA-Z0-9一-鿿]+)""",
        ]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                name = m.group(1).strip().strip("'\"")
                if name:
                    # 自动纠正：去哪旅行 → 去哪儿旅行
                    if name == "去哪旅行":
                        name = "去哪儿旅行"
                    return {"app_name": name}
        return None

    def parse_action(self, text: str) -> Optional[AgentOutput]:
        text = self._clean_text(text)

        # —— 快速容错层（宽松匹配，优先捕获常见格式） ——

        # CLICK：宽松匹配任意 [数字, 数字] 格式
        fb_click = re.search(
            r"CLICK.*?\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]",
            text, re.IGNORECASE,
        )
        if fb_click:
            x = int(round(float(fb_click.group(1))))
            y = int(round(float(fb_click.group(2))))
            if COORD_MIN <= x <= COORD_MAX and COORD_MIN <= y <= COORD_MAX:
                return AgentOutput(action="CLICK", parameters={"point": [x, y]}, raw_output=text)

        # TYPE：宽松匹配引号内文本
        fb_type = re.search(r"TYPE.*?['\"]([^'\"]+)['\"]", text, re.IGNORECASE)
        if fb_type:
            return AgentOutput(action="TYPE", parameters={"text": fb_type.group(1)}, raw_output=text)

        # OPEN：宽松匹配引号内应用名
        fb_open = re.search(r"OPEN.*?['\"]([^'\"]+)['\"]", text, re.IGNORECASE)
        if fb_open:
            name = fb_open.group(1)
            if name == "去哪旅行":
                name = "去哪儿旅行"
            return AgentOutput(action="OPEN", parameters={"app_name": name}, raw_output=text)

        # SCROLL：宽松匹配单坐标
        fb_scroll = re.search(
            r"SCROLL.*?\[\[?\s*(\d{1,4}(?:\.\d+)?)\s*[,，]\s*(\d{1,4}(?:\.\d+)?)\s*\]?\]",
            text, re.IGNORECASE,
        )
        if fb_scroll:
            x = int(round(float(fb_scroll.group(1))))
            y = int(round(float(fb_scroll.group(2))))
            if COORD_MIN <= x <= COORD_MAX and COORD_MIN <= y <= COORD_MAX:
                return AgentOutput(
                    action="SCROLL",
                    parameters={"start_point": [x, y], "end_point": [x, max(0, y - 400)]},
                    raw_output=text,
                )

        # COMPLETE：宽松匹配（COMPLETE()、COMPLETE[]、COMPLETE:[]、纯文本 COMPLETE）
        fb_complete = re.search(r"COMPLETE\s*(?:\(\)|\[\]|:\s*\[\])?", text, re.IGNORECASE)
        if fb_complete:
            return AgentOutput(action="COMPLETE", parameters={}, raw_output=text)

        # —— 结构化解析层（最后有效动作优先，兜底复杂场景） ——
        candidates = self._find_action_candidates(text)
        for action_type, params_text in reversed(candidates):
            params = None
            if action_type == "CLICK":
                params = self._extract_click_params(params_text)
            elif action_type == "SCROLL":
                params = self._extract_scroll_params(params_text)
        if "COMPLETE" in text.upper():
            return AgentOutput(action="COMPLETE", parameters={}, raw_output=text)

        return None

    # ——— 核心 Act ———
    def act(self, input_data: AgentInput) -> AgentOutput:
        messages = self.generate_messages(input_data)

        try:
            response = self._call_api(messages)
            content = response.choices[0].message.content
            usage = self.extract_usage_info(response)
        except Exception as e:
            logger.error(f"API 调用失败: {e}")
            return AgentOutput(action=ACTION_COMPLETE, parameters={}, raw_output=f"Error: {str(e)}")

        output = self.parse_action(content)
        if output:
            output.usage = usage
            return output

        return AgentOutput(action=ACTION_COMPLETE, parameters={}, raw_output=f"解析失败: {content}", usage=usage)