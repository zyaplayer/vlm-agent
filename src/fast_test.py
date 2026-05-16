"""
快速本地自测脚本 (fast_runner.py)
特点:
1. 启动时可选择模式：[1] 早停模式 (出错即停) 或 [2] 全局模式 (跑完全部)。
2. 自动生成 bijiao/compare_result.csv，逐行对比 Agent 输出与标准答案。
"""

import os
from dotenv import load_dotenv
load_dotenv()
import json
import logging
import copy
import re
import numpy as np
import pandas as pd
import csv  # 用于写入比较文件
from typing import Dict, Any, List, Tuple
from PIL import Image

from agent_base import (
    BaseAgent, AgentInput, AgentOutput, 
    DEFAULT_API_URL, DEFAULT_MODEL_ID, 
    TokenLimitExceeded, ConfigTamperError, UsageInfo,
    _is_production_mode
)

from utils.visualize_ref import TestVisualizer

# ==========================================
#               全局配置
# ==========================================

API_CONFIG = {
    "DATA_DIR": "./test_data/offline",
    "OUTPUT_DIR": "./output",
    "MAX_STEPS": 45,
    "MAX_TOTAL_TOKENS": 1200000
}

os.makedirs(API_CONFIG["OUTPUT_DIR"], exist_ok=True)

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f'{API_CONFIG["OUTPUT_DIR"]}/test_run.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# ==========================================
#               Checker 类 (与原版完全一致)
# ==========================================
class Checker:
    def __init__(self):
        self.check_map = {
            "CLICK": self._check_click,
            "SCROLL": self._check_scroll,
            "TYPE": self._check_type,
            "OPEN": self._check_open,
            "COMPLETE": self._check_no_params,
        }
        self.distance_threshold = 0.14
        self.angle_threshold = 10
    
    def get_screenshot(self, status: str, dir_path: str) -> Tuple[Image.Image, str]:
        pic_path = os.path.join(dir_path, status + '.png')
        if not os.path.exists(pic_path):
            pic_path = os.path.join(dir_path, status + '.jpg')
        if os.path.exists(pic_path):
            return Image.open(pic_path), pic_path
        else:
            logger.error(f"Screenshot not found: {pic_path}")
            return Image.new('RGB', (1080, 2400)), pic_path
    
    def calculate_distance(self, point1: list, point2: list) -> float:
        return np.linalg.norm(np.array(point1) - np.array(point2))
    
    def calculate_angle(self, point1s: list, point1e: list, point2s: list, point2e: list) -> float:
        p1s, p1e = np.array(point1s), np.array(point1e)
        p2s, p2e = np.array(point2s), np.array(point2e)
        vector1, vector2 = p1e - p1s, p2e - p2s
        norm1, norm2 = np.linalg.norm(vector1), np.linalg.norm(vector2)
        if norm1 == 0 or norm2 == 0: return 0
        cos_theta = np.clip(np.dot(vector1, vector2) / (norm1 * norm2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_theta))
    
    def check(self, pred_action: str, pred_params: dict, ref_action: str, ref_params: dict, img_width: int, img_height: int) -> bool:
        if pred_action != ref_action:
            logger.info(f"[Checker] Action mismatch: expect [{ref_action}], got [{pred_action}]")
            return False
        check_method = self.check_map.get(pred_action)
        if not check_method:
            return False
        try:
            return check_method(pred_params, ref_params)
        except Exception as e:
            logger.error(f"[Checker] Exception in check {pred_action}: {e}")
            return False
    
    def _check_click(self, pred_params: dict, ref_params: dict) -> bool:
        point = pred_params.get('point')
        if not point or len(point) != 2: return False
        x, y = point
        x_min, x_max = ref_params['x']
        y_min, y_max = ref_params['y']
        return x_min < x < x_max and y_min < y < y_max
    
    def _check_scroll(self, pred_params: dict, ref_params: dict) -> bool:
        start, end = pred_params.get('start_point'), pred_params.get('end_point')
        if not start or not end or len(start) != 2 or len(end) != 2: return False
        if "x" not in ref_params: return True
        start_x, start_y = start
        end_x, end_y = end
        start_x_ref, end_x_ref = ref_params['x']
        start_y_ref, end_y_ref = ref_params['y']
        is_precise = ref_params.get('is_precise', None)
        if is_precise:
            return (self.calculate_distance([start_x, start_y], [start_x_ref, start_y_ref]) < self.distance_threshold and
                    self.calculate_distance([end_x, end_y], [end_x_ref, end_y_ref]) < self.distance_threshold)
        elif is_precise is False:
            return self.calculate_angle([start_x, start_y], [end_x, end_y], [start_x_ref, start_y_ref], [end_x_ref, end_y_ref]) < self.angle_threshold
        return True
    
    def _check_type(self, pred_params: dict, ref_params: dict) -> bool:
        pred_text, ref_text = pred_params.get('text', ''), ref_params['text']
        if '正则' in ref_text:
            return bool(re.match(ref_text.replace('正则 ', ''), pred_text))
        return pred_text == ref_text
    
    def _check_open(self, pred_params: dict, ref_params: dict) -> bool:
        return pred_params.get('app_name', '') == ref_params['app']
    
    def _check_no_params(self, pred_params: dict, ref_params: dict) -> bool:
        return True

# ==========================================
#               TestRunner 类
# ==========================================
class TestRunner:
    def __init__(self, agent: BaseAgent, debug_test: bool = False, early_stop_suite: bool = True):
        self._validate_agent_config(agent)
        self.agent = agent
        self.checker = Checker()
        self.max_steps = API_CONFIG.get("MAX_STEPS", 30)
        self.debug_test = debug_test
        self.early_stop_suite = early_stop_suite  # 核心开关：决定整个测试集出错时是否退出
        self._total_tokens = 0
        self._max_total_tokens = API_CONFIG.get("MAX_TOTAL_TOKENS", 100000)
        self.visualizer = TestVisualizer()
    
    def _validate_agent_config(self, agent: BaseAgent):
        pass # 保留空实现，确保本地测试不卡死
        
    def _check_token_limit(self, usage: UsageInfo) -> None:
        if usage:
            self._total_tokens += usage.total_tokens
            if self._total_tokens > self._max_total_tokens:
                raise TokenLimitExceeded(self._total_tokens, self._max_total_tokens)
    
    @staticmethod
    def _encode_image_for_history(image: Image.Image, image_format: str = "PNG") -> str:
        import io, base64
        buffered = io.BytesIO()
        image.save(buffered, format=image_format)
        return f"data:image/{image_format.lower()};base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"

    @staticmethod
    def _format_params(params: Dict[str, Any]) -> str:
        if not params: return ""
        return ", ".join([f"{k}={v}" if not isinstance(v, str) else f"{k}='{v}'" for k, v in params.items()])

    def _transfer_ref_position(self, ref_params: dict, width: int, height: int) -> dict:
        return {k: v for k, v in ref_params.items()}
    
    def run_task(self, screenshots_dir: str, visualization_dir: str) -> Dict[str, Any]:
        try: self.agent.reset()
        except: pass

        ref_data = self._load_ref_data(screenshots_dir)
        first_status, instruction, step_max = self._get_initial_info(ref_data)
        
        current_status = next_status = first_status
        step_count = 1
        steps_record, history_messages, history_actions = [], [], []
        
        while next_status != '#' and step_count <= min(step_max, self.max_steps):
            current_status = next_status
            logger.info(f"--- Step {step_count}: Current Status {current_status} ---")
            
            screenshot, screenshot_path = self.checker.get_screenshot(current_status, screenshots_dir)
            agent_input = AgentInput(instruction, screenshot, step_count, history_messages, history_actions)
            
            try:
                agent_output = self.agent.act(agent_input)
                if agent_output.usage: self._check_token_limit(agent_output.usage)
            except Exception as e:
                agent_output = AgentOutput(action="", parameters={}, raw_output=f"Error: {str(e)}")
            
            is_ok, ref_action_list, ref_params_list, matched_next_status = self._check_result(
                ref_data, current_status, screenshot.width, screenshot.height,
                agent_output.action, agent_output.parameters
            )
            
            screenshot_base64 = self._encode_image_for_history(screenshot)
            history_messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": screenshot_base64}}]})
            history_messages.append({"role": "assistant", "content": f"Action: {agent_output.action}({self._format_params(agent_output.parameters)})"})
            
            step_record = {
                "status": current_status, "screenshot": screenshot_path,
                "action": agent_output.action, "action_parameter": agent_output.parameters,
                "raw_output": agent_output.raw_output, "ref_action": ref_action_list,
                "ref_params": ref_params_list, "check_result": is_ok
            }
            steps_record.append(step_record)
            
            if is_ok and matched_next_status:
                next_status = matched_next_status
            else:
                if not self.debug_test:
                    logger.info(f"❌ 步骤验证失败，终止当前用例。")
                    next_status = '#'
                else:
                    # 全局自测模式下，如果当前步骤错了，尝试跳到默认的下一步（如果有）继续跑
                    possible_moves = ref_data.get(current_status, [])
                    if isinstance(possible_moves, list) and possible_moves:
                        next_status = possible_moves[0].get('next', '#')
                    elif isinstance(possible_moves, dict):
                        next_status = possible_moves.get('next', '#')
                    else:
                        next_status = '#'
            step_count += 1
        
        visualization_path = ''
        if self.visualizer and steps_record:
            case_name = os.path.basename(screenshots_dir)
            case_vis_dir = os.path.join(visualization_dir or os.path.join(API_CONFIG['OUTPUT_DIR'], 'visualization'), case_name)
            try: visualization_path = self.visualizer.visualize_task(steps_record, case_vis_dir, instruction, case_name)
            except Exception as e: pass
        
        return {"instruction": instruction, "steps": steps_record, "current_status": current_status, "next_status": next_status, "visualization_path": visualization_path}
    
    def _load_ref_data(self, screenshots_dir: str) -> Dict[str, Any]:
        try:
            with open(os.path.join(screenshots_dir, "ref.json"), 'rt', encoding='utf-8') as f:
                return json.load(f)
        except: return {}
    
    def _get_initial_info(self, ref_data: Dict[str, Any]) -> Tuple[str, str, int]:
        instruction = ref_data.get('case_overview', {}).get('instruction', 'No instruction found')
        step_keys = [k for k in ref_data.keys() if k.isdigit()]
        step_max = len(step_keys) if step_keys else 20
        first_status = '0' if '0-0' in ref_data and not os.path.exists(os.path.join('.', '0.png')) else ('1-1' if '1-1' in ref_data else '0')
        return first_status, instruction, step_max
    
    def _check_result(self, ref_data: Dict[str, Any], current_status: str, width: int, height: int, action: str, params: Dict[str, Any]) -> Tuple[bool, List, List, str]:
        is_ok, matched_next_status, ref_action_list, ref_params_list = False, None, [], []
        possible_moves = ref_data.get(current_status, [])
        if not isinstance(possible_moves, list): possible_moves = [possible_moves]
        
        for move in possible_moves:
            if not isinstance(move, dict): continue
            ref_action, raw_ref_params = move.get('action', ''), move.get('params', {})
            real_ref_params = self._transfer_ref_position(raw_ref_params, width, height)
            ref_action_list.append(ref_action)
            ref_params_list.append(real_ref_params)
            if self.checker.check(action, params, ref_action, real_ref_params, width, height):
                is_ok, matched_next_status = True, move.get('next')
                break
        return is_ok, ref_action_list, ref_params_list, matched_next_status

    def run_all_tasks(self, data_dir: str = None, output_dir: str = None) -> Dict[str, Any]:
        data_dir = data_dir or API_CONFIG['DATA_DIR']
        output_dir = output_dir or API_CONFIG['OUTPUT_DIR']
        
        if not os.path.exists(data_dir): return {}
        os.makedirs(output_dir, exist_ok=True)
        visualization_dir = os.path.join(output_dir, 'visualization')
        
        # ======== 初始化比较文件 (覆盖之前的记录) ========
        bijiao_dir = os.path.join(output_dir, 'bijiao')
        os.makedirs(bijiao_dir, exist_ok=True)
        bijiao_file = os.path.join(bijiao_dir, 'compare_result.csv')
        
        # 使用 utf-8-sig 确保 Excel 打开不会中文乱码
        with open(bijiao_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['测试用例', '状态位', '验证结果', 'Agent动作', 'Agent参数', '标准动作(答案)', '标准参数(答案)', 'Agent原始文本'])

        test_case_paths = sorted([root for root, _, files in os.walk(data_dir) if 'ref.json' in files])
        sum_count, ok_list, error_list = 0, [], []
        
        for path in test_case_paths:
            item = os.path.relpath(path, data_dir)
            logger.info(f"\n[{sum_count + 1}/{len(test_case_paths)}] Start testing case: {item}")
            result = self.run_task(path, visualization_dir)
            
            sum_count += 1
            steps = result["steps"]
            step_total = len(steps)
            step_pass = sum(1 for step in steps if step["check_result"])
            whole_score = 1 if (step_pass == step_total and step_total > 0) else 0
            
            # ======== 将当前用例的步骤写入 CSV ========
            with open(bijiao_file, 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                for step in steps:
                    writer.writerow([
                        item,
                        step["status"],
                        "✅ PASS" if step["check_result"] else "❌ FAIL",
                        step["action"],
                        str(step["action_parameter"]),
                        str(step["ref_action"]),
                        str(step["ref_params"]),
                        step["raw_output"].replace("\n", "  ")
                    ])

            if whole_score == 1:
                logger.info(f"✅ [No. {sum_count}: {item}] 满分通过！")
                ok_list.append(item)
            else:
                logger.info(f"❌ [No. {sum_count}: {item}] 未能满分。")
                error_list.append(item)
                # 根据启动时选择的模式决定是否打断
                if self.early_stop_suite:
                    logger.warning(f"🚨 测试终止！触发早停机制。请前往 {bijiao_file} 查看错题对比。")
                    break

        logger.info('\n===============================================')
        logger.info(f"模式: {'早停模式' if self.early_stop_suite else '全局模式'}")
        logger.info(f"共运行: {sum_count} 题，通过: {len(ok_list)} 题，准确率: {(len(ok_list) / sum_count * 100 if sum_count > 0 else 0):.2f}%")
        logger.info(f"详细比较结果已保存至: {bijiao_file}")
        logger.info('===============================================')
        
        return {"total_cases": sum_count, "passed_cases": len(ok_list), "case_accuracy": len(ok_list) / sum_count if sum_count > 0 else 0}

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='GUI Agent 快速自测脚本')
    parser.add_argument('--data_dir', '-d', type=str, default=None)
    parser.add_argument('--output_dir', '-o', type=str, default=None)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # ======== 新增：启动时的交互式模式选择 ========
    print("\n" + "="*50)
    print(" 🚀 欢迎使用 GUI Agent 本地调试工具")
    print("="*50)
    print("请选择测试模式：")
    print(" [1] 早停模式：局部测试，遇到第一个未拿满分的用例立即停止 (省时间、查 Bug 利器)")
    print(" [2] 全局模式：遍历所有测试集，不管对错全部跑完 (最后看整体准确率)")
    print("="*50)
    
    while True:
        mode_choice = input("👉 请输入 1 或 2，然后按回车: ").strip()
        if mode_choice in ['1', '2']:
            break
        print("输入无效，请输入 1 或 2。")
    
    is_early_stop = (mode_choice == '1')
    # ---------------------------------------------
    
    try:
        from agent import Agent
        agent = Agent()
        
        # 初始化测试运行器
        # 如果是全局模式(2)，debug_test 为 True 以保证每一步都能尽量跑完
        # 如果是早停模式(1)，early_stop_suite 为 True，遇到错误整个套件终止
        runner = TestRunner(agent, debug_test=not is_early_stop, early_stop_suite=is_early_stop)
        runner.run_all_tasks(data_dir=args.data_dir, output_dir=args.output_dir)
    except ImportError as e:
        print(f"导入 Agent 失败: {e}. 请确保运行路径正确。")