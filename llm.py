#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llm_decision.py
功能：将视觉识别结果注入固定 Prompt，调用 DeepSeek 获取动作序列
✅ Prompt 模板完全固定，仅替换 $$RECOGNITION_RESULT$$ 占位符
✅ 左右判断：使用 Y 坐标（-Y 为左，+Y 为右，符合 CoppeliaSim 世界系）
✅ DeepSeek 调用格式严格对齐官方示例
✅ 新增：推理前打印完整 Prompt（调试用）
✅ 新增：支持连续任务状态注入，让 LLM 理解茶壶是否已经抓在夹爪中
"""

import os
import numpy as np
from openai import OpenAI
from typing import List, Dict, Optional

# ============ 🔒 固定 Prompt 模板（用户指定，禁止修改） ============
# ✅ 关键：使用 $$ 作为占位符，避免与字面量 {} 冲突
PROMPT_TEMPLATE = """你正在作为学生模型学习以下教师模型的知识： 教师输出： {根据当前观察，四个茶杯在机器人视野中呈从左到右的线性排列（即自左向右依次为 cup1, cup2, cup3, cup4），且茶壶位于对面（即远离机器人方向，front方向）。由于茶壶在对面，而茶杯在面前，可以推断茶壶位于所有茶杯的front方向，而茶杯则位于机器人近处（back方向）。因此，茶壶相对于茶杯的位置为front方向。 具体空间关系如下： 茶壶（teapot）位于对面，即所有茶杯的 front 方向。 四个茶杯从左到右顺序为：cup1, cup2, cup3, cup4。 cup1 最靠左，cup4 最靠右。 所有茶杯在机器人面前，距离较近（back方向），而茶壶在远处（front方向），用户可能会做一些生活化的需求，比如“最右边的茶杯要倒少点”，你需要判断给出个倒水比例,在0到1之间，1.0为基础可以加一两个，还需要注意场景中的人数，尝试去想想场景，并适当调整使用杯子的数量。 目标动作序列： 任务要求：拿起对面茶壶，向面前四个茶杯都倒半杯水（即依次向每个茶杯倾倒一次）。用户输入：有一杯倒少点，有个客人不渴 动作序列如下： move_arm_to(teapot) grasp(teapot) move_arm_above(cup1) pour(cup1) move_arm_above(cup2) pour(cup2,0.3) move_arm_above(cup3) pour(cup3) move_arm_above(cup4) pour(cup4)  （注：假设"倒半杯水"可通过一次pour动作完成，且机器人具备精确控制倾倒量的能力。） 输出格式： 物体位置信息： - teapot 在 front 方向 - cup1, cup2, cup3, cup4 从左到右排列，位于 back 方向 动作序列： move_arm_to(teapot) grasp(teapot) move_arm_above(cup1) pour(cup1) move_arm_above(cup2) pour(cup2) move_arm_above(cup3) pour(cup3) move_arm_above(cup4) pour(cup4)} 学习任务： 1. 分析教师的推理模式和知识结构 2. 理解教师给出的答案:3. 掌握教师指出的关键概念和常见误区 4.输出时只需要输出动作序列即可 请基于教师的知识，回答以下问题： $$RECOGNITION_RESULT$$ $$USER_DEMEND$$"""


# ============ 连续语音任务 / 茶艺动作知识补充 ============
# 只通过 Prompt 让 LLM 理解状态，不改 action.py 的动作函数和参数。
ACTION_KNOWLEDGE = """【动作库与连续任务规则】
你只能输出下面这些动作函数，且只输出动作序列，不要输出解释文字：
1. move_arm_to(teapot)：移动到茶壶附近/上方，为抓取茶壶做准备。
2. grasp(teapot)：抓取茶壶。
3. move_arm_above(cup1/cup2/cup3/cup4)：移动到指定茶杯上方或倒水准备位。
4. pour(cup1/cup2/cup3/cup4)：普通倒水，默认倒水系数 1.0。
5. pour(cup1/cup2/cup3/cup4, 系数)：按用户需求调整倒水量；少倒可用 0.3~0.7，多倒可用 1.2~2.0。
6. pour_new(cup1,cup2,cup3)：茶艺动作“关公巡城”，需要三个茶杯参数，表示沿多个茶杯做巡回式茶艺轨迹。
7. pour_new2(cupX)：茶艺动作“凤凰三点头”，需要一个茶杯参数；本项目现场展示时凤凰三点头固定使用最右边茶杯，通常是 cup4；如果当前场景只有三个茶杯，则使用 cup3。执行 pour_new2(cupX) 前必须先输出 move_arm_above(cupX)，让机械臂先移动到该茶杯上方。

连续任务规则：
- 用户可能会连续下多条语音命令。后续命令不是初始状态，必须结合【连续任务当前状态】理解。
- 如果当前状态显示茶壶已经抓在夹爪中，后续继续倒水或展示茶艺时，不要重复输出 move_arm_to(teapot) 和 grasp(teapot)。
- 如果当前状态显示茶壶未抓取或未知，而用户要求倒水或茶艺动作，则先输出 move_arm_to(teapot) 和 grasp(teapot)，再输出后续动作。
- 如果用户说“给右边的杯子倒点水”“给最右边倒少点”，要根据 cup1~cup4 从左到右的顺序选择右侧杯子，通常最右为 cup4。
- 如果用户说“给左边的杯子倒水”“最左边倒一点”，通常选择 cup1。
- 如果用户说“展示茶艺礼仪”“展示茶艺流程”“来一套茶艺动作”“表演茶艺”，应理解为先执行关公巡城，再执行凤凰三点头；也就是输出 pour_new(cup1,cup2,cup3)，然后先 move_arm_above(最右边茶杯)，再 pour_new2(最右边茶杯)。如果状态显示茶壶还没抓取，需要先抓取茶壶。
- 如果用户只明确要求“关公巡城”，输出 pour_new(cup1,cup2,cup3)。
- 如果用户只明确要求“凤凰三点头”，必须先输出 move_arm_above(最右边茶杯)，再输出 pour_new2(最右边茶杯)，不要根据最近目标杯随意选择。四个杯子时最右边通常是 cup4；三个杯子时最右边通常是 cup3。
- 输出动作名时必须使用 teapot、cup1、cup2、cup3、cup4，不要使用 teapot1 或 teacup1；主程序会自动转换。
- 最终输出必须是动作序列，每个动作独立成行或用空格分隔，禁止输出分析过程。"""

class LLMDecisionMaker:
    def __init__(self, api_key: Optional[str] = None, model: str = "deepseek-v4-pro"):
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY')
        self.model = model
        
        if not self.api_key:
            raise ValueError("❌ 未提供 DeepSeek API Key，请设置 DEEPSEEK_API_KEY 环境变量")
        
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com",
        )
        print(f"✅ LLMDecisionMaker 初始化完成 | 模型: {model} | 代理: 已禁用")

    def _parse_recognition_result(self, object_records: List[Dict]) -> str:
        """将视觉识别结果组织为自然语言描述"""
        if not object_records:
            return "⚠️ 未检测到任何物体"
        
        from collections import defaultdict
        groups = defaultdict(list)
        for obj in object_records:
            groups[obj['cls']].append(obj)
        
        lines = ["以下是当前场景识别结果，请根据识别结果得到动作序列"]
        
        for cls_name, objs in groups.items():
            objs_sorted = sorted(objs, key=lambda x: x['center_3d'][1])  # Y 坐标排序（左→右）
            obj_list = []
            for idx, obj in enumerate(objs_sorted, 1):
                obj_name = obj.get('cls_id', f"{cls_name}{idx}")
                x, y, z = obj['center_3d']
                front_back = "front(远)" if x < 0 else "back(近)"
                left_right = "左" if y < 0 else "右"
                obj_list.append(f"{obj_name}(Y={y:.2f}m,{left_right},{front_back})")
            lines.append(f"- {cls_name} x{len(objs)}: {', '.join(obj_list)}")
        
        # 添加空间关系（可选）
        # if 'teapot' in groups and 'cup' in groups:
        #     tea_y = np.mean([o['center_3d'][1] for o in groups['teapot']])
        #     cup_y = np.mean([o['center_3d'][1] for o in groups['cup']])
        #     tea_x = np.mean([o['center_3d'][0] for o in groups['teapot']])
        #     cup_x = np.mean([o['center_3d'][0] for o in groups['cup']])
        #     relation = []
        #     relation.append("teapot 在 cups 的 front(远)方向" if tea_x < cup_x else "teapot 在 cups 的 back(近)方向")
        #     relation.append("teapot 整体偏左" if tea_y < cup_y else "teapot 整体偏右")
        #     lines.append(f"【空间关系】{'; '.join(relation)}")
        
        return "\n".join(lines)

    def query(self, object_records: List[Dict], 
              user_question: str = "请输出最终的动作序列",
              user_demand: str = "",
              session_state_text: str = "",
              stream: bool = False,
              reasoning_effort: str = "high",
              print_prompt: bool = True) -> str:  # ✅ 新增参数：控制是否打印 Prompt
        """
        调用 DeepSeek 获取决策结果
        Args:
            session_state_text: 连续任务状态文本，例如茶壶是否已经在夹爪中、上一轮执行了什么动作。
            print_prompt: 是否在推理前打印完整 Prompt（调试用，默认开启）
        """
        # 1. 组织识别结果
        recognition_text = self._parse_recognition_result(object_records)
        print(f"📋 注入识别结果:\n{recognition_text}\n")
        
        # 2. 填充 Prompt ✅ 改用 .replace() 替换 $$ 占位符
        #    这里额外注入连续任务状态和茶艺动作知识，让 LLM 理解“已经抓着茶壶”等上下文。
        if session_state_text:
            state_text = session_state_text
        else:
            state_text = "【连续任务当前状态】未提供历史状态，请按初始状态理解。"

        injected_context = (
            recognition_text
            + "\n\n"
            + ACTION_KNOWLEDGE
            + "\n\n"
            + state_text
            + "\n\n"
            + user_question
        )

        final_prompt = PROMPT_TEMPLATE.replace(
            "$$RECOGNITION_RESULT$$", 
            injected_context
        )
        final_prompt = final_prompt.replace(
            "$$USER_DEMEND$$", 
            "\n\n用户需求：" + user_demand
        )
        # ✅ 新增：推理前打印完整 Prompt（调试用）
        if print_prompt:
            print("\n" + "="*80)
            print("🔍 [DEBUG] 最终发送给 LLM 的完整 Prompt:")
            print("="*80)
            print(final_prompt)
            print("="*80 + "\n")
        
        # 3. 调用 DeepSeek
        print(f"🤖 调用 DeepSeek ({self.model})...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": final_prompt},
            ],
            stream=stream,
            reasoning_effort=reasoning_effort,
            extra_body={"thinking": {"type": "enabled"}}
        )
        
        # 4. 解析返回
        if stream:
            content = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    content += chunk.choices[0].delta.content
                    print(chunk.choices[0].delta.content, end="", flush=True)
            print()
            return content
        else:
            content = response.choices[0].message.content
            print(f"✅ LLM 返回:\n{content}")
            return content

    def parse_action_sequence(self, llm_output: str) -> List[str]:
        """从 LLM 输出中提取动作序列"""
        actions = []
        import re
        pattern = r'(\w+\([^)]+\))'
        matches = re.findall(pattern, llm_output)
        for match in matches:
            if any(kw in match for kw in ['move_arm_to', 'grasp', 'pour', 'release', 'move_arm_above']):
                actions.append(match)
        print(f"🔧 解析出 {len(actions)} 个动作: {actions}")
        return actions
