# Modified for ReVuE.
import re
import json
import base64
from typing import List
import os
import httpx

import asyncio
from swift.plugin import ORM, orms
from swift.utils import get_logger
import numpy as np
from latex2sympy2_extended import NormalizationConfig
import timeout_decorator
from swift.plugin.strict_math_verify import evaluate_math, verify_choice_answer
from math_verify import LatexExtractionConfig, parse, verify
import random
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
reward_ip_list = [
    "",
    "",
    "",
    "",
]

INVALID_REWARD_VALUE = 0

logger = get_logger()

code_fail_indicator = "Code execution failed"


def _extract_judge_json(completion: str, key: str = 'Correctness'):
    if '</think>' in completion:
        completion = completion.split('</think>')[-1]
    if '```' in completion:
        pattern = re.compile(r'```(.*?)```', re.DOTALL)
        matches = pattern.findall(completion)
        if len(matches) == 1:
            completion = matches[0]
    ci = completion.rfind(key)
    if ci >= 0:
        start = completion.rfind('{', 0, ci)
        end = completion.find('}', ci)
    else:
        start = completion.find('{')
        end = completion.find('}', start + 1)
    if start < 0 or end < 0:
        raise ValueError(f'no JSON object with key {key!r} found in judge output')
    json_str = completion[start:end + 1].replace('\\', '\\\\')
    return json.loads(json_str)


async def llm_openai_api(
    messages,
    ip="0.0.0.0",
    host="8080",
    temperature=0.1,
    max_tokens=256,
    top_p=None,
    n=1,
):
    openai_api_base = f"http://{ip}:{host}/v1"
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        model = os.getenv("JUDGE_MODEL_NAME", "qwen2.5-72b-vl")
        judge_api_key = os.getenv("REWARD_API_KEY", "EMPTY")
        _enable_thinking = bool(int(os.getenv("REWARD_JUDGE_ENABLE_THINKING", "0")))
        resp = await client.post(
            f"{openai_api_base}/chat/completions",
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {judge_api_key}",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "n": n,
                "chat_template_kwargs": {"enable_thinking": _enable_thinking},
            },
        )
        resp.raise_for_status()
        response_data = resp.json()
        return [choice["message"]["content"] for choice in response_data["choices"]]

vqa_orm_template = '''
You are an expert about question answering. I will provide a question, a generated answer to the question and the reference answer. Please evaluate the Correctness of the generated answer: If the generated answer is consistent with the reference answer, rate the Correctness as 1, else rate 0.
Here is the question, the generated answer for you to evaluate and the reference answer:\n

#### Question: 
input_question\n

#### Generated Answer: 
gen_answer\n

#### Reference Answer: 
ref_answer\n

### Output Format (strictly follow)

Please provide an integer score to indicate the Correctness. Output the score in a JSON dictionary with nothing else for easy processing, in this form: {"Correctness": score}.

Your Evaluation Result:
'''

vqa_prm_template = '''
You are an expert about visual question answering. Here is an image. I will provide a question about the image, a generated solution process to the question and the reference answer. Please evaluate the quality of the generated solution process from below dimensions:

1. **Process Correctness**: Please check whether the solution porcess is consistent with the content of the image, i.e., there are no hallucinations or wrong descriptions, and it is closely related to the question. Verify whether the solution process is logical and free of errors. Please rate the generated solution's thinking process from 1 to 10, with higher scores indicating higher quality of the thinking process.
2. **Text Quality**: Please check the text quality of the generated solution. A solution with high text quality should be well-organized and concise. The following situations are considered poor text quality: 1. The solution contains repetitive sentences. 2. The solution does not provide any answer for the question. Please rate the solution's text quality from 1 to 10, with higher scores indicating higher text quality of the solution.

Here is the question, the generated solution for you to evaluate and the reference answer:\n

####  Question:
\ninput_question


#### Reference Answer:
\nref_answer


#### Generated Solution:
\ngen_solution

### Output Format (strictly follow)
Please provide an integer score for each dimension. Output the scores in a JSON dictionary with nothing else for easy processing, in this form: {"Process Correctness": s1, "Text Quality": s2}.

Your Evaluation Result:
'''



code_prm_template = '''
You are an expert in visual question answering. An image is provided, along with a question about it, several cropped subimages from the original image, and a reference answer for the question. Your task is to evaluate the **Validity** of these cropped subimages according to the following rules:

1. **Sufficiency**: If any single subimage provides enough information to fully answer the question, then the Validity of *all* provided subimages is rated as **1**.
2. **Necessity**: If any single subimage contains information that is absolutely necessary to answer the question (meaning the question cannot be answered without it), then the Validity of *all* provided subimages is rated as **1**.
3. If all the provided cropped subimages are completely useless or unrelated to the question and its reference answer, then the Validity of these subimages is rated as **0**.

Here is the question and the reference answer for your evaluation:

### **Question:** 
input_question

### **Reference Answer:** 
ref_answer

Here are the cropped subimages for you to evaluate:

---
'''

code_prm_suffix='''
#### Output Format (strictly follow)
Please provide an integer score to indicate the Validity of the cropped subimages. Output the score in a JSON dictionary with nothing else for easy processing, in this form: {"Validity": score}.

Your Evaluation Result:
'''

import re

import json
import re
import asyncio

async def evaluate_code_correctness(code_str, llm_openai_api, api_address, cur_port):
    prompt = (
        "Please determine if the following code snippet contains any gibberish "
        "or meaningless content. Output 0 if it does, otherwise output 1. "
        "Only output a JSON dictionary in this exact format without any additional text: "
        "{\"Correctness\": 0 or 1}.\n\n"
        "Code:\n"
        f"{code_str}\n"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt}
            ]
        }
    ]

    max_try = 3
    for _ in range(max_try):
        try:
            completion = await llm_openai_api(messages, ip=api_address, host=cur_port)
            completion = completion[0] if isinstance(completion, list) else completion

            if "```" in completion:
                pattern = re.compile(r'```(.*?)```', re.DOTALL)
                matches = pattern.findall(completion)
                if len(matches) == 1:
                    completion = matches[0]

            start_index = completion.find('{')
            end_index = completion.find('}', start_index + 1)
            if start_index == -1 or end_index == -1:
                raise ValueError("No JSON found in model output")

            json_str = completion[start_index:end_index+1]
            json_str = json_str.replace('\\', '\\\\')

            result = json.loads(json_str)
            correctness = int(result.get("Correctness", 0))
            return {"Correctness": correctness}

        except Exception:
            continue

    return {"Correctness": 0}

def extract_thinking(solution):
    thinking_pattern = r'<think>(.*?)</think>'
    
    thinking_match = re.search(thinking_pattern, solution, re.DOTALL)
    
    thinking = thinking_match.group(1) if thinking_match else ''
    if thinking == "":
        thinking = solution.split("</think>")[0].replace("<think>", "")
    thinking = thinking.replace("<image>", "")
    thinking = thinking.replace("</sandbox_output>", "")
    thinking = thinking.replace("<sandbox_output>", "")
    return thinking

def extract_answer(solution):
    answer_pattern = r'<answer>(.*?)</answer>'
    
    answer_match = re.search(answer_pattern, solution, re.DOTALL)
    
    answer = answer_match.group(1) if answer_match else ''
    return answer.strip()

def format_check(solution):
    pattern = r"^(?:(?!</think>).)*</think>\s<answer>(?:(?!</answer>).)*</answer>\Z"
    match = re.fullmatch(pattern, solution, re.DOTALL)
    think_count = solution.count("<think>")
    think_end_count = solution.count("</think>")
    answer_count = solution.count("<answer>")
    answer_end_count = solution.count("</answer>")
    return match is not None  and think_count == 1 and answer_count == 1 and think_end_count == 1 and answer_end_count == 1

def code_check(solution):
    sandbox_pattern = r"<sandbox_output>(.*?)</sandbox_output>"
    box_matches = re.findall(sandbox_pattern, solution, re.DOTALL)
    correct_num = 0
    code_num = 0

    image_token_pattern = r"^(<image>\s*)+$"
    float_pattern = r"^\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*$"
    for box_content in box_matches:
        code_num += 1
        content = box_content.strip()
        if not "sandbox for" in box_content.lower():
            correct_num += 1
    if code_num == 0:
        return False, 0
    return True, correct_num / code_num

def code_check_llm(solution):
    sandbox_pattern = r"<sandbox_output>(.*?)</sandbox_output>"
    box_matches = re.findall(sandbox_pattern, solution, re.DOTALL)
    correct_num = 0
    code_num = 0

    image_token_pattern = r"^(<image>\s*)+$"
    float_pattern = r"^\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*$"
    for box_content in box_matches:
        code_num += 1
        content = box_content.strip()
        if not "sandbox for" in box_content.lower():
            correct_num += 1
    if code_num == 0:
        return False, 0
    return True, correct_num / code_num

def extract_characters_regex(s):
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer: ",
        "Answer: ",
        "The best option is",
        "The correct option is",
        "Best answer:",
        "Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")
    return s

class VQAORM(ORM):
    def __init__(self):
        self.rank = int(os.getenv('RANK', -1))
        self.world_size = int(os.getenv('WORLD_SIZE', 1))
        self.api_address = os.getenv('REWARD_API_ADDRESS', 'http://localhost')
        self.weight = float(os.getenv('VQA_WEIGHT', 1))
        self.norm = bool(int(os.getenv('VQA_NORM', 1)))
        self.api_port_list = list(map(int, os.getenv('QWEN_API_PORT', '8080').split(',')))
        self.loop = asyncio.get_event_loop()
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions, solution, **kwargs))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions, solution, **kwargs) -> List[float]:
        images = kwargs.get('images', [])
        questions = kwargs.get('question', "")
        length = len(completions)
        tasks = []
        for cur_idx, (content, cur_solution, image_list, question) in enumerate(zip(completions, solution, images, questions)):
            cur_port = self.api_port_list[(self.rank * length + cur_idx) % len(self.api_port_list)]
            tasks.append(asyncio.create_task(self.evaluate(content, cur_solution, cur_port, None, question)))
        rewards = await asyncio.gather(*tasks)
        return rewards
    async def evaluate(self, cur_completion, cur_solution, cur_port, image, question) -> float:
        valid = False
        try:
            answer = extract_answer(cur_completion)
            if answer == '':
                return 0.
            
            student_answer = extract_characters_regex(answer)
            if '$\boxed' in student_answer:
                student_answer.replace('$\boxed', '$\\boxed')
            if evaluate_math(student_answer, cur_solution):
                return 1. * self.weight
            elif float(verify(parse(student_answer), parse(cur_solution))) > 0:
                return 1. * self.weight

            prompt = vqa_orm_template.replace("ref_answer", cur_solution).replace("gen_answer", answer).replace("input_question", question)
            messages = [
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            max_try = 3
            outcome_r = 0
            completion = None
            for _ in range(max_try):
                try:
                    completion = await llm_openai_api(messages, ip=self.api_address, host=cur_port)
                    completion = completion[0] if isinstance(completion, list) else completion
                    completion = _extract_judge_json(completion)
                    outcome_r = int(completion['Correctness'])
                    valid = True
                    break
                except timeout_decorator.TimeoutError:
                    print("Reward Calculation Timeout")
                    continue
                except Exception as e:
                    print(f"VQA_ORM: {e}, {completion}")
                    continue
        except Exception as e:
            print(e)
        if self.norm and valid:
            outcome_r = (outcome_r - 0.5) * 2
        if not valid:
            return INVALID_REWARD_VALUE

        return outcome_r * self.weight


class FMTORM(ORM):
    def __init__(self):
        self.weight = float(os.getenv('FMT_WEIGHT', 0.5))
        self.norm = bool(int(os.getenv('FMT_NORM', 0)))
        self.loop = asyncio.get_event_loop()
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions) -> List[float]:
        tasks = []
        for content in completions:
            tasks.append(asyncio.create_task(self.evaluate(content)))
        rewards = await asyncio.gather(*tasks)
        return rewards

    async def evaluate(self, cur_completion) -> float:
        reward = 0
        if format_check(cur_completion):
            reward = self.weight
        elif self.norm:
            reward = -self.weight
        
        return reward


class CODEORM(ORM):
    def __init__(self):
        self.weight = float(os.getenv('CODE_WEIGHT', 0.3))
        self.loop = asyncio.get_event_loop()
        self.norm = bool(int(os.getenv('CODE_NORM', 0)))
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions) -> List[float]:
        tasks = []
        for content in completions:
            tasks.append(asyncio.create_task(self.evaluate(content)))
        rewards = await asyncio.gather(*tasks)
        return rewards
    async def evaluate(self, cur_completion) -> float:
        answer = extract_answer(cur_completion)
        if answer == '':
            return 0.
        _, code_r = code_check(cur_completion)
        if self.norm:
            code_r = 2 * code_r - 1
        try:
            with open("./Code_Reward.jsonl", "a+") as fout:
                fout.write(json.dumps({"cur_completion": cur_completion})+"\n")
                fout.write(json.dumps({"reward": code_r * self.weight})+"\n")
        except Exception:
            pass
        
        return code_r * self.weight
async def evaluate_code_correctness(code_str, api_address, cur_port):
    prompt = (
        "Please determine whether the following code snippet contains any gibberish or meaningless content. "
        "Alternatively, treat the code as useless if it consists entirely of comments without any image processing or computational logic. "
        "Output 0 if the code is meaningless or useless; otherwise, output 1. "
        "Respond only with a JSON dictionary in this exact format, without any extra text: "
        "{\"Correctness\": 0 or 1}.\n\n"
        "### Code:\n"
        f"{code_str}\n"
    )


    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt}
            ]
        }
    ]
    max_try = 3
    for _ in range(max_try):
        try:
            completion = await llm_openai_api(messages, ip=api_address, host=cur_port)
            completion = completion[0] if isinstance(completion, list) else completion
            if "```" in completion:
                pattern = re.compile(r'```(.*?)```', re.DOTALL)
                matches = pattern.findall(completion)
                if len(matches) == 1:
                    completion = matches[0]

            if "```" in completion:
                pattern = re.compile(r'```(.*?)```', re.DOTALL)
                matches = pattern.findall(completion)
                if len(matches) == 1:
                    completion = matches[0]

            start_index = completion.find('{')
            end_index = completion.find('}', start_index + 1)
            if start_index == -1 or end_index == -1:
                raise ValueError("No JSON found in model output")

            json_str = completion[start_index:end_index+1]
            json_str = json_str.replace('\\', '\\\\')

            result = json.loads(json_str)
            correctness = int(result.get("Correctness", 0))
            return correctness
        except Exception:
            continue
    return 0

async def code_check_llm(solution, api_address, api_port):
    pattern = r"<code>(.*?)</code>.*?<sandbox_output>(.*?)</sandbox_output>"
    
    all_matches = re.findall(pattern, solution, re.DOTALL)
    
    if not all_matches:
        return False, 0
    
    codes_to_evaluate = []
    for code_content, box_content in all_matches:
        if "sandbox for" not in box_content.lower():
            codes_to_evaluate.append(code_content.strip())
        else:
            return False, 0

    if not codes_to_evaluate:
        print("所有找到的代码块均被 'sandbox for' 规则过滤，没有可评估的代码。")
        return False, 0
        
    evaluated_count = 0
    for code in codes_to_evaluate:
        is_correct = await evaluate_code_correctness(code, api_address, api_port)
        if not is_correct:
            return False, 0
        evaluated_count += 1

    return True, evaluated_count / len(codes_to_evaluate)


class CODEORMLLM(ORM):
    def __init__(self):
        self.weight = float(os.getenv('CODE_WEIGHT', 0.3))
        self.loop = asyncio.get_event_loop()
        self.norm = bool(int(os.getenv('CODE_NORM', 0)))

        self.rank = int(os.getenv('RANK', -1))
        self.world_size = int(os.getenv('WORLD_SIZE', 1))
        self.api_address = os.getenv('REWARD_API_ADDRESS', 'http://localhost')
        self.api_port_list = list(map(int, os.getenv('QWEN_API_PORT', '8080').split(',')))
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions) -> List[float]:
        tasks = []
        for cur_idx, content in enumerate(completions):
            cur_port = self.api_port_list[(self.rank * len(completions) + cur_idx) % len(self.api_port_list)]
            tasks.append(asyncio.create_task(self.evaluate(content, cur_port)))
        rewards = await asyncio.gather(*tasks)
        return rewards
    async def evaluate(self, cur_completion, cur_port) -> float:
        answer = extract_answer(cur_completion)
        if answer == '':
            return 0.
        _, code_r = await code_check_llm(cur_completion, self.api_address, cur_port)
        if self.norm:
            code_r = 2 * code_r - 1
        with open("./examples/train/grpo/plugin/Code_Reward_llm_code.jsonl", "a+") as fout:
            fout.write(json.dumps({"cur_completion": cur_completion})+"\n")
            fout.write(json.dumps({"reward": code_r * self.weight})+"\n")
        
        return code_r * self.weight

class VQAPRM(ORM):
    def __init__(self):
        self.rank = int(os.getenv('RANK', -1))
        self.world_size = int(os.getenv('WORLD_SIZE', 1))
        self.api_address = os.getenv('REWARD_API_ADDRESS', 'http://localhost')
        self.weight = float(os.getenv('VQA_PRM_WEIGHT', 0.3))
        self.norm = bool(int(os.getenv('VQA_PRM_NORM', 0)))
        self.api_port_list = list(map(int, os.getenv('QWEN_API_PORT', '8080').split(',')))
        self.loop = asyncio.get_event_loop()
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions, solution, **kwargs))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions, solution, **kwargs) -> List[float]:
        images = kwargs.get('images', [])
        questions = kwargs.get('question', "")
        length = len(completions)
        tasks = []
        for cur_idx, (content, cur_solution, image_list, question) in enumerate(zip(completions, solution, images, questions)):
            cur_port = self.api_port_list[(self.rank * length + cur_idx) % len(self.api_port_list)]
            tasks.append(asyncio.create_task(self.evaluate(content, cur_solution, cur_port, None, question)))
        rewards = await asyncio.gather(*tasks)
        return rewards
    async def evaluate(self, cur_completion, cur_solution, cur_port, image, question) -> float:
        reward = 0.0
        valid = False
        try:
            thinking = extract_thinking(cur_completion)
            prompt = vqa_prm_template.replace("ref_answer", cur_solution).replace("gen_solution", thinking).replace("input_question", question)
            messages = [
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            max_try = 3
            r = 0
            completion = None
            for _ in range(max_try):
                try:
                    r = 0
                    completion = await llm_openai_api(messages, ip=self.api_address, host=cur_port)
                    completion = completion[0] if isinstance(completion, list) else completion
                    if "```" in completion:
                        pattern = re.compile(r'```(.*?)```', re.DOTALL)
                        matches = pattern.findall(completion)
                        if len(matches) == 1:
                            completion = matches[0]

                    completion = _extract_judge_json(completion, 'Process Correctness')
                    process_c = int(completion['Process Correctness']) / 10
                    text_q = int(completion['Text Quality']) / 10
                    r += process_c * 0.5
                    r += text_q * 0.5
                    valid = True
                    break
                except timeout_decorator.TimeoutError:
                    print("Reward Calculation Timeout")
                    continue
                except Exception as e:
                    print(f"VQA_PRM: {e}, {completion}")
                    continue
            reward += r
        except Exception as e:
            print(e)
        if self.norm and valid:
            reward = (reward - 0.5) * 2
        if not valid:
            return INVALID_REWARD_VALUE
        return reward * self.weight

class CODEPRM(ORM):
    def __init__(self):
        self.rank = int(os.getenv('RANK', -1))
        self.world_size = int(os.getenv('WORLD_SIZE', 1))
        self.api_address = os.getenv('REWARD_API_ADDRESS', 'http://localhost')
        self.weight = float(os.getenv('CODE_PRM_WEIGHT', 0.3))
        self.api_port_list = list(map(int, os.getenv('QWEN_API_PORT', '8080').split(',')))
        self.loop = asyncio.get_event_loop()
        self.norm = bool(int(os.getenv('CODE_PRM_NORM', 0)))
        self.avg = bool(int(os.getenv('CODE_PRM_AVG', 0)))
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions, solution, **kwargs))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions, solution, **kwargs) -> List[float]:
        images = kwargs.get('images', [])
        questions = kwargs.get('question', "")
        length = len(completions)
        tasks = []
        for cur_idx, (content, cur_solution, image_list, question) in enumerate(zip(completions, solution, images, questions)):
            image_paths = [image["path"] for image in image_list]
            cur_port = self.api_port_list[(self.rank * length + cur_idx) % len(self.api_port_list)]
            tasks.append(asyncio.create_task(self.evaluate(content, cur_solution, cur_port, image_paths, question)))
        rewards = await asyncio.gather(*tasks)
        return rewards

    async def evaluate(self, cur_completion, cur_solution, cur_port, image_paths, question) -> float:
        valid = False
        reward = 0.0
        if len(image_paths) != 1:
            try:
                ori_image = image_paths[0]
                sub_image_paths = image_paths[1:]
                codes = cur_completion.split("</sandbox_output>")
                prompt = code_prm_template.replace("ref_answer", cur_solution).replace("input_question", question)
                with open(ori_image, "rb") as image_file:
                    ori_base64_image = base64.b64encode(image_file.read()).decode("utf-8")
                base_messages = {
                    "role": "user", 
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ori_base64_image}"}},
                        {"type": "text", "text": prompt}
                    ]
                }
                messages = []
                begin_idx = 0
                msg_imgs = []
                for code in codes:
                    if begin_idx >= len(sub_image_paths):
                        break
                    messages.append(base_messages)
                    image_count = code.count("<image>")
                    if image_count == 0:
                        continue
                    msg_imgs.append([image_count, []])
                    for sub_idx in range(image_count):
                        if begin_idx + sub_idx >= len(sub_image_paths):
                            break
                        sub_image_path = sub_image_paths[begin_idx + sub_idx]
                        with open(sub_image_path, "rb") as image_file:
                            sub_base64_image = base64.b64encode(image_file.read()).decode("utf-8")
                        messages[-1]["content"].append(
                            {"type": "text", "text": f"Sub Image {sub_idx}: "}
                        )
                        messages[-1]["content"].append(
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{sub_base64_image}"}},
                        )
                        msg_imgs[-1][-1].append(sub_image_path)
                    messages[-1]["content"].append(
                        {"type": "text", "text": code_prm_suffix}
                    )
                    begin_idx += image_count
                    
                max_try = 3
                r = 0
                valid = False
                completions = []
                loaded_completions = []
                for _ in range(max_try):
                    try:
                        r = 0
                        for message in messages:
                            completion = await llm_openai_api([message], ip=self.api_address, host=cur_port)
                            completion = completion[0] if isinstance(completion, list) else completion
                            completions.append(completion)
                        for completion in completions:
                            completion = completion[0] if isinstance(completion, list) else completion
                            if "```" in completion:
                                pattern = re.compile(r'```(.*?)```', re.DOTALL)
                                matches = pattern.findall(completion)
                                if len(matches) == 1:
                                    completion = matches[0]

                            completion = _extract_judge_json(completion, 'Validity')
                            validity = int(completion['Validity'])
                            r += validity
                            valid = True
                            loaded_completions.append(completion)
                        break
                    except timeout_decorator.TimeoutError:
                        print("Reward Calculation Timeout")
                        continue
                    except Exception as e:
                        print(f"CODE_PRM: {e}, {completions}")
                        continue
                if self.avg:
                    reward = r / len(messages)
                elif r > 0:
                    reward = 1
            except Exception as e:
                print(e)
        else:
            valid = True
            if self.norm:
                reward = 0.5
            else:
                reward = 0
        if self.norm and valid:
            reward = (reward - 0.5) * 2
        
        if not valid:
            return INVALID_REWARD_VALUE
        return reward * self.weight


consistency_template = '''
You are an expert about question answering. I will provide you a solution process and a final answer to the same question. Please evaluate the Consistency between the solution process and the final anwer: If the solution process draws the same conclusion with the final answer, rate the Consistency as 1, else rate 0.
Here is the solution process and the final answer for you to evaluate:\n

#### Solution Process: 
gen_solution\n

#### Final Answer: 
gen_answer\n

### Output Format (strictly follow)

Please provide an integer score to indicate the Consistency. Output the score in a JSON dictionary with nothing else for easy processing, in this form: {"Consistency": score}.

Your Evaluation Result:
'''

class CSTORM(ORM):
    def __init__(self):
        self.rank = int(os.getenv('RANK', -1))
        self.world_size = int(os.getenv('WORLD_SIZE', 1))
        self.api_address = os.getenv('REWARD_API_ADDRESS', 'http://localhost')
        self.weight = float(os.getenv('CST_WEIGHT', 0.5))
        self.norm = bool(int(os.getenv('CST_NORM', 0)))
        self.api_port_list = list(map(int, os.getenv('QWEN_API_PORT', '8080').split(',')))
        self.loop = asyncio.get_event_loop()
    
    def __call__(self, completions, solution, **kwargs) -> List[float]:
        cur_task = self.loop.create_task(self.async_call(completions, solution, **kwargs))
        return self.loop.run_until_complete(cur_task)

    async def async_call(self, completions, solution, **kwargs) -> List[float]:
        images = kwargs.get('images', [])
        questions = kwargs.get('question', "")
        length = len(completions)
        tasks = []
        for cur_idx, (content, cur_solution, image_list, question) in enumerate(zip(completions, solution, images, questions)):
            cur_port = self.api_port_list[(self.rank * length + cur_idx) % len(self.api_port_list)]
            tasks.append(asyncio.create_task(self.evaluate(content, cur_solution, cur_port, None, question)))
        rewards = await asyncio.gather(*tasks)
        return rewards
    async def evaluate(self, cur_completion, cur_solution, cur_port, image, question) -> float:
        valid = False
        try:
            thinking = extract_thinking(cur_completion)[-500:]
            answer = extract_answer(cur_completion)
            if answer == '':
                return 0.
            prompt = consistency_template.replace("gen_solution", thinking).replace("gen_answer", answer)
            messages = [
                {
                    "role": "user", 
                    "content": [
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            max_try = 3
            outcome_r = 0
            completion = None
            for _ in range(max_try):
                try:
                    completion = await llm_openai_api(messages, ip=self.api_address, host=cur_port)
                    completion = completion[0] if isinstance(completion, list) else completion
                    if "```" in completion:
                        pattern = re.compile(r'```(.*?)```', re.DOTALL)
                        matches = pattern.findall(completion)
                        if len(matches) == 1:
                            completion = matches[0]

                    completion = _extract_judge_json(completion, 'Consistency')
                    outcome_r = int(completion['Consistency'])
                    valid = True
                    break
                except timeout_decorator.TimeoutError:
                    print("Reward Calculation Timeout")
                    continue
                except Exception as e:
                    print(f"CST_ORM: {e}, {completion}")
                    continue
        except Exception as e:
            print(e)
        if self.norm and valid:
            outcome_r = (outcome_r - 0.5) * 2
        if not valid:
            return INVALID_REWARD_VALUE

        return outcome_r * self.weight


orms['vqa_orm'] = VQAORM
orms['fmt_orm'] = FMTORM
orms['code_orm'] = CODEORM
orms['code_orm_llm'] = CODEORMLLM
orms['vqa_prm'] = VQAPRM
orms['code_prm'] = CODEPRM
orms['cst_orm'] = CSTORM
