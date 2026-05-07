import asyncio
import json
import os
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from glob import glob
from typing import Optional

import aiohttp
import pandas as pd
from tqdm.asyncio import tqdm_asyncio


# ==================== 配置 ====================
@dataclass
class Config:
    api_base: str = "http://localhost:1234/v1"
    api_key: str = ""
    model_name: str = "local-model"
    max_concurrent: int = 8
    max_tokens: int = 2048
    max_context: int = 32768
    timeout: int = 12000
    data_dir: str = "."
    subjects: list = field(default_factory=list)
    output_file: str = "mmlu_results.json"
    seed: int = 42  # 固定随机种子，确保可复现


# ==================== MMLU Prompt ====================
def build_prompt(question: str, choices: list, subject: str) -> str:
    
    prompt = f"""The following is a multiple choice question about {subject.replace('_', ' ')}.

Question: {question}

A. {choices[0]}
B. {choices[1]}
C. {choices[2]}
D. {choices[3]}

Think step by step, then provide your final answer as a single letter (A, B, C, or D).

Answer:"""
    #print(prompt)
    return prompt


# ==================== 数据加载 ====================
def load_mmlu_data(config: Config) -> dict[str, pd.DataFrame]:
    parquet_files = glob(os.path.join(config.data_dir, "**/validation-*.parquet"), recursive=True)
    
    subjects_data = {}
    for file in parquet_files:
        subject = os.path.basename(os.path.dirname(file))
        if config.subjects and subject not in config.subjects:
            continue
        subjects_data[subject] = pd.read_parquet(file)
    
    print(f"已加载 {len(subjects_data)} 个学科")
    return subjects_data


# ==================== API 调用 ====================
async def call_api(
    session: aiohttp.ClientSession,
    config: Config,
    prompt: str,
    semaphore: asyncio.Semaphore
) -> Optional[str]:
    
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}",
    
    payload = {
        "model": config.model_name,
        "messages": [
            {"role": "user", "content": prompt}#,
            #{"role": "user", "content": "<think>\n\nI should answer the user's question now\n\n\<think>\n\nok"}
        ],
        "max_tokens": config.max_tokens,
        "temperature": 0.0,
        "seed": config.seed,  # 固定种子
    }
    
    url = f"{config.api_base}/chat/completions"
    
    try:
        async with semaphore:
            async with session.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=config.timeout)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    # --- 修复开始 ---
                    try:
                        # 安全地获取 content，防止 NoneType 错误
                        content = result.get("choices", [{}])[0].get("message", {}).get("content")
                        if content is not None:
                            return content.strip()
                        else:
                            # 如果 API 返回内容为空，打印警告并返回空字符串
                            #print(f"警告: API 返回内容为空。响应: {result}")
                            return ""
                    except (IndexError, KeyError, AttributeError) as e:
                        print(f"解析响应结构失败: {e}")
                        return ""
                    # --- 修复结束 ---
                else:
                    error_text = await response.text()
                    print(f"API错误 {response.status}: {error_text[:200]}")
                    return None
    except asyncio.TimeoutError:
        print(f"请求超时 ({config.timeout/1000}s)")
        return None
    except Exception as e:
        print(f"请求异常: {e}")
        return None


def extract_answer(response: Optional[str]) -> tuple[str, str]:
    """
    从模型响应中提取答案字母 A/B/C/D
    返回: (答案字母, 最后几行用于调试)
    """
    if response is None:
        return "X", ""
    
    response_upper = response.upper()
    
    # 获取最后几行用于调试
    lines = [l.strip() for l in response.split('\n') if l.strip()]
    last_lines = "\n".join(lines[-2:]) if len(lines) >= 2 else response
    
    # 1. 匹配 "answer is X" / "答案是X" / "final answer: X" 等格式
    patterns = [
        r'(?:ANSWER|ANSWER IS|FINAL ANSWER|THE ANSWER IS|正确答案|答案是|答案)[:\s]*([ABCD])\b',
        r'\b([ABCD])\s*(?:IS CORRECT|是正确的|IS THE ANSWER)',
        r'\bANSWER[:\s]*([ABCD])\b',
    ]
    
    for pattern in patterns:
        matches = list(re.finditer(pattern, response_upper))
        if matches:
            return matches[-1].group(1), last_lines
    
    # 2. 匹配最后一行
    if lines:
        last_line = lines[-1].upper()
        if re.match(r'^[ABCD]$', last_line):
            return last_line, last_lines
        match = re.search(r'\b([ABCD])\b', last_line)
        if match:
            return match.group(1), last_lines
    
    # 3. 匹配整个响应中最后一个 A/B/C/D
    matches = list(re.finditer(r'\b([ABCD])\b', response_upper))
    if matches:
        return matches[-1].group(1), last_lines
    
    return "X", last_lines


# ==================== 评估流程 ====================
async def evaluate_subject(
    session: aiohttp.ClientSession,
    config: Config,
    subject: str,
    df: pd.DataFrame,
    semaphore: asyncio.Semaphore
) -> dict:
    
    tasks = []
    questions_data = []
    
    for idx, row in df.iterrows():
        prompt = build_prompt(row["question"], row["choices"], subject)
        
        if len(prompt) > config.max_context:
            print(f"警告: {subject} 第{idx}题超出上下文限制，跳过")
            continue
        
        tasks.append(call_api(session, config, prompt, semaphore))
        questions_data.append({
            "question": row["question"],
            "choices": row["choices"],
            "correct_answer": row["answer"],
        })
    
    responses = await tqdm_asyncio.gather(
        *tasks, 
        desc=f"评估 {subject}", 
        leave=False
    )
    
    results = []
    correct_count = 0
    
    for i, response in enumerate(responses):
        model_answer, last_lines = extract_answer(response)
        correct_idx = questions_data[i]["correct_answer"]
        
        if isinstance(correct_idx, int):
            correct_letter = "ABCD"[correct_idx]
        else:
            correct_letter = str(correct_idx).upper()
        
        is_correct = (model_answer == correct_letter)
        if is_correct:
            correct_count += 1
        
        results.append({
            "question_index": i,
            "model_answer": model_answer,
            "correct_answer": correct_letter,
            "is_correct": is_correct,
            "model_response_last": last_lines,  # 只保存最后几行
        })
    
    accuracy = correct_count / len(results) if results else 0.0
    
    return {
        "subject": subject,
        "total_questions": len(results),
        "correct_count": correct_count,
        "accuracy": accuracy,
        "details": results,
    }


async def run_evaluation(config: Config):
    subjects_data = load_mmlu_data(config)
    
    if not subjects_data:
        print("未找到任何数据!")
        return
    
    semaphore = asyncio.Semaphore(config.max_concurrent)
    connector = aiohttp.TCPConnector(limit=config.max_concurrent * 2)
    
    async with aiohttp.ClientSession(connector=connector) as session:
        all_results = []
        
        for subject, df in subjects_data.items():
            result = await evaluate_subject(session, config, subject, df, semaphore)
            all_results.append(result)
            print(f"  {subject}: {result['accuracy']:.2%} ({result['correct_count']}/{result['total_questions']})")
    
    total_correct = sum(r["correct_count"] for r in all_results)
    total_questions = sum(r["total_questions"] for r in all_results)
    overall_accuracy = total_correct / total_questions if total_questions > 0 else 0.0
    
    output = {
        "metadata": {
            "model": config.model_name,
            "api_base": config.api_base,
            "evaluated_at": datetime.now().isoformat(),
            "config": asdict(config),
        },
        "overall": {
            "total_questions": total_questions,
            "correct_count": total_correct,
            "accuracy": overall_accuracy,
        },
        "subjects": {r["subject"]: {
            "accuracy": r["accuracy"],
            "correct_count": r["correct_count"],
            "total_questions": r["total_questions"],
        } for r in all_results},
        "details": all_results,
    }
    
    with open(config.output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*50}")
    print(f"评估完成!")
    print(f"总体准确率: {overall_accuracy:.2%} ({total_correct}/{total_questions})")
    print(f"结果已保存到: {config.output_file}")


def main():
    config = Config(
        api_base="http://localhost:1234/v1",
        api_key="",
        model_name="/mnt/f/AI-model/hub/okwinds/Qwen3-4B-Instruct-2507-Int4-W4A16",
        max_concurrent=48,
        max_tokens=1024,
        data_dir=r"F:\AI-model\datasets\cais\mmlu",
        #subjects=["all"],
        timeout=60000,
        output_file="mmlu_results_qwen3_180M_fp8kv_think-m.json",#E:\py_obj\具身人工智能项目\模型压缩项目\mmlu_resultsqwen3_4B_int4.json
        seed=42,
    )
    
    asyncio.run(run_evaluation(config))


if __name__ == "__main__":
    main()
