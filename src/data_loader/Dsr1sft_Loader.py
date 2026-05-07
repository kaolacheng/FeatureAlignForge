#加载deepseek-r1sft微调数据的类
import torch
import tqdm
from src.model_loader.Qwen3_Model import Qwen3_Model
from src.config.Config import Config
import re
def remove_between(text: str, start: str, end: str, enable: bool = True, keep_markers: bool = True) -> str:
    """
    移除文本中 start 和 end 标记之间的内容。
    
    Args:
        text: 原始文本
        start: 起始标记
        end: 结束标记
        enable: 是否启用移除功能，False 时原样返回
        keep_markers: 是否保留标记本身，True 时只移除标记间内容
    
    Returns:
        处理后的文本
    """
    if not enable:
        return text
    
    if keep_markers:
        # 保留标记，只移除中间内容
        pattern = r'(' + re.escape(start) + r').*?(' + re.escape(end) + r')'
        return re.sub(pattern, r'\1\2', text, flags=re.DOTALL)
    else:
        # 移除标记和中间内容（原行为）
        pattern = re.escape(start) + r'.*?' + re.escape(end)
        return re.sub(pattern, '', text, flags=re.DOTALL)

class dsr1_data_loader():
    def __init__(self,config:Config,org_model:Qwen3_Model):

        self.qwen3_model = org_model
        self.config = config
    def load(self):
        import json
        
        samples = []
        with open(self.config.train_data_path, 'r', encoding='utf-8') as f:
            with tqdm.tqdm(total=self.config.load_num_samples, desc="Reading samples") as pbar:
                i = 0
                for line in f:
                    if line.strip():
                        if i == self.config.load_num_samples:
                            break
                        else:
                            i += 1
                        data = json.loads(line)
                        instruction = data.get('instruction', '')
                        input_text = data.get('input', '')
                        output_text = data.get('output', '')
                        output_text = remove_between(output_text,start='<think>',end='</think>',enable=self.config.disable_distall_COT) #三重否定吓哭了
                        samples.append([
                            {"role": "user", "content": f"{instruction}\n{input_text}"},
                            {"role": "assistant", "content": output_text}
                        ])
                        pbar.update(1)
        
        # ==================== 划分训练集和测试集 ====================
        num_test = getattr(self.config, 'load_num_test', 100)
        num_total = len(samples)
        #num_train = num_total - num_test
        
        # 使用 torch 生成随机排列索引
        perm = torch.randperm(num_total)
        test_indices = set(perm[:num_test].tolist())
        
        # 分离样本
        train_samples = [samples[i] for i in range(num_total) if i not in test_indices]
        test_samples = [samples[i] for i in range(num_total) if i in test_indices]
        
        print(f"📊 数据划分: 训练集 {len(train_samples)} 样本, 测试集 {len(test_samples)} 样本")
        
        # ==================== Tokenization 函数 ====================
        def tokenize_samples(sample_list, desc_prefix):
            batch_size = self.config.tokenizer_batch_size
            max_len = self.config.max_seq_len
            all_token_ids = []
            pad_token_id = self.qwen3_model.tokenizer.pad_token_id or 0
            
            print(f"🔨 开始 Tokenization {desc_prefix} (Max Len: {max_len})...")
            with tqdm.tqdm(total=len(sample_list) // batch_size + 1, desc=f"Tokenizing {desc_prefix}") as pbar:
                for i in range(0, len(sample_list), batch_size):
                    batch_samples = sample_list[i:i+batch_size]
                    encoding = self.qwen3_model.tokenizer.apply_chat_template(
                        batch_samples, tokenize=True, add_generation_prompt=False,
                        return_tensors='pt', padding=True, truncation=True, max_length=max_len
                    )
                    tokenized_batch = encoding#.input_ids
                    
                    if tokenized_batch.shape[1] < max_len:
                        padding = torch.full(
                            (tokenized_batch.shape[0], max_len - tokenized_batch.shape[1]), 
                            pad_token_id, 
                            dtype=tokenized_batch.dtype
                        )
                        tokenized_batch = torch.cat([tokenized_batch, padding], dim=1)
                    elif tokenized_batch.shape[1] > max_len:
                        tokenized_batch = tokenized_batch[:, :max_len]
                        
                    all_token_ids.append(tokenized_batch)
                    pbar.update(1)
            
            result = torch.cat(all_token_ids, dim=0).to(device=torch.device('cpu'), dtype=torch.int32)
            print(f"✅ {desc_prefix}数据加载完成：{result.shape}")
            return result
        
        # ==================== 执行 Tokenization ====================

        self.train_data = tokenize_samples(train_samples, "训练集")
        self.test_data = tokenize_samples(test_samples, "测试集")