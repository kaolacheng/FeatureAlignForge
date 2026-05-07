#加载deepseek-r1sft微调数据的类
import torch
import tqdm
from src.model_loader.Qwen3_Model import Qwen3_Model
from src.config.Config import Config
import re
from src.data_loader.Dsr1sft_Loader import remove_between
import json
import os
class z1_1m_data_loader():
    def __init__(self,config:Config,org_model:Qwen3_Model):

        self.qwen3_model = org_model
        self.config = config
    def load_from_row(self):
        samples = []
        if os.path.exists('cache/z1_1m.pt') and not self.config.force_reload_data:
            self.load()
            return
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
                        sample = data.get('conversations', '')
                        """
                        结构:
                        {
                            'token_count':...,
                            'conversations:[
                                {
                                    'role:'assistant/user',
                                    'content':xxx...
                                }    
                            ]
                        },
                        """
                        for output in sample:
                            if output['role'] == 'assistant':
                                output['content'] = remove_between(output['content'],start='<think>',end='</think>',enable=self.config.disable_distall_COT) #三重否定吓哭了
                        samples.append(sample)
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
        self.save()
    def save(self):
        """保存到 cache/z1_1m.pt"""
        import os
        save_path = 'cache/z1_1m.pt'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        torch.save({
            'train_data': self.train_data,
            'test_data': self.test_data,
        }, save_path)
        print(f"已保存到 {save_path}")

    def load(self):
        """从 cache/z1_1m.pt 加载"""
        save_path = 'cache/z1_1m.pt'
        
        data = torch.load(save_path, weights_only=False)
        self.train_data = data['train_data'][:,:self.config.max_seq_len]
        self.test_data = data['test_data'][:,:self.config.max_seq_len]
        print(f"已加载: 训练集 {self.train_data.shape}, 测试集 {self.test_data.shape}")