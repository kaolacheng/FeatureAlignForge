
from src.tool.test_generation import test
import torch
import torch.nn.functional as F

from src.trainer.Trainer import trainer
from src.config.Config import Config
from src.model_loader.Qwen3_Model import Qwen3_Model
from transformers import AutoConfig
from torch.profiler import profile,ProfilerActivity,tensorboard_trace_handler
"""
if __name__ == '__main__':
    path = '/mnt/f/AI-model/models/Qwen/Qwen3-0.6B'
    model_config = AutoConfig.from_pretrained(path)
    config = Config()
    model = Qwen3_Model(model_config,device_list=config.device_list)
    model.load_from_safetensors(path)
    torch.save(model.state_dict(),f='resouse/model/qwen3_0_6B_total.pth')
    print('保存成功')
    pass
"""

if __name__ == '__main__':
    trainer_test = trainer()
    trainer_test.load_teacher()
    
    v,emb_w = trainer_test.trans_embedding_pca()
    #print(v.shape,emb_w.shape)
    trainer_test.init_student(v=v,compressed=emb_w)
    trainer_test.load_data()
    log_dir = 'cache/log/'
    #with profile(
    #    activities=[ProfilerActivity.CUDA],
    #    record_shapes=True,
    #    profile_memory=True,
    #    with_flops=True,
    #    on_trace_ready=tensorboard_trace_handler(log_dir)   
    #) as prof:
    #trainer_test.warm_up()
    #trainer_test.init_pipeline_executor()
    #try:
    trainer_test.train()
    #except Exception as e:
    #    print(e)
    #    trainer_test.print_gpu_memory_topk()
"""
if __name__ == "__main__":
    trainer_test = test()
    trainer_test.load_teacher()
    v, emb_w = trainer_test.trans_embedding_pca()
    trainer_test.init_student(v=v, compressed=emb_w)
    fp16 = torch.float16
    device = trainer_test.student.main_device
    
    # ==================== 嵌入结构测试 ====================
    print("=" * 50)
    print("嵌入结构测试")
    print("=" * 50)
    
    nihao = '你好'
    tokenid = trainer_test.teacher.tokenizer.encode(nihao)
    emb1 = trainer_test.teacher.embed_tokens(torch.tensor(tokenid, device=device))
    
    logits1 = emb1 @ trainer_test.teacher.embed_tokens.weight.T
    logits2 = emb1 @ trainer_test.student.v.to(fp16) @ trainer_test.student.v.T.to(fp16) @ trainer_test.teacher.embed_tokens.weight.T
    
    _, indices1 = torch.topk(logits1, k=20, dim=-1)
    _, indices2 = torch.topk(logits2, k=20, dim=-1)
    
    decode_test1 = trainer_test.teacher.tokenizer.decode(indices1[0])
    decode_test2 = trainer_test.teacher.tokenizer.decode(indices2[0])
    
    print(f"教师嵌入解码: {decode_test1}")
    print(f"学生嵌入解码: {decode_test2}")
    print("=" * 50)
    
    # ==================== 采样参数 ====================
    max_new_tokens = 200
    top_k = 5
    top_p = 0.9
    temperature = 0.6
    repetition_penalty = 1.0
    
    # ==================== 交互式对比测试 ====================
    prompt = ""
<|im_start|>user
能否给我提供一个关于贞德生平的维基百科链接？
<|im_end|>
<|im_start|>assistant
<think>
""
    input_ids = trainer_test.teacher.tokenizer.encode(
        prompt,
        return_tensors='pt',
        add_special_tokens=False
    )
    input_ids = input_ids.to(device)
    
    def sample_token(logits, generated_ids, top_k, top_p, temperature, repetition_penalty):

        # 重复惩罚
        if repetition_penalty != 1.0:
            for token_id in generated_ids:
                logits[token_id] /= repetition_penalty
        
        # Temperature
        logits = logits / temperature
        
        # Top-k 过滤
        if top_k > 0:
            top_k_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_top_k = top_k_logits[-1]
            logits[logits < min_top_k] = float('-inf')
        
        # Top-p (nucleus) 过滤
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
        
        # 采样
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        return next_token
    
    # ==================== 教师模型流式生成 ====================
    print("-" * 50)
    print("[教师生成]: ", end="", flush=True)
    teacher_input_ids = input_ids.clone()
    with torch.no_grad():
        for _ in range(int(max_new_tokens/10)):
            teacher_logits = trainer_test.teacher(teacher_input_ids)
            teacher_last_logits = teacher_logits[0, -1, :].clone()
            
            next_token = sample_token(
                teacher_last_logits,
                teacher_input_ids[0].tolist(),
                top_k, top_p, temperature, repetition_penalty
            )
            
            teacher_input_ids = torch.cat([teacher_input_ids, next_token.unsqueeze(0)], dim=-1)
            print(trainer_test.teacher.tokenizer.decode(next_token), end="", flush=True)
    
    print()
    print("-" * 50)
    
    # ==================== 学生模型流式生成 ====================
    print("[学生生成]: ", end="", flush=True)
    student_input_ids = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_embeddings = trainer_test.teacher.embed_tokens(student_input_ids)
            student_output = trainer_test.student(input_embeddings.to(torch.float))
            student_logits = student_output.to(fp16) @ trainer_test.teacher.embed_tokens.weight.T
            student_last_logits = student_logits[0, -1, :].clone()
            
            next_token = sample_token(
                student_last_logits,
                student_input_ids[0].tolist(),
                top_k, top_p, temperature, repetition_penalty
            )
            
            student_input_ids = torch.cat([student_input_ids, next_token.unsqueeze(0)], dim=-1)
            print(trainer_test.teacher.tokenizer.decode(next_token), end="", flush=True)
    
    print()
    print("-" * 50)
    print("=" * 50)
"""