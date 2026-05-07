from dataclasses import dataclass, field
import torch
from dataclasses import dataclass
import torch


@dataclass
class Config:
    """
    集中配置类：清理后的版本
    原来的配置太乱了，我让ai重新排列了一下
    """

    #路径配置
    
    qwen_config_path: str = "/mnt/f/AI-model/models/Qwen/Qwen3-0.6B"
    qwen_weight_path: str = "resouse/model/qwen3_0_6B_total.pth"
    train_data_path: str = '/mnt/f/AI-model/datasets/SnifferCaptain/z1-1m/z1-1m.jsonl'

    enable_save_model: bool = True
    enable_save_emb: bool = False #因为有v可以重建，这允许更低的保存成本
    model_save_path: str = 'cache'
    model_save_name: str = 'test256_mixMcrossL'
    pretrain_model_load_path:str = 'cache/model_test256_mixMcrossL.pt'
    
    #设备配置
    
    main_device: torch.device = torch.device("cuda:0")  # 默认设备，Teacher和Student都可用
    main_dtype: torch.dtype = torch.float32
    auto_case_dtype:torch.dtype = torch.float16
    enable_fp16_weight:bool = False
    optimizer: str = 'adamw'
    enable_cuda_stream: bool = False  # cuda流有nan bug，最好别用
    disable_distall_COT: bool = False
    #模型结构配置
    
    # --- 隐藏层维度 ---
    teacher_hidden_dim: int = 1024  # 这些配置应该在加载模型时自动更新，以后应该对这里进行一些修改
    student_hidden_dim: int = 256
    intermediate_size: int = 3072
    student_intermediate_size: int = 768  # 如果不同，会自动启用投影，否则不会启用投影

    # --- 注意力头配置 ---
    teacher_heads_dim: int = 128
    student_heads_dim: int = 128  # 同上
    attn_Qheads: int = 16
    student_Qheads: int = 4
    attn_KV_head: int = 8
    student_KV_heads: int = 4
    attn_dim: int = attn_Qheads * teacher_heads_dim  # num_heads * head_dim

    # --- 模型通用配置 ---
    vocab_size: int = 151936
    num_layers: int = 28  # 将在加载模型后自动更新

    # --- 投影配置 ---
    enable_train_emb_projection: bool = True  # 是否将嵌入PCA投影加入训练
    enable_intermediate_projection: bool = True  # 启用ffn激活投影 // 讲真的，我一直在怀疑这个东西的有效性，这会导致平方倍的压缩，降低模型参数量的同时可能也降低了模型容量和可解释性。QR分解正交投影矩阵会引入误差。但是目前的假设支持我们添加这个投影，甚至表现会更好，太奇怪了，我宁愿那是错的。我们必须验证
    enbale_attn_projection: bool = True  # 启用注意力头激活投影 // 以上两个选项会启用随机正交初始化的可学习投影矩阵，这会允许学生和教师完全异构，不再强制对齐任何显式结构
    create_projection_method: str = 'qr'  # 生成随机正交投影矩阵的方法
    enable_aligned_output: bool = True  # 是否对齐最终输出隐藏状态
    train_projection:bool = True #是否将投影加入训练
    enable_cross_entropy_loss:bool = False
    disable_aligned_logit:bool = False
    Alignment_methon = 'cos_sim'
    #训练超参数
    
    total_steps: int = 10000
    steps_per_epoch: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1
    mask_ratio: float = 1  # 去噪比例/我们发现ffn的激活相对稀疏，我们可以过滤掉一些无关值
    k_value: int = 512
    logits_loss_weight: float = 1
    temperature: float = 1

    
    #数据超参数
    monitor_disable = False #如果你在测试代码的可行性，在用不到监控文件内容的前提下建议关闭，否则可能塞一堆垃圾监控碎片文件到monitor文件夹
    enable_gard_checkpoint = False
    batch_size: int = 8
    num_micro_batches = 1
    max_seq_len: int = 512
    force_reload_data = False #强制重新加载数据
    load_num_samples: int = 990000  # 数据量
    memory_buffer_size: int = 144  # 在内存中预存储16 x bacth的数据 越高越好，但是小心内存溢出
    load_num_test: int = 100
    logit_counter:int = 100 #用于测试的数据量
    tokenizer_batch_size: int = 4096
    gradient_accumulation_steps: int = 16

    restart: int = 0
    cos_tmult: int = 2
    T_0: int = int(total_steps * (1 - cos_tmult) / (1 - cos_tmult**(restart+1))) + 1 if restart != 0 else total_steps
    lr_eta_min: float = 5e-6

    def __post_init__(self):
        print("✅ 配置初始化完成:")
        self.device_list = [torch.device('cuda:0') for _ in range(self.num_layers)]
        for key, value in vars(self).items():
            print(f"  - {key}: {value}")

    def get_dict(self) -> str:
        return str(vars(self))
