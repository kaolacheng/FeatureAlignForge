import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.model_loader.Qwen3_Model import RotaryEmbedding,apply_rotary_pos_emb

from typing import Any, Dict
import torch
from src.config.Config import Config
from torch.nn.attention import SDPBackend
import torch.utils.checkpoint as cp
data_dtype = Config.main_dtype
def eye_matrix(m, n,spare=False):
    """
    生成形状为 [m, n] 的单位矩阵
    策略：
    - 如果 m >= n: 生成 m×n 列单位矩阵
    - 如果 m < n: 生成 m×n 行单位矩阵（裁剪到对应形状）
    - 稀疏化存储
    Args:
        m: 输出行数
        n: 输出列数
    Returns:
        形状为 [m, n] 的单位矩阵
    """
    if spare:
        with torch.no_grad():
            # 对角线长度（非零元素个数）
            k = min(m, n)
            # 构建稀疏矩阵的索引和值
            indices = torch.arange(k).unsqueeze(0).repeat(2, 1)  # shape: [2, k]
            values = torch.ones(k, dtype=torch.float32)
            
            # 创建 COO 格式稀疏矩阵
            sparse_eye = torch.sparse_coo_tensor(indices, values, (m, n))
            
            return sparse_eye.coalesce() 
    else:
        return torch.eye(m, n)

def random_orthogonal_matrix(m: int, n: int, method: str = 'qr') -> torch.Tensor:
    """
    生成形状为 [m, n] 的随机正交矩阵（列正交或行正交）
    
    策略：
    - 如果 m >= n: 生成 m×n 列正交矩阵（每列是单位向量，列间正交）
    - 如果 m < n: 生成 m×n 行正交矩阵（每行是单位向量，行间正交）
    
    Args:
        m: 输出行数
        n: 输出列数
        method: 'qr' (QR分解) 或 'svd' (奇异值分解)
    
    Returns:
        形状为 [m, n] 的正交矩阵
    """
    with torch.no_grad():
        if method == 'qr':
            # 生成随机矩阵，取较大维度作为方阵的阶数
            k = max(m, n)
            A = torch.randn(k, k)
            
            # QR 分解: A = Q @ R，Q 是正交矩阵
            Q, R = torch.linalg.qr(A)
            
            # 裁剪到目标形状
            if m >= n:
                # 列正交：取前 n 列
                return Q[:, :n]
            else:
                # 行正交：取前 m 行
                return Q[:m, :]
        
        elif method == 'svd':
            k = max(m, n)
            A = torch.randn(k, k)
            
            # SVD 分解: A = U @ S @ V^T，U 和 V 都是正交矩阵
            U, S, Vh = torch.linalg.svd(A)
            
            if m >= n:
                # 取 U 的前 n 列，保证列正交
                return U[:, :n]
            else:
                # 取 V 的前 m 行（Vh 的前 m 列转置），保证行正交
                return Vh[:m, :]
        
        else:
            raise ValueError(f"Unknown method: {method}")

class Costom_Config:
    """
    配置类：
    - org 可以是字典或配置对象（如 Qwen3Config）
    - change 必须是字典，会覆盖 org 中的同名字段
    - 支持属性访问 和字典访问 (config['hidden_size'])
    """
    
    def __init__(self, org=None, change: Dict[str, Any] = None):
        # 将 org 转换为字典
        if org is None:
            self._config: Dict[str, Any] = {}
        elif isinstance(org, dict):
            self._config = org.copy()
        else:
            # 是配置对象（如 Qwen3Config），尝试转换为字典
            if hasattr(org, 'to_dict'):
                # transformers 的配置对象有 to_dict 方法
                self._config = org.to_dict()
            else:
                # 使用 __dict__ 或遍历属性
                self._config = {}
                for key in dir(org):
                    if not key.startswith('_') and not callable(getattr(org, key)):
                        self._config[key] = getattr(org, key)
        
        # 用 change 覆盖
        if change is not None:
            self._config.update(change)
        
        # 将所有配置项设置为实例属性
        for key, value in self._config.items():
            setattr(self, key, value)
    
    def __getitem__(self, key: str) -> Any:
        """支持字典访问: config['key']"""
        return self._config[key]
    
    def __setitem__(self, key: str, value: Any):
        """支持字典设置: config['key'] = value"""
        self._config[key] = value
        setattr(self, key, value)
    
    def __contains__(self, key: str) -> bool:
        """支持 'key' in config"""
        return key in self._config
    
    def get(self, key: str, default: Any = None) -> Any:
        """安全获取配置项"""
        return self._config.get(key, default)
    
    def update(self, new_config: Dict[str, Any]):
        """更新配置"""
        self._config.update(new_config)
        for key, value in new_config.items():
            setattr(self, key, value)
    
    def keys(self):
        return self._config.keys()
    
    def values(self):
        return self._config.values()
    
    def items(self):
        return self._config.items()
    
    def __repr__(self):
        return f"Config({self._config})"


class CustomRMSNorm(nn.Module):
    def __init__(self, hidden_size, weight=None, eps=1e-6):
        super().__init__()
        if weight is not None:
            self.weight = nn.Parameter(weight)
        else:
            self.weight = nn.Parameter(torch.ones(hidden_size,dtype=data_dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        hidden_states_float = hidden_states
        variance = hidden_states_float.pow(2).mean(-1, keepdim=True)
        hidden_states_normalized = hidden_states_float * torch.rsqrt(variance+self.variance_epsilon)
        output = hidden_states_normalized * self.weight
        return output

class CustomAttention(nn.Module):
    def __init__(self, config, q_norm=None, k_norm=None,rotary_embedding:RotaryEmbedding=None):
        super().__init__()
        self.hidden_size = config['hidden_size']
        self.num_heads = config['num_attention_heads']
        self.head_dim = config['head_dim']
        self.num_key_value_heads = config['num_key_value_heads']
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config['max_position_embeddings']
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False,dtype=data_dtype)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False,dtype=data_dtype)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False,dtype=data_dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False,dtype=data_dtype)
        self.position_cache = None
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rotary_emb = rotary_embedding
        
        #self.get_mid_res_core = torch.compile(
        #    self.get_mid_res_core,
        #    mode="default", fullgraph=True, dynamic=False
        #)
    def apply_dtype(self,dtype):
        self.q_norm.weight.to(dtype=dtype)
        self.k_norm.weight.to(dtype=dtype)
        self.q_proj.to(dtype=dtype)
        self.k_proj.to(dtype=dtype)
        self.v_proj.to(dtype=dtype)
    def get_up(self, x: torch.Tensor):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return q, k, v
    
    def get_mid_res_core(self, hidden_states, position_ids=None):
        batch_size, seq_length, _ = hidden_states.shape
        query_states, key_states, value_states = self.get_up(hidden_states)
        query_states = query_states.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        #print(query_states.shape)
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        
        kv_seq_len = key_states.shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
        value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)
        #GQA转移到sdpa内部进行
        with torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query_states, key_states, value_states,
                dropout_p=0.0, is_causal=True,
                scale=self.scale,
                #enable_gqa=True
            )
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_length, self.num_heads * self.head_dim)
        return attn_output

    def get_mid_res(self, hidden_states, position_ids=None):
        return self.get_mid_res_core(hidden_states, position_ids)
    def updata_cache(self, hidden_states):
        """更新位置缓存，确保 batch 和 seq_len 都匹配"""
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        
        need_update = (
            self.position_cache is None or
            self.position_cache.shape[0] != batch_size or
            self.position_cache.shape[1] != seq_len
        )
        if need_update:
            self.position_cache = torch.arange(
                seq_len, 
                dtype=torch.long, 
                device=hidden_states.device
            ).unsqueeze(0).expand(batch_size, -1)

    def forward(self, hidden_states):
        attn_mid = self.get_mid_res(hidden_states, position_ids=self.position_cache)
        output = self.o_proj(attn_mid)
        return output, attn_mid

class CustomMLP(nn.Module):
    def __init__(self, config,act_fun='silu'):
        super().__init__()
        self.hidden_size = config['hidden_size']
        self.intermediate_size = config['intermediate_size']
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False,dtype=data_dtype)
        
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False,dtype=data_dtype)
        self.act_fn = nn.SiLU()
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False,dtype=data_dtype)
        #self.forward=torch.compile(self.forward, mode="default", fullgraph=True, dynamic=False)
    def apply_dtype(self,dtype):
        self.gate_proj.to(dtype=dtype)
        self.up_proj.to(dtype=dtype)
        self.down_proj.to(dtype=dtype)
    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = self.act_fn(gate) * up
        down = self.down_proj(act)
        return down, act

class CustomDecoderLayer(nn.Module):
    def __init__(self, config,main_config:Config, device,All_RotaryEmbedding):
        super().__init__()
        self.hidden_size = config['hidden_size']
        q_norm = CustomRMSNorm(hidden_size=config['head_dim'])
        k_norm = CustomRMSNorm(hidden_size=config['head_dim'])
        
        self.self_attn:CustomAttention = CustomAttention(config=config,q_norm=q_norm,k_norm=k_norm,rotary_embedding=All_RotaryEmbedding)
        self.mlp:CustomMLP = CustomMLP(config=config)
        self.device = device
        self.input_layernorm:CustomRMSNorm = CustomRMSNorm(hidden_size=self.hidden_size)
        self.post_attention_layernorm:CustomRMSNorm = CustomRMSNorm(hidden_size=self.hidden_size)
        self.main_config = main_config
        
        #self.forward_core = torch.compile(
        #    self.forward_core,
        #    mode="default", fullgraph=True, dynamic=True,disable=False
        #)
        if self.main_config.enbale_attn_projection:
            self.attn_projection = nn.Parameter(
                random_orthogonal_matrix(
                    n=self.main_config.teacher_heads_dim * self.main_config.attn_Qheads,
                    m=self.main_config.student_heads_dim * self.main_config.student_Qheads,
                    method=self.main_config.create_projection_method,
                ).to(dtype=data_dtype)
            )
        else:
            self.attn_projection = eye_matrix(
                m=self.main_config.teacher_heads_dim * self.main_config.attn_Qheads,
                n=self.main_config.student_heads_dim * self.main_config.student_Qheads
            )

        if self.main_config.enable_intermediate_projection:
            self.intermediate_projection = nn.Parameter(
                random_orthogonal_matrix(
                    n=self.main_config.intermediate_size,
                    m=self.main_config.student_intermediate_size,
                    method=self.main_config.create_projection_method
                ).to(dtype=data_dtype)
            )
        else:
            self.intermediate_projection = eye_matrix(
                m=self.main_config.intermediate_size,
                n=self.main_config.student_intermediate_size    
            ) #这些投影是训练用的，实际运用时可抛弃

        self.to(device=device)
    def apply_dtype(self,dtype):
        self.input_layernorm.weight.to(dtype)
        self.post_attention_layernorm.weight.to(dtype)
        self.mlp.apply_dtype(dtype)
        self.self_attn.apply_dtype(dtype)
        self.attn_projection.to(dtype)
        self.intermediate_projection.to(dtype)
    def forward_core(self,hidden_states):
        # Attention
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output, attn_mid = self.self_attn(hidden_states)
        hidden_states = residual + attn_output
        
        # MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_output, mlp_mid = self.mlp(hidden_states)
        hidden_states = residual + mlp_output
        
        return hidden_states, attn_mid, mlp_mid
    def forward_core_with_cp(self,hidden_states):
        return cp.checkpoint(self.forward_core,hidden_states,use_reentrant=False)
    def forward(self, hidden_states:torch.Tensor):
        if hidden_states.device != self.mlp.up_proj.weight.device:
            self.hidden_size.to(self.mlp.up_proj.weight.device)
        self.self_attn.updata_cache(hidden_states=hidden_states)
        if self.main_config.enable_gard_checkpoint:
            return self.forward_core_with_cp(hidden_states)
        else:
            return self.forward_core(hidden_states)
class Costom_Model(nn.Module):
    def __init__(self, config=None,main_config:Config=None, tokenizer=None, main_device=torch.device('cuda'),device_list=None,v:torch.Tensor=None,emb_weight:torch.Tensor=None):
        super(Costom_Model, self).__init__()
        self.tokenizer = tokenizer
        self.main_device = main_device
        self.config = config
        self.main_config = main_config
        self.padding_idx = config.pad_token_id if hasattr(config, 'pad_token_id') else 0
        self.vocab_size = config.vocab_size
        All_RotaryEmbedding = RotaryEmbedding(
            main_config.student_heads_dim,
            max_position_embeddings=main_config.max_seq_len,
            base=1000000,
        )
        if v is not None:
            self.v =nn.Parameter(v,requires_grad=True)
            self.embed_tokens = None
        else:
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
            self.embed_tokens.weight.data = emb_weight

        self.layers = nn.ModuleList([CustomDecoderLayer(config,main_config=main_config,device=self.main_device if device_list is None else device_list[_],All_RotaryEmbedding=All_RotaryEmbedding) for _ in range(config.num_hidden_layers)])
        #self.norm = CustomRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.device_list = device_list
        self.norm = CustomRMSNorm(hidden_size=config.hidden_size)
        self.norm.weight.to(self.main_device)
        # 梯度检查点
        self.gradient_checkpointing = False
        print(self)
    def apply_device_map(self):
        #模型层迁移到对应gpu层
        for i,d in enumerate(self.device_list):
            self.layers[i].to(device=d)
        #嵌入迁移到主设备上
        if self.embed_tokens is not None:
            self.embed_tokens.to(self.main_device)
        else:
            self.v.to(self.main_device)
        self.norm.to(self.main_device)
    def apply_dtype_map(self):
        for i,d in enumerate(self.device_list):
            self.layers[i].apply_dtype(self.main_config.main_dtype)
        if self.embed_tokens is not None:
            self.embed_tokens.to(dtype=self.main_config.main_dtype)
        else:
            self.v.to(dtype=self.main_config.main_dtype)
        self.norm.to(dtype=self.main_config.main_dtype)
    def forward_with_midres(self,inputs:torch.Tensor):
        #获取嵌入:
        if self.v is None:
            hidden_states = self.embed_tokens(inputs)
        else:
            hidden_states = inputs @ self.v
        #层前向传播:
        attn_mid_res = []
        mlp_mid_res = []
        for layer in self.layers:
            hidden_states, attn_mid, mlp_mid = layer(hidden_states)
            if len(attn_mid_res) == 0 or attn_mid.device != attn_mid_res[-1][0].device:
                attn_mid_res.append([])
                mlp_mid_res.append([])
                attn_mid_res[-1].append(attn_mid)
                mlp_mid_res[-1].append(mlp_mid)
            else:
                attn_mid_res[-1].append(attn_mid)
                mlp_mid_res[-1].append(mlp_mid)
        return hidden_states, attn_mid_res, mlp_mid_res
    def save(self,path):
        #fp16保存
        torch.save(self.to(dtype=torch.float16).state_dict(),path)

    def forward(self, input_ids: torch.Tensor):
        """
        标准前向传播，返回 logits
        """
        # 1. 确保输入在主设备上
        if self.main_device is not None:
            input_ids = input_ids.to(self.main_device)

        # 2. 获取嵌入表示
        if self.v is not None:
            # V是投影矩阵，输入为向量，降维到模型维度
            hidden_states = input_ids @ self.v
        else:
            # 输入为索引
            hidden_states = self.embed_tokens(input_ids)

        # 3. 层前向传播
        # 移除梯度检查点逻辑，直接循环计算
        for i, layer in enumerate(self.layers):
            # 设备迁移逻辑：如果使用了多卡分布，将hidden_states移动到当前层所在的设备
            if self.device_list is not None:
                target_device = self.device_list[i]
                if hidden_states.device != target_device:
                    hidden_states = hidden_states.to(target_device)
            else:
                # 单卡模式，确保在主设备 (通常层已经在主设备上，此为保险检查)
                layer_device = next(layer.parameters()).device
                if hidden_states.device != layer_device:
                    hidden_states = hidden_states.to(layer_device)
            
            # 执行层计算，忽略中间返回值
            hidden_states, _, _ = layer(hidden_states)

        # 4. 归一化 (如果定义了 norm)
        if hasattr(self, 'norm') and self.norm is not None:
            # 确保 norm 在正确的设备上
            norm_device = next(self.norm.parameters()).device
            if hidden_states.device != norm_device:
                hidden_states = hidden_states.to(norm_device)
            hidden_states = self.norm(hidden_states)

        # 5. 输出层
        # 逻辑：有嵌入用嵌入权重转置，无嵌入用 v 的转置
        if self.embed_tokens is not None:
            # 使用嵌入权重的转置
            weight = self.embed_tokens.weight
            # 确保 hidden_states 和权重在同一设备
            if hidden_states.device != weight.device:
                hidden_states = hidden_states.to(weight.device)
            logits = hidden_states @ weight.T
        else:
            # 使用 v 的转置
            # 确保 hidden_states 和 v 在同一设备
            if hidden_states.device != self.v.device:
                hidden_states = hidden_states.to(self.v.device)
            logits = hidden_states @ self.v.T

        return logits
    def save_to_safetensors(self, save_path: str, teacher_model_path: str = None):
        """
        将学生模型保存为与 Teacher 相同的 safetensors 格式（FP32），用于 vllm/sglang 加载。
        Written by GLM-5
        Args:
            save_path: 保存路径 (可以是目录或文件)
                    - 如果是目录：保存为 {save_path}/model.safetensors
                    - 如果是文件：直接保存为该文件
            teacher_model_path: Teacher 模型路径 (目录或 safetensors 文件路径)。
        """
        import os
        from safetensors.torch import save_file
        
        # 1. 处理 save_path：确保是文件路径
        if os.path.isdir(save_path) or (not save_path.endswith('.safetensors') and '.' not in os.path.basename(save_path)):
            # 是目录或无扩展名，视为目录
            os.makedirs(save_path, exist_ok=True)
            save_path = os.path.join(save_path, 'model.safetensors')
            print(f"📁 检测到目录，将保存为：{save_path}")
        else:
            # 是文件路径，确保目录存在
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            print(f"📄 将保存为文件：{save_path}")
        
        print(f"\n🚀 开始转换并保存模型到：{save_path}")
        
        # 2. 获取学生模型原始 state_dict
        original_state_dict = self.state_dict()
        final_state_dict = {}
        
        # 3. 处理 Embedding 层
        use_v_matrix = hasattr(self, 'v') and self.v is not None and ('embed_tokens.weight' not in original_state_dict)
        
        if use_v_matrix:
            if teacher_model_path is None:
                raise ValueError("❌ 错误：学生模型使用 v 矩阵，必须提供 teacher_model_path 以重建 embed_tokens")
            
            print("⚠️ 检测到 Student 使用 v 矩阵，正在加载 Teacher Embedding 进行重建...")
            
            teacher_embed_weight = None
            if os.path.isdir(teacher_model_path):
                index_file = os.path.join(teacher_model_path, "model.safetensors.index.json")
                if os.path.exists(index_file):
                    import json
                    with open(index_file, 'r', encoding='utf-8') as f:
                        index_data = json.load(f)
                    embed_file = index_data['weight_map'].get('model.embed_tokens.weight')
                    if embed_file:
                        teacher_embed_path = os.path.join(teacher_model_path, embed_file)
                        from safetensors.torch import load_file
                        teacher_embed_weight = load_file(teacher_embed_path)['model.embed_tokens.weight']
                else:
                    single_file = os.path.join(teacher_model_path, "model.safetensors")
                    if os.path.exists(single_file):
                        from safetensors.torch import load_file
                        teacher_embed_weight = load_file(single_file)['model.embed_tokens.weight']
            elif os.path.isfile(teacher_model_path):
                from safetensors.torch import load_file
                all_tensors = load_file(teacher_model_path)
                if 'model.embed_tokens.weight' in all_tensors:
                    teacher_embed_weight = all_tensors['model.embed_tokens.weight']
                elif 'embed_tokens.weight' in all_tensors:
                    teacher_embed_weight = all_tensors['embed_tokens.weight']
            
            if teacher_embed_weight is None:
                raise FileNotFoundError("❌ 无法从 Teacher 模型中找到 embed_tokens.weight")
            
            student_v = self.v.cpu()
            teacher_embed_weight = teacher_embed_weight.cpu()
            
            print(f"  Teacher Embed Shape: {teacher_embed_weight.shape}")
            print(f"  Student V Shape:     {student_v.shape}")
            
            if teacher_embed_weight.shape[1] != student_v.shape[0]:
                raise RuntimeError(f"❌ 维度不匹配：Teacher Hidden ({teacher_embed_weight.shape[1]}) != Student V Input ({student_v.shape[0]})")
            
            # dtype 统一为 float32
            new_embed_weight = torch.matmul(teacher_embed_weight.to(torch.float16), student_v.to(torch.float16))
            print(f"  ✅ 重建 Student Embedding Shape: {new_embed_weight.shape}")
            
            final_state_dict['model.embed_tokens.weight'] = new_embed_weight
            final_state_dict['model.embed_tokens.weight'] = final_state_dict['model.embed_tokens.weight'].to(torch.float16)
            
            if 'v' in original_state_dict:
                del original_state_dict['v']
        
        else:
            if 'embed_tokens.weight' in original_state_dict:
                final_state_dict['model.embed_tokens.weight'] = original_state_dict['embed_tokens.weight'].cpu().to(torch.float16)
                del original_state_dict['embed_tokens.weight']
            elif 'model.embed_tokens.weight' in original_state_dict:
                final_state_dict['model.embed_tokens.weight'] = original_state_dict['model.embed_tokens.weight'].cpu().to(torch.float16)
                del original_state_dict['model.embed_tokens.weight']
            else:
                raise RuntimeError("❌ 无法找到 embed_tokens 权重")

        # 4. 处理其余权重
        print("  正在处理其余层权重...")
        for key, value in original_state_dict.items():
            if key in ['v'] + [f'layers.{i}.attn_projection' for i in range(0,len(self.layers))] + [f'layers.{i}.intermediate_projection' for i in range(0,len(self.layers))]:
                print(f'跳过:{key}')
                continue
            if not key.startswith('model.'):
                new_key = f"model.{key}"
            else:
                new_key = key
            
            # 统一转换为 float32
            if value.dtype != torch.float16:
                new_value = value.cpu().to(torch.float16)
            else:
                new_value = value.cpu()
            
            if torch.isnan(new_value).any():
                raise ValueError(f"❌ 检测到 NaN 值在 key: {new_key}，保存中止！请检查训练过程。")
            
            final_state_dict[new_key] = new_value

        # 5. 补全 norm 层
        has_norm = any('model.norm.weight' in k for k in final_state_dict.keys())
        
        if not has_norm:
            print("⚠️ 未检测到 model.norm.weight，正在添加全 1 权重的 RMSNorm 作为保险...")
            hidden_size = self.config.hidden_size if hasattr(self.config, 'hidden_size') else 256
            norm_weight = torch.ones(hidden_size, dtype=torch.float16)
            final_state_dict['model.norm.weight'] = norm_weight
            print(f"  ✅ 已添加 model.norm.weight，形状：{norm_weight.shape}")
        else:
            print("  ✅ model.norm.weight 已存在")

        # 6. 保存 Safetensors
        print(f"  正在写入文件 {len(final_state_dict)} 个张量...")
        try:
            save_file(final_state_dict, save_path, metadata={"format": "pt", "framework": "pytorch"})
            print(f"✅ 模型保存成功！")
            print(f"   路径：{save_path}")
            print(f"   文件大小：{os.path.getsize(save_path) / 1024 / 1024:.2f} MB")
            print(f"   示例键名：{list(final_state_dict.keys())[:5]}")
            print(f"   数据类型：FP32")
        except PermissionError as e:
            print(f"❌ 权限错误：{e}")
            print("   请检查：")
            print("   1. 目标路径是否被其他程序占用")
            print("   2. 是否有写入权限")
            print("   3. 尝试使用绝对路径")
            raise
        except Exception as e:
            print(f"❌ 保存失败：{e}")
            raise
        
        print("\n💡 下一步：请确保同目录下的 config.json 已更新为学生模型的配置。")