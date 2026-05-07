from transformers import AutoConfig,AutoTokenizer
import torch
import torch.nn as nn
import math
from safetensors.torch import load_file as safe_load_file
from src.config.Config import Config
from torch.nn.attention import SDPBackend
dtype = torch.float
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        hidden_states_float = hidden_states#.to(torch.float32)
        variance = hidden_states_float.pow(2).mean(-1, keepdim=True)
        hidden_states_normalized = hidden_states_float * torch.rsqrt(variance+self.variance_epsilon)
        output = hidden_states_normalized * self.weight
        return output
    def print_self(self):
        print(f"Qwen3RMSNorm: {self.weight}")

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=32768, base=1000000.0, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=dtype) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(seq_len=max_position_embeddings, device=device)

    def _set_cos_sin_cache(self, seq_len, device):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len, device=x.device)
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class Qwen3Attention(nn.Module):
    def __init__(self, config,rotary_embedding:RotaryEmbedding):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.position_cache = None
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        
        self.rotary_emb = rotary_embedding#
        #RotaryEmbedding(
        #    self.head_dim,
        #    max_position_embeddings=config.max_position_embeddings,
        #    base=1000000,
        #)
        
        self.dropout = nn.Dropout(config.attention_dropout)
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
        
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        
        kv_seq_len = key_states.shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
        value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)

        with torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query_states, key_states, value_states,
                dropout_p=0.0, is_causal=True,
                scale=self.scale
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



class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        
        if config.hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            self.act_fn = nn.SiLU()  # 默认使用SiLU
    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = self.act_fn(gate) * up
        down = self.down_proj(act)
        return down, act

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config,device,All_RotaryEmbedding):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config,All_RotaryEmbedding)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.device = device
        #self.forward_core = torch.compile(
        #    self.forward_core,
        #    mode="default", fullgraph=True, dynamic=True,disable=False
        #)
        self.to(device=device)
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

    def forward(self, hidden_states:torch.Tensor):
        self.self_attn.updata_cache(hidden_states=hidden_states)
        return self.forward_core(hidden_states)

class Qwen3_Model(nn.Module):
    def __init__(self, config=None, tokenizer=None, main_device=torch.device('cuda'),device_list=None):
        super(Qwen3_Model, self).__init__()
        self.tokenizer:AutoTokenizer = tokenizer
        self.main_device = main_device
        All_RotaryEmbedding = RotaryEmbedding(
            config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=1000000,
        )
        if config is None:
            # 使用默认配置
            config = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
        
        self.config = config
        self.padding_idx = config.pad_token_id if hasattr(config, 'pad_token_id') else 0
        self.vocab_size = config.vocab_size
        self.device_list = device_list
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config,device=self.main_device if device_list is None else device_list[_],All_RotaryEmbedding=All_RotaryEmbedding) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # 梯度检查点
        self.gradient_checkpointing = False
        
        # 初始化权重
        self.apply(self._init_weights)
        
        # 使用半精度
        self.half()
        #self.to(self.main_device)

    def _init_weights(self, module):
        """初始化权重"""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
    def apply_device_map(self):
        #模型层迁移到对应gpu层
        for i,d in enumerate(self.device_list):
            self.layers[i].to(device=d)
        #嵌入迁移到主设备上
        self.embed_tokens.to(self.main_device)
        self.embed_tokens.weight.requires_grad = False
        self.norm.to(self.main_device)
        
    def apply_cpu_map(self):
        #模型层除嵌入外迁移到cpu
        for i,d in enumerate(self.device_list):
            self.layers[i].to(torch.device('cpu'))
        self.norm.to(torch.device('cpu'))
    def load_from_safetensors(self, path: str):
        """
        从safetensors文件或文件夹加载权重（支持分片加载）
        """
        import os
        import json

        try:
            print(f"从 {path} 加载safetensors权重...")
            
            # --- 1. 判断是文件还是文件夹，并获取所有待加载文件的路径 ---
            files_to_load = []
            
            if os.path.isdir(path):
                # 如果是文件夹，检查是否存在索引文件
                index_path = os.path.join(path, "model.safetensors.index.json")
                if os.path.exists(index_path):
                    print("检测到分片模型索引，正在解析...")
                    with open(index_path, "r", encoding="utf-8") as f:
                        index_data = json.load(f)
                    # 从索引中获取所有唯一的文件名
                    weight_map = index_data.get("weight_map", {})
                    unique_filenames = set(weight_map.values())
                    # 构建完整的文件路径列表
                    files_to_load = [os.path.join(path, fname) for fname in unique_filenames]
                else:
                    # 如果没有索引，尝试查找单一模型文件
                    single_file = os.path.join(path, "model.safetensors")
                    if os.path.exists(single_file):
                        files_to_load = [single_file]
                    else:
                        raise FileNotFoundError(f"在文件夹 {path} 中未找到模型文件或索引")
            else:
                # 如果传入的直接就是文件路径
                files_to_load = [path]

            # --- 2. 循环加载所有文件并合并 state_dict ---
            full_state_dict = {}
            for file_path in files_to_load:
                print(f"正在加载分片: {os.path.basename(file_path)} ...")
                part_state_dict = safe_load_file(file_path)
                full_state_dict.update(part_state_dict)

            # --- 3. 处理权重 (保留你原有的逻辑) ---
            new_state_dict = {}
            for key, value in full_state_dict.items():
                if key.startswith('model.'):
                    new_key = key[6:]
                else:
                    new_key = key

                if value.dtype == torch.float32:
                    new_state_dict[new_key] = value.half()
                else:
                    new_state_dict[new_key] = value
            
            # --- 4. 加载到模型 ---
            missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=False)
            
            print(f"加载完成! 缺失键: {len(missing_keys)}, 意外键: {len(unexpected_keys)}")
            
            # 调试代码 (保留你原有的逻辑，增加了安全判断)
            if hasattr(self, 'layers') and len(self.layers) > 1 and hasattr(self.layers[1], 'input_layernorm'):
                 self.layers[1].input_layernorm.print_self()

            if len(missing_keys) == 0 and len(unexpected_keys) == 0:
                print("✅ 权重加载成功!")
                return True
            else:
                if missing_keys:
                    print("缺失的键:", missing_keys[:5])
                if unexpected_keys:
                    print("意外的键:", unexpected_keys[:5])
                return False

        except Exception as e:
            print(f"加载safetensors失败: {e}")
            import traceback
            traceback.print_exc() # 打印完整的错误堆栈方便调试
            return False
    def forward_with_midres(self,inputs:torch.Tensor):
        #获取嵌入:
        hidden_states = self.embed_tokens(inputs)
        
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


    def forward(self, input_ids: torch.Tensor):
        """
        标准前向传播，返回 logits
        """
        # 1. 确保输入在主设备上
        if self.main_device is not None:
            input_ids = input_ids.to(self.main_device)

        hidden_states = self.embed_tokens(input_ids)

        # 3. 层前向传播
        # 移除梯度检查点逻辑，直接循环计算
        for i, layer in enumerate(self.layers):
            # 设备迁移逻辑：如果使用了多卡分布，将hidden_states移动到当前层所在的设备
            if self.device_list is not None:
                #print(i)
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
        if hasattr(self, 'norm') and self.norm is not None:
            # 确保 norm 在正确的设备上
            norm_device = next(self.norm.parameters()).device
            if hidden_states.device != norm_device:
                hidden_states = hidden_states.to(norm_device)
            hidden_states = self.norm(hidden_states)
        # 5. 输出层
        # 使用嵌入权重的转置
        weight = self.embed_tokens.weight
        # 确保 hidden_states 和权重在同一设备
        if hidden_states.device != weight.device:
            hidden_states = hidden_states.to(weight.device)
        logits = hidden_states @ weight.T

        return logits


