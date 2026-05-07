import torch
import torch.distributed.pipelining as ppl
import torch.nn as nn
from src.config.Config import Config
torch.manual_seed(42)
from functools import lru_cache

def get_top_ratio_mask(x: torch.Tensor, ratio=0.9, dim=-1, enable=True):
    """
    去噪 Mask 
    """
    with torch.no_grad():
        if not enable or ratio == 1.0:
            return torch.ones_like(x, dtype=torch.int8)
        if ratio == 0:
            return torch.zeros_like(x, dtype=torch.int8)
        
        # 根据参数获取或创建编译版本
        compiled_fn = _get_compiled_mask(ratio, dim)
        return compiled_fn(x)
@lru_cache(maxsize=32)
def _get_compiled_mask(ratio: float, dim: int):
    RATIO = ratio
    DIM = dim #AI特有的左手倒右手无中生有开销
    @torch.compile(dynamic=False, fullgraph=True)
    def compiled_mask(x: torch.Tensor) -> torch.Tensor:
        abs_x = x.abs()
        threshold = RATIO * abs_x.sum(dim=DIM, keepdim=True)
        sorted_abs, sorted_indices = abs_x.sort(dim=DIM, descending=True)
        cumsum = sorted_abs.cumsum(dim=DIM)
        
        n = x.shape[DIM]
        pad_shape = list(cumsum.shape)
        pad_shape[DIM] = 1
        cumsum_padded = torch.cat([
            torch.zeros(pad_shape, dtype=torch.int8, device=cumsum.device),
            cumsum
        ], dim=DIM)
        cumsum_shifted = cumsum_padded.narrow(DIM, 0, n)
        selected_in_sorted = (cumsum_shifted < threshold).long()
        
        mask = torch.zeros_like(abs_x, dtype=torch.long)
        mask.scatter_(DIM, sorted_indices, selected_in_sorted)
        return mask
    return compiled_mask
class fake_model_stage(nn.Module):
    def __int__(self,main_config:Config,device,teacher,student,layer_indices,criterion):
        super().__init__()
        assert len()
        self.student = student
        self.teacher = teacher
        self.device = device
        self.layer_indices = layer_indices
        self.config:Config = main_config
        self.criterion = criterion
    @torch.compile()
    def _execute_compute(
        self,
        t_curr: torch.Tensor,
        s_curr: torch.Tensor,
        valid_mask: torch.Tensor,
        layer_idx_list: list,
        mask_ratio: float
    ):
        attn_losses = []
        mlp_losses = []
        valid_mask_expand = valid_mask.unsqueeze(-1) 
        valid_mask_bool = valid_mask.bool()
        valid_count = valid_mask.sum().clamp(min=1.0)

        for layer_idx in layer_idx_list:

            with torch.no_grad():
                t_curr, t_attn_mid, t_mlp_mid = self.teacher.layers[layer_idx](t_curr)
                t_attn_valid = t_attn_mid * valid_mask_expand
                t_mlp_valid = t_mlp_mid * valid_mask_expand

            s_curr, s_attn_mid, s_mlp_mid = self.student.layers[layer_idx](s_curr)
            s_attn_valid = s_attn_mid * valid_mask_expand
            s_mlp_valid = s_mlp_mid * valid_mask_expand
            if mask_ratio == 0.0:
                attn_losses.append(torch.tensor(0.0, device=t_curr.device))
                mlp_losses.append(torch.tensor(0.0, device=t_curr.device))
                continue
            if mask_ratio == 1:
                attn_sim = self.criterion(t_attn_valid, s_attn_valid, dim=-1)
                mlp_sim = self.criterion(t_mlp_valid, s_mlp_valid, dim=-1)
            else:
                mask_attn = get_top_ratio_mask(t_attn_valid, ratio=mask_ratio)
                mask_ffn = get_top_ratio_mask(t_mlp_valid, ratio=mask_ratio)
                # 计算带掩码的相似度
                attn_sim = self.criterion(t_attn_valid * mask_attn, s_attn_valid * mask_attn, dim=-1)
                mlp_sim = self.criterion(t_mlp_valid * mask_ffn, s_mlp_valid * mask_ffn, dim=-1)

            attn_sim = attn_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            mlp_sim = mlp_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            
            attn_losses.append(attn_sim)
            mlp_losses.append(mlp_sim)

        return t_curr, s_curr, torch.stack(attn_losses), torch.stack(mlp_losses)
    def forward(
        self,
        t_curr,
        s_curr,
        vaild_mask,
        attn_loss,
        mlp_loss,
        ):
        #挪动数据，因为之前在不同的设备上，这里必须移动
        with torch.no_grad():
            t_curr = t_curr.to(self.device)
            vaild_mask = vaild_mask.to(self.device)
        s_curr = s_curr.to(self.device)
        t_next,s_next,attn_loss_next,mlp_loss_next = self._execute_compute(t_curr,s_curr,valid_mask=vaild_mask,layer_idx_list=self.layer_indices,mask_ratio=self.config.mask_ratio)
        return t_next,s_next,vaild_mask,attn_loss.append(attn_loss_next),mlp_loss.append(attn_loss_next)