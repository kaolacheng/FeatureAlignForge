import torch.nn as nn 
import torch
from torch.nn import functional as F
from src.config.Config import Config
from src.model_loader.Qwen3_Model import Qwen3_Model
from src.model_loader.Costom_Model import Costom_Model,Costom_Config
from transformers import AutoConfig,AutoTokenizer
from src.data_loader.Dsr1sft_Loader import dsr1_data_loader
from src.data_loader.Z1_1M_Loader import z1_1m_data_loader
from src.monitor.Monitor import Monitor
import tqdm
from collections import deque
import threading
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures

from torch.utils.checkpoint import checkpoint
from src.kernel.SparseIndexMatmul import sparse_index_matmul_lib
from src.kernel.fuse_matmul_cosine import fused_matmul_cosine #as disable
import os
import time
import gc
from src.model_loader.pipline_fake_model import get_top_ratio_mask
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
#主训练器
fp32 = torch.float32
fp16 = torch.float16
bf16 = torch.bfloat16
fp8 = torch.float8_e5m2
core_id = 1
torch.manual_seed(42)

#def fused_matmul_cosine(s_mid, t_mi, proj,save_m):
#    M = torch.matmul(s_mid, proj)
#    return F.cosine_similarity(M, t_mi, dim=-1)
class trainer():
    def __init__(self):
        self.config = Config()
        self.device = self.config.main_device
        self.cpu_device = torch.device('cpu')
        self.teacher:Qwen3_Model = None# Qwen3_Model()
        self.student = None
        self.data = None
        self.monitor = Monitor(config=self.config.get_dict())
        self.model_config = None
        
    def load_teacher(self):
        qwen_config = AutoConfig.from_pretrained(self.config.qwen_config_path, trust_remote_code=True)
        self.model_config = qwen_config
        self.teacher =  Qwen3_Model(
            config=qwen_config, 
            tokenizer=AutoTokenizer.from_pretrained(self.config.qwen_config_path, trust_remote_code=True,use_fast=True),
            device_list=self.config.device_list
        )
        self.teacher.load_state_dict(torch.load(self.config.qwen_weight_path, map_location='cpu'))
        self.teacher.eval()
        self.config.num_layers = len(self.teacher.layers)
        self.teacher.apply_device_map()
        print(f"  模型加载完成，层数: {self.config.num_layers}")
    def trans_embedding_pca(self):
        print(f"🔧 使用PCA降维 (1024 -> {self.config.student_hidden_dim})...")
        W = self.teacher.embed_tokens.weight.data.to(self.config.main_device).float()
        print("  正在计算主成分...")
        U, S, V = torch.pca_lowrank(W, q=self.config.student_hidden_dim, center=True)
        if self.config.enable_train_emb_projection:
            return V[..., :self.config.student_hidden_dim],None    
        compressed = torch.matmul(W, V[..., :self.config.student_hidden_dim])
        W_reconstructed = torch.matmul(compressed, V[..., :self.config.student_hidden_dim].T)
        reconstruction_error = torch.norm(W - W_reconstructed, p='fro') ** 2
        total_variance = torch.norm(W - W.mean(dim=0), p='fro') ** 2
        retained_variance = 1.0 - (reconstruction_error / total_variance)
        print(f"  降维完成。真实保留方差比例: {retained_variance:.4f}")
        torch.cuda.empty_cache()
        print('嵌入层PCA转换完成')
        return V[..., :self.config.student_hidden_dim],compressed
    def init_student(self,v,compressed):
        self.stu_config = Costom_Config(org=self.teacher.config,change={
            'hidden_size':self.config.student_hidden_dim,
            'intermediate_size':self.config.student_intermediate_size,
            'head_dim':self.config.student_heads_dim,
            'num_attention_heads':self.config.student_Qheads,
            'num_key_value_heads':self.config.student_KV_heads
        })
        if self.config.enable_train_emb_projection:
            self.student = Costom_Model(self.stu_config,self.config,device_list=self.config.device_list,v=v)
        else:
            self.student = Costom_Model(self.stu_config,self.config,device_list=self.config.device_list,emb_weight=compressed)
        if self.config.pretrain_model_load_path is not None:
            self.student.load_state_dict(
                torch.load(self.config.pretrain_model_load_path, map_location=torch.device('cpu')),
                strict=False
            )
        self.student.apply_device_map()
        if self.config.enable_fp16_weight:
            self.student.apply_dtype_map()
    def load_student(self,path):
        self.student = Costom_Model(config=self.model_config,device_list=self.config.device_list)
        self.student.load_state_dict(torch.load(f=path))
    def save_student_to_safetensor(self):
        pass
    def load_data(self):
        self.data = z1_1m_data_loader(config=self.config,org_model=self.teacher)
        self.data.load_from_row()
    def get_projection(self):
        """
        将学生-教师投影复制到对应设备上
        """
        attn_projection = self.student.attn_projection
        intermediate_projection = self.student.intermediate_projection
        attn_projection_list = {}
        intermediate_projection_list = {}
        for i,device in enumerate(self.config.device_list):
            if i == 0 or device != self.config.device_list[i-1]:
                attn_projection_list[device]=attn_projection.detach().to(device)
                intermediate_projection_list[device]=intermediate_projection.detach().to(device)
            else:
                pass
        return attn_projection_list, intermediate_projection_list

    def train_old(self,prof=None):
        self.student.apply_device_map()
        self.teacher.apply_device_map()
        if self.config.optimizer == 'adamw':
            all_params = list(self.student.norm.parameters())
            if self.config.enable_train_emb_projection:
                all_params.extend([self.student.v])
            if self.config.train_projection:
                for layer in self.student.layers:
                    all_params.extend(list(layer.parameters()))
            else:
                for layer in self.student.layers:
                    # 遍历该层的命名参数，排除名字中包含 'attn_projection' 或 'intermediate_projection' 的参数
                    params = [p for n, p in layer.named_parameters() 
                            if 'attn_projection' not in n and 'intermediate_projection' not in n]
                    all_params.extend(params)
            
            optimizer = torch.optim.AdamW(all_params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
            opt_list = [optimizer]
        elif self.config.optimizer == 'fuson':
            muon_params = []
            if self.config.enable_train_emb_projection:
                adamw_params = [self.student.v]
                adamw_params.extend(self.student.norm.parameters())
            else:
                adamw_params = []
            for layer in self.student.layers:
                for param in layer.parameters():
                    if param.dim() == 1:
                        adamw_params.append(param)
                    elif param.dim() == 2:
                        muon_params.append(param)
                    else:
                        print(f"有{param.dim()}维的未知权重矩阵:{param}")
            optimizer_muon = torch.optim.Muon(muon_params,self.config.learning_rate,weight_decay=self.config.weight_decay,adjust_lr_fn='match_rms_adamw')
            optimizer_adamw = torch.optim.AdamW(adamw_params,self.config.learning_rate,weight_decay=self.config.weight_decay)
            opt_list = [optimizer_muon,optimizer_adamw]
            all_params = muon_params + adamw_params
        
        scaler = torch.amp.GradScaler()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=opt_list[0], T_0=self.config.T_0,T_mult=self.config.cos_tmult, eta_min=self.config.lr_eta_min)
        criterion = (lambda x,y,dim :1 - F.cosine_similarity(x,y,dim=-dim)) if self.config.Alignment_methon == 'cos_sim' else (lambda x,y,dim:F.mse_loss(x,y,reduction='none').mean(dim=dim))
        large_step_len = self.config.steps_per_epoch
        total_large_step = self.config.total_steps // large_step_len
        data = {
            'kl_div':0,
            'top1_acc': 0,
            'top5_acc': 0,
            'top20_retention': 0,
            'logits_cos': 0,
            'attn_cos_sim': 0,
            'mlp_cos_sim': 0
        }
        #EMA缓冲区
        with torch.no_grad():
            num_layers = self.config.num_layers
            stable_total_loss = 10 #这些初值要高一点
            stable_logit_loss = 10
            stable_attn_loss = torch.zeros(num_layers, device=self.config.main_device)
            stable_mlp_loss = torch.zeros(num_layers, device=self.config.main_device)
            logit_loss_weight = self.config.logits_loss_weight
            for layer in self.teacher.layers:
                layer.eval()
                for p in layer.parameters():
                    p.requires_grad = False

        with tqdm.tqdm(total=self.config.total_steps,desc='Training') as pbar:
            for large_step in range(total_large_step):
                with torch.no_grad():
                    sample_indices = torch.randint(
                        0,self.data.train_data.shape[0],
                        (self.config.batch_size * large_step_len,),
                        device=self.cpu_device
                    )
                    wait_use_idx = self.data.train_data[sample_indices].to(self.config.device_list[0])
                    t_input = self.teacher.embed_tokens(wait_use_idx)
                    pad_id = wait_use_idx == self.teacher.tokenizer.pad_token_id
                with torch.amp.autocast_mode.autocast(device_type='cuda',dtype=self.config.auto_case_dtype,cache_enabled=False):
                    for i in range(large_step_len):
                        with torch.no_grad():
                            step = large_step * large_step_len + i + 1
                            if (step-1) % self.config.gradient_accumulation_steps == 0:
                                for optim in opt_list:
                                    optim.zero_grad()
                            start = i * self.config.batch_size
                            end = start + self.config.batch_size
                            t_curr = t_input[start:end,:].to(dtype=self.config.auto_case_dtype)
                            valid_mask = ~pad_id[start:end]
                            valid_indices = valid_mask.flatten().nonzero(as_tuple=True)[0]                            
                        s_curr = t_curr @ self.student.v
                        attn_loss_list = []
                        mlp_loss_list = []
                        for layer_idx in range(num_layers):
                            with torch.no_grad():
                                t_curr,t_attn_mid,t_mlp_mid = self.teacher.layers[layer_idx](t_curr)
                                valid_indices = valid_indices.to(t_curr.device)
                                B, S, _ = t_attn_mid.shape
                                t_attn_valid = t_attn_mid.view(B*S, t_attn_mid.shape[2])[valid_indices]  # [num_valid, H]
                                t_mlp_valid = t_mlp_mid.view(B*S, t_mlp_mid.shape[2])[valid_indices]
                                mask_attn = get_top_ratio_mask(t_attn_valid,ratio=self.config.mask_ratio)
                                mask_ffn = get_top_ratio_mask(t_mlp_valid,ratio=self.config.mask_ratio)
                            s_curr,s_attn_mid,s_mlp_mid = self.student.layers[layer_idx](s_curr)
                            s_attn_valid = s_attn_mid.view(B*S, s_attn_mid.shape[2])[valid_indices]
                            s_mlp_valid = s_mlp_mid.view(B*S, s_mlp_mid.shape[2])[valid_indices]
                            attn_sim = criterion(t_attn_valid * mask_attn, s_attn_valid * mask_attn, dim=-1).mean()
                            mlp_sim = criterion(t_mlp_valid * mask_ffn, s_mlp_valid * mask_ffn, dim=-1).mean()
                            attn_loss_list.append((attn_sim).to(self.config.main_device, non_blocking=True))
                            mlp_loss_list.append((mlp_sim).to(self.config.main_device, non_blocking=True))
                            #print(attn_loss_list)
                        valid_indices = valid_indices.to(s_curr.device)
                        s_curr = s_curr.view(B*S, s_curr.shape[2])[valid_indices]
                        s_curr = self.student.norm(s_curr.to(self.config.main_device))
                        logit_loss = torch.tensor([0],dtype=torch.float,device=self.config.main_device)
                        with torch.no_grad():
                            t_curr = t_curr.view(B*S, t_curr.shape[2])[valid_indices]
                            t_curr = self.teacher.norm(t_curr.to(self.config.main_device))
                            t_logits = t_curr @ self.teacher.embed_tokens.weight.T
                            pred_sequences = t_logits.argmax(dim=-1)
                        s_transT = s_curr @ self.student.v.T
                        if self.config.enable_aligned_output:
                            logit_loss = 10*(1 - F.cosine_similarity(s_transT,t_curr,dim=-1).mean())      
                        s_logits:torch.Tensor = s_transT @ self.teacher.embed_tokens.weight.T
                        with torch.no_grad():
                            t_topk_vals, t_topk_indices = torch.topk(t_logits,k=self.config.k_value,dim=-1)
                            t_topk_probs = F.softmax(t_topk_vals / self.config.temperature,dim=-1)
                        s_topk_logit = s_logits.gather(
                            dim=-1,
                            index=t_topk_indices
                        )
                        s_topk_log_probs = F.log_softmax(s_topk_logit / self.config.temperature,dim=-1)
                        logit_loss += F.cross_entropy(
                            s_logits.view(-1, s_logits.size(-1)), 
                            pred_sequences.view(-1)
                        )
   
                        logit_loss += F.kl_div(s_topk_log_probs, t_topk_probs, reduction='batchmean')

                        #总损失
                        torch.cuda.synchronize(device=self.device)
                        if torch.isnan(mlp_loss_list[0].sum()):
                            print('mlp_loss_list出现nan')
                        if torch.isnan(attn_loss_list[0].sum()):
                            print('attn_loss_list出现nan')
                        attn_loss_all = torch.stack(attn_loss_list)
                        mlp_loss_all = torch.stack(mlp_loss_list)
                        if self.config.mask_ratio != 0:
                            loss = attn_loss_all.sum() + mlp_loss_all.sum() + logit_loss_weight * logit_loss
                        else:
                            loss = logit_loss_weight * logit_loss
                        #EMA更新
                        with torch.no_grad():
                            stable_total_loss = 0.1 * loss.item() + 0.9 * stable_total_loss
                            stable_logit_loss = 0.1 * logit_loss.item() + 0.9 * stable_logit_loss
                            stable_attn_loss = 0.1 * attn_loss_all + 0.9 * stable_attn_loss
                            stable_mlp_loss = 0.1 * mlp_loss_all + 0.9 * stable_mlp_loss

                        #监控记录
                        if step % self.config.steps_per_epoch == 0 or step == 1:
                            self.monitor.add_step(step=step)
                            self.monitor.add_data(step=step, key='attn_loss_all', value=attn_loss_all.cpu().tolist())
                            self.monitor.add_data(step=step, key='mlp_loss_all', value=mlp_loss_all.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_attn_loss_all', value=stable_attn_loss.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_mlp_loss_all', value=stable_mlp_loss.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_total_loss', value=stable_total_loss)
                            self.monitor.add_data(step=step, key='stable_logit_loss', value=stable_logit_loss)
                            self.monitor.add_data(step=step, key='logits_loss', value=logit_loss.item())
                            self.monitor.add_data(step=step, key='total_loss', value=loss.item())
                            self.monitor.add_data_batch(step=step, new_data=data)

                        #反向传播
                        if self.config.enable_fp16_weight:
                            #在该设置下不会调用scaler
                            loss.backward()
                            for optim in opt_list:
                                optim.step()
                            scheduler.step()
                        else:
                            scaler.scale(loss).backward()
                            for optim in opt_list: 
                                scaler.unscale_(optim)
                            torch.nn.utils.clip_grad_norm_(all_params, max_norm=self.config.gradient_clip)
                            for optim in opt_list:
                                scaler.step(optim)
                            
                            scaler.update()
                            scheduler.step()

                        lr = opt_list[0].param_groups[0]['lr']
                        for optim in opt_list:
                            for param_group in optim.param_groups:
                                param_group['lr'] = lr
                        #测试与保存
                        if step % 250 == 0:
                            data = self.test(V=self.student.v if self.config.enable_train_emb_projection else None)
                            self.monitor.save()
                        if step % 5000 == 0 and self.config.enable_save_model:
                            torch.save(self.student.state_dict(), f'{self.config.model_save_path}/model/{self.config.model_save_name}.pt')
                        pbar.set_postfix_str(f'l:{loss.item():.3f} (logits:{logit_loss.item():.1f})')
                        pbar.update(1)
                        if prof is not None:
                            prof.step()
        #保存投影后的Embedding
        if self.config.enable_save_emb and self.config.enable_train_emb_projection:
            with torch.no_grad():
                W = self.teacher.embed_tokens.weight.data.to(self.config.main_device)
                compressed = torch.matmul(W, self.student.v.to(self.config.main_dtype))
                new_emb = torch.nn.Embedding(compressed.shape[0], compressed.shape[1])
                new_emb.weight.data = compressed
                self.student.embed_tokens = new_emb
                print("✅ 已保存投影后的Embedding至 student.embed_tokens")
        if self.config.enable_save_model:
            torch.save(self.student.state_dict(), f'{self.config.model_save_path}/model_{self.config.model_save_name}.pt')


    
    def train(self, prof=None):
        self.student.apply_device_map()
        self.teacher.apply_device_map()
        if self.config.optimizer == 'adamw':
            all_params = list(self.student.norm.parameters())
            if self.config.enable_train_emb_projection:
                all_params.extend([self.student.v])
            if self.config.train_projection:
                for layer in self.student.layers:
                    all_params.extend(list(layer.parameters()))
            else:
                for layer in self.student.layers:
                    params = [p for n, p in layer.named_parameters() 
                            if 'attn_projection' not in n and 'intermediate_projection' not in n]
                    all_params.extend(params)
            optimizer = torch.optim.AdamW(all_params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
            opt_list = [optimizer]
        elif self.config.optimizer == 'fuson':
            muon_params = []
            if self.config.enable_train_emb_projection:
                adamw_params = [self.student.v]
                adamw_params.extend(self.student.norm.parameters())
            else:
                adamw_params = []
            for layer in self.student.layers:
                for param in layer.parameters():
                    if param.dim() == 1:
                        adamw_params.append(param)
                    elif param.dim() == 2:
                        muon_params.append(param)
                    else:
                        print(f"有{param.dim()}维的未知权重矩阵:{param}")
            optimizer_muon = torch.optim.Muon(muon_params,self.config.learning_rate,weight_decay=self.config.weight_decay,adjust_lr_fn='match_rms_adamw')
            optimizer_adamw = torch.optim.AdamW(adamw_params,self.config.learning_rate,weight_decay=self.config.weight_decay)
            opt_list = [optimizer_muon,optimizer_adamw]
            all_params = muon_params + adamw_params
        
        scaler = torch.amp.GradScaler(init_scale=1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=opt_list[0], T_0=self.config.T_0,T_mult=self.config.cos_tmult, eta_min=self.config.lr_eta_min)
        criterion = (lambda x,y,dim :1 - F.cosine_similarity(x,y,dim=dim)) if self.config.Alignment_methon == 'cos_sim' else (lambda x,y,dim:F.mse_loss(x,y,reduction='none').mean(dim=dim))
        large_step_len = self.config.steps_per_epoch
        total_large_step = self.config.total_steps // large_step_len
        data = {
            'kl_div':0,
            'top1_acc': 0,
            'top5_acc': 0,
            'top20_retention': 0,
            'logits_cos': 0,
            'attn_cos_sim': 0,
            'mlp_cos_sim': 0
        }
        with torch.no_grad():
            num_layers = self.config.num_layers
            stable_total_loss = 10 
            stable_logit_loss = 10
            stable_attn_loss = torch.zeros(num_layers, device=self.config.main_device)
            stable_mlp_loss = torch.zeros(num_layers, device=self.config.main_device)
            logit_loss_weight = self.config.logits_loss_weight
            for layer in self.teacher.layers:
                layer.eval()
                for p in layer.parameters():
                    p.requires_grad = False

        # 预处理设备分组，将连续的同设备层分组，以减少不必要的张量迁移和内核启动
        device_groups = []
        if num_layers > 0:
            current_device = self.config.device_list[0]
            current_indices = [0]
            for i in range(1, num_layers):
                dev = self.config.device_list[i]
                if dev == current_device:
                    current_indices.append(i)
                else:
                    device_groups.append((current_device, current_indices))
                    current_device = dev
                    current_indices = [i]
            device_groups.append((current_device, current_indices))

        with tqdm.tqdm(total=self.config.total_steps,desc='Training') as pbar:
            for large_step in range(total_large_step):
                with torch.no_grad():
                    sample_indices = torch.randint(
                        0,self.data.train_data.shape[0],
                        (self.config.batch_size * large_step_len,),
                        device=self.cpu_device
                    )
                    wait_use_idx = self.data.train_data[sample_indices].to(self.config.device_list[0])
                    
                    pad_id = wait_use_idx == self.teacher.tokenizer.pad_token_id
                
                with torch.amp.autocast_mode.autocast(device_type='cuda',dtype=self.config.auto_case_dtype,cache_enabled=False):
                    for i in range(large_step_len):
                        with torch.no_grad():
                            step = large_step * large_step_len + i + 1
                            if (step-1) % self.config.gradient_accumulation_steps == 0:
                                for optim in opt_list:
                                    optim.zero_grad()
                            start = i * self.config.batch_size
                            end = start + self.config.batch_size
                            idx = wait_use_idx[start:end,:]
                            t_curr = self.teacher.embed_tokens(idx)
                            valid_mask = ~pad_id[start:end] # (B, S)
                        loss,logit_loss,attn_loss_all,mlp_loss_all = self.forward_worker(t_curr,valid_mask,device_groups,criterion=criterion,mask_ratio=self.config.mask_ratio)
                        torch.cuda.synchronize(device=self.device)
                        if torch.isnan(mlp_loss_all.sum()):
                            print('mlp_loss_list出现nan')
                        if torch.isnan(attn_loss_all.sum()):
                            print('attn_loss_list出现nan')
                        if self.config.mask_ratio != 0:
                            loss = attn_loss_all.sum() + mlp_loss_all.sum() + logit_loss_weight * logit_loss
                        else:
                            loss = logit_loss_weight * logit_loss

                        # 反向传播
                        #if step % 100 == 0:
                        #    self.print_gpu_memory_topk()
                        if self.config.enable_fp16_weight:
                            loss.backward()
                            for optim in opt_list:
                                optim.step()
                            scheduler.step()
                        else:
                            scaler.scale(loss).backward()
                            #print(self.student.layers[12].mlp.gate_proj.weight.grad.abs().max())
                            #print(scaler.get_scale())
                            for optim in opt_list: 
                                scaler.unscale_(optim)
                            torch.nn.utils.clip_grad_norm_(all_params, max_norm=self.config.gradient_clip)
                            for optim in opt_list:
                                scaler.step(optim)
                            scaler.update()
                            scheduler.step()

                        lr = opt_list[0].param_groups[0]['lr']
                        for optim in opt_list:
                            for param_group in optim.param_groups:
                                param_group['lr'] = lr
                                
                        # EMA更新
                        with torch.no_grad():
                            stable_total_loss = 0.1 * loss.item() + 0.9 * stable_total_loss
                            stable_logit_loss = 0.1 * logit_loss.item() + 0.9 * stable_logit_loss
                            stable_attn_loss = 0.1 * attn_loss_all + 0.9 * stable_attn_loss
                            stable_mlp_loss = 0.1 * mlp_loss_all + 0.9 * stable_mlp_loss

                        # 监控记录
                        if step % self.config.steps_per_epoch == 0 or step == 1:
                            self.monitor.add_step(step=step)
                            self.monitor.add_data(step=step, key='attn_loss_all', value=attn_loss_all.cpu().tolist())
                            self.monitor.add_data(step=step, key='mlp_loss_all', value=mlp_loss_all.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_attn_loss_all', value=stable_attn_loss.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_mlp_loss_all', value=stable_mlp_loss.cpu().tolist())
                            self.monitor.add_data(step=step, key='stable_total_loss', value=stable_total_loss)
                            self.monitor.add_data(step=step, key='stable_logit_loss', value=stable_logit_loss)
                            self.monitor.add_data(step=step, key='logits_loss', value=logit_loss.item())
                            self.monitor.add_data(step=step, key='total_loss', value=loss.item())
                            self.monitor.add_data_batch(step=step, new_data=data)

                        if step % 250 == 0:
                            data = self.test(V=self.student.v if self.config.enable_train_emb_projection else None)
                           
                            self.monitor.save()
                        if step % 5000 == 0 and self.config.enable_save_model:
                            torch.save(self.student.state_dict(), f'{self.config.model_save_path}/model/{self.config.model_save_name}.pt')
                        pbar.set_postfix_str(f'l:{loss.item():.3f} (logits:{logit_loss.item():.1f})')
                        pbar.update(1)
                        if prof is not None:
                            prof.step()
                            
        # 保存投影后的Embedding
        if self.config.enable_save_emb and self.config.enable_train_emb_projection:
            with torch.no_grad():
                W = self.teacher.embed_tokens.weight.data.to(self.config.main_device)
                compressed = torch.matmul(W, self.student.v.to(self.config.main_dtype))
                new_emb = torch.nn.Embedding(compressed.shape[0], compressed.shape[1])
                new_emb.weight.data = compressed
                self.student.embed_tokens = new_emb
                print("✅ 已保存投影后的Embedding至 student.embed_tokens")
        if self.config.enable_save_model:
            torch.save(self.student.state_dict(), f'{self.config.model_save_path}/model_{self.config.model_save_name}.pt')
    @torch.compile()
    def _compute_logit_loss(
        self,
        s_curr: torch.Tensor,
        t_curr: torch.Tensor,
        valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        可编译的 Logits 损失计算内核
        优化点：
        1. 移除 nonzero 动态索引，改用 mask 屏蔽无效损失，保持图结构静态。
        2. 循环范围基于固定维度 B*S，利于 torch.compile 进行循环展开优化。
        """
        main_device = self.config.main_device        
        B, S, D = s_curr.shape
        total_elements = B * S

        s_flat = s_curr.view(total_elements, -1)
        t_flat = t_curr.view(total_elements, -1)

        mask_flat = valid_mask.view(total_elements, 1)
        valid_count = mask_flat.sum().clamp(min=1.0)
        with torch.no_grad():
            #selected_embeds_all = torch.zeros([B*S, self.config.k_value, self.config.teacher_hidden_dim], device=main_device)
            t_prob_all = torch.zeros([B*S, self.config.k_value], device=main_device)
            t_norm = self.teacher.norm(t_flat)
            t_topk_indices_all = torch.zeros([B*S, self.config.k_value], device=main_device,dtype=torch.int64)
            chunk_size = 64
            for i in range(0, total_elements, chunk_size):
                t_norm_chunk = t_norm[i : i + chunk_size]
                t_logits = t_norm_chunk @ self.teacher.embed_tokens.weight.T
                t_topk_vals, t_topk_indices = torch.topk(t_logits, k=self.config.k_value, dim=-1)
                t_topk_probs = F.softmax(t_topk_vals / self.config.temperature, dim=-1)
                t_topk_indices_all[i : i + chunk_size] = t_topk_indices
                #selected_embeds_all[i : i + chunk_size] = self.teacher.embed_tokens.weight[t_topk_indices]
                t_prob_all[i : i + chunk_size] = t_topk_probs

        s_norm = self.student.norm(s_flat)
        s_transT = s_norm @ self.student.v.T
        
        total_align_loss = torch.tensor(0.0, device=main_device)
        if self.config.enable_aligned_output:
            align_sim = 1 - F.cosine_similarity(s_transT, t_norm, dim=-1)
            total_align_loss = (align_sim.unsqueeze(-1) * mask_flat).sum()
        s_topk_logits = sparse_index_matmul_lib(
            s_transT, 
            self.teacher.embed_tokens.weight, 
            t_topk_indices_all
        ) #使用魔法无中间值地计算所有stu x topk_embed矩阵乘法，显存占用暴降∞倍
        ce_target = torch.zeros(B*S, dtype=torch.long, device=main_device)
        ce_loss = F.cross_entropy(s_topk_logits, ce_target, reduction='none')
        total_ce_loss = (ce_loss.unsqueeze(-1) * mask_flat).sum()
        s_topk_log_probs = F.log_softmax(s_topk_logits / self.config.temperature, dim=-1)
        kl_loss = F.kl_div(s_topk_log_probs, t_prob_all, reduction='none')
        total_kl_loss = (kl_loss.sum(dim=-1, keepdim=True) * mask_flat).sum()
        logit_loss = torch.tensor(0.0, device=main_device)
        if self.config.enable_aligned_output:
            logit_loss += 10 * (total_align_loss / valid_count)
        logit_loss += total_ce_loss / valid_count
        logit_loss += total_kl_loss / valid_count
            
        return logit_loss
    @torch.compile(disable=False)
    def _execute_compute(
        self,
        t_curr: torch.Tensor,
        s_curr: torch.Tensor,
        valid_mask: torch.Tensor,
        layer_idx_list: list,
        mask_ratio: float
    ):
        """
        纯计算内核 (Triton Fused 版)
        假设：
        - mask_ratio 仅可能为 0.0 或 1.0
        - 投影矩阵 (attn_projection, intermediate_projection) 为 fp32
        - s_mid / t_mid 为 fp16/bf16 (self.config.auto_case_dtype)
        - fused_matmul_cosine 内部处理 fp32->fp16 转换，不维持持久副本
        """

        valid_mask_expand = valid_mask.unsqueeze(-1)      # (N, 1) 用于特征掩码
        valid_mask_bool = valid_mask.bool().flatten()               # (N,)   用于最终 loss 掩码
        valid_count = valid_mask.sum().clamp(min=1.0)

        if mask_ratio == 0.0:
            num_layers = len(layer_idx_list)
            for layer_idx in layer_idx_list:
                t_curr, t_attn_mid, t_mlp_mid = self.teacher.layers[layer_idx](t_curr)
                s_curr, s_attn_mid, s_mlp_mid = self.student.layers[layer_idx](s_curr)
            zero_loss = torch.tensor(0.0, device=t_curr.device, dtype=t_curr.dtype)
            return (
                t_curr, 
                s_curr, 
                torch.full((num_layers,), 0.0, device=t_curr.device, dtype=t_curr.dtype),
                torch.full((num_layers,), 0.0, device=t_curr.device, dtype=t_curr.dtype)
            )
        
        attn_losses = []
        mlp_losses = []

        for layer_idx in layer_idx_list:

            with torch.no_grad():
                t_curr, t_attn_mid, t_mlp_mid = self.teacher.layers[layer_idx](t_curr)
                t_attn_valid = t_attn_mid * valid_mask_expand
                t_mlp_valid = t_mlp_mid * valid_mask_expand

            s_curr, s_attn_mid, s_mlp_mid = self.student.layers[layer_idx](s_curr)

            attn_proj = self.student.layers[layer_idx].attn_projection.contiguous()
            inter_proj = self.student.layers[layer_idx].intermediate_projection.contiguous()
            B,S, _ = s_attn_mid.shape
            s_attn_mid = s_attn_mid.reshape(B*S,s_attn_mid.shape[-1]).contiguous()
            s_mlp_mid = s_mlp_mid.reshape(B*S,s_mlp_mid.shape[-1]).contiguous()
            t_attn_valid = t_attn_valid.reshape(B*S,t_attn_valid.shape[-1]).contiguous()
            t_mlp_valid = t_mlp_valid.reshape(B*S,t_mlp_valid.shape[-1]).contiguous()
            #print(s_attn_mid.shape)
            #print(t_attn_valid.shape)
            attn_cos = fused_matmul_cosine(
                s_attn_mid, t_attn_valid, attn_proj, 
                save_m=False
            )
            mlp_cos = fused_matmul_cosine(
                s_mlp_mid, t_mlp_valid, inter_proj, 
                save_m=False
            )

            attn_sim = 1.0 - attn_cos
            mlp_sim = 1.0 - mlp_cos
            #print(attn_cos.shape)
            #print(valid_mask_bool.shape)
            attn_sim = attn_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            mlp_sim = mlp_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            #print(attn_sim.mean())
            attn_losses.append(attn_sim)
            mlp_losses.append(mlp_sim)

        return (
            t_curr, 
            s_curr, 
            torch.stack(attn_losses), 
            torch.stack(mlp_losses)
        )

    @torch.compile()
    def _execute_compute_old(
        self,
        t_curr: torch.Tensor,
        s_curr: torch.Tensor,
        valid_mask: torch.Tensor,
        layer_idx_list: list,
        mask_ratio: float
    ):
        """
        纯计算内核 (优化版)
        优化点：
        1. mask_ratio=0/1 时跳过掩码生成与计算
        2. 避免在循环内重复创建 valid_mask 的衍生张量
        3. 强制掩码使用 bool 类型以节省显存
        """
        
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
            s_attn_mid = s_attn_mid @ self.student.layers[layer_idx].attn_projection
            s_mlp_mid = s_mlp_mid @ self.student.layers[layer_idx].intermediate_projection
            s_attn_valid = s_attn_mid * valid_mask_expand
            s_mlp_valid = s_mlp_mid * valid_mask_expand
            if mask_ratio == 0.0:
                attn_losses.append(torch.tensor(0.0, device=t_curr.device))
                mlp_losses.append(torch.tensor(0.0, device=t_curr.device))
                continue
            if mask_ratio == 1:
                attn_sim = 1 - F.cosine_similarity(t_attn_valid, s_attn_valid, dim=-1)
                mlp_sim = 1 - F.cosine_similarity(t_mlp_valid, s_mlp_valid, dim=-1)
            
            else:

                mask_attn = get_top_ratio_mask(t_attn_valid, ratio=mask_ratio)
                mask_ffn = get_top_ratio_mask(t_mlp_valid, ratio=mask_ratio)
                
                if mask_attn.dtype != torch.bool:
                    mask_attn = mask_attn.bool()
                if mask_ffn.dtype != torch.bool:
                    mask_ffn = mask_ffn.bool()

                # 计算带掩码的相似度
                attn_sim = F.cosine_similarity(t_attn_valid * mask_attn, s_attn_valid * mask_attn, dim=-1)
                mlp_sim = F.cosine_similarity(t_mlp_valid * mask_ffn, s_mlp_valid * mask_ffn, dim=-1)

            attn_sim = attn_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            mlp_sim = mlp_sim.masked_fill(~valid_mask_bool, 0.0).sum() / valid_count
            
            attn_losses.append(attn_sim)
            mlp_losses.append(mlp_sim)

        return t_curr, s_curr, torch.stack(attn_losses), torch.stack(mlp_losses)

    def forward_worker(
        self,
        t_curr: torch.Tensor,
        valid_mask: torch.Tensor,
        device_groups: list,
        criterion,
        mask_ratio: float
    ) -> dict:
        """
        完整前向传播 Worker，用于多线程并发执行。
        返回包含完整计算图的损失字典，供主线程串行反向传播。
        """
        attn_loss_list = []
        mlp_loss_list = []
        s_curr = None

        for target_device, layer_indices in device_groups:
            t_curr = t_curr.to(target_device)
            valid_mask_dev = valid_mask.to(target_device)
            
            if layer_indices[0] == 0:
                v_proj = self.student.v.to(target_device)
                s_curr = t_curr @ v_proj
            else:
                s_curr = s_curr.to(target_device)
            
            t_curr, s_curr, attn_stack, mlp_stack = self._execute_compute(
                t_curr, s_curr, valid_mask_dev, layer_indices, mask_ratio
            )
            
            attn_loss_list.append(attn_stack.to(self.config.main_device))
            mlp_loss_list.append(mlp_stack.to(self.config.main_device))
        
        s_curr = s_curr.to(self.config.main_device)
        t_curr = t_curr.to(self.config.main_device)
        valid_mask = valid_mask.to(self.config.main_device)
        
        logit_loss = self._compute_logit_loss(s_curr, t_curr, valid_mask)
        
        attn_loss_all = torch.cat(attn_loss_list)
        mlp_loss_all = torch.cat(mlp_loss_list)
        
        if mask_ratio != 0:
            loss = attn_loss_all.sum() + mlp_loss_all.sum() + self.config.logits_loss_weight * logit_loss
        else:
            loss = self.config.logits_loss_weight * logit_loss

        return loss,logit_loss,attn_loss_all,mlp_loss_all

    def test(self, V, enable_show_detail=True, num_display=5):
        """验证部分：计算所有指标，收集样本数据"""
        batch_size = self.config.batch_size
        
        if enable_show_detail:
            print(f"\n{'='*20} 🧪 开始全面模型评估 {'='*20}")
        
        with torch.no_grad():
            total_kl_div = 0.0
            total_top1_acc = 0.0
            total_top5_acc = 0.0
            total_top20_retention = 0.0
            total_logits_cos = 0.0
            total_logit_tokens = 0
            
            total_attn_cos_sim = 0.0
            total_mlp_cos_sim = 0.0
            total_feature_tokens = 0
            
            num_layers = self.config.num_layers
            total_samples = int(self.config.load_num_test)
            perm = torch.randperm(total_samples)
            
            # 创建 device_groups（根据每层所在设备分组）
            device_groups = []
            current_device = None
            current_layers = []
            for layer_idx in range(num_layers):
                layer_device = self.teacher.layers[layer_idx].device
                if layer_device != current_device:
                    if current_layers:
                        device_groups.append((current_device, current_layers))
                    current_device = layer_device
                    current_layers = []
                current_layers.append(layer_idx)
            if current_layers:
                device_groups.append((current_device, current_layers))
            
            sample_data = {
                'input_ids': [],
                't_logits': [],
                's_logits': [],
                'valid_mask': []
            }
            with tqdm.tqdm(total=total_samples, desc='test process') as pbar:
                for start in range(0, total_samples, int(batch_size)):
                    end = int(min(start + batch_size, total_samples))
                    batch_indices = perm[start:end]
                    input_ids = self.data.test_data[batch_indices].to(self.config.device_list[0])
                    current_batch_size = input_ids.shape[0]
                    # 获取valid_indices（排除padding）
                    pad_id = input_ids == self.teacher.tokenizer.pad_token_id
                    valid_mask = ~pad_id
                    valid_indices = valid_mask.flatten().nonzero(as_tuple=True)[0]
                    total_feature_tokens += valid_indices.numel()
                    
                    # Embedding
                    t_curr = self.teacher.embed_tokens(input_ids)
                    if self.config.enable_train_emb_projection:
                        s_curr = t_curr @ V.to(torch.float16)
                    else:
                        s_curr = self.student.embed_tokens(input_ids)
                    
                    # 使用 _execute_compute 替代手动循环
                    for target_device, layer_indices in device_groups:
                        t_curr = t_curr.to(target_device)
                        s_curr = s_curr.to(target_device)
                        valid_mask_dev = valid_mask.to(target_device)
                        
                        t_curr, s_curr, attn_stack, mlp_stack = self._execute_compute(
                            t_curr, s_curr, valid_mask_dev, layer_indices,
                            1.0  # mask_ratio=1 表示计算全量相似度
                        )
                        
                        # attn_stack 和 mlp_stack 是每层的平均相似度
                        # 需要乘以有效token数量来得到总和
                        valid_count = valid_mask_dev.sum().item()
                        total_attn_cos_sim += (1-attn_stack).sum().item() * valid_count
                        total_mlp_cos_sim += (1-mlp_stack).sum().item() * valid_count
                    
                    valid_indices = valid_indices.to(self.config.main_device)
                    t_curr = self.teacher.norm(t_curr.to(self.config.main_device))
                    s_curr = self.student.norm(s_curr.to(self.config.main_device))
                    B, S, _ = t_curr.shape
                    
                    # --- 定性样本收集（单独计算，仅 store_count 条，内存可控）---
                    if enable_show_detail and len(sample_data['input_ids']) < num_display:
                        remaining = num_display - len(sample_data['input_ids'])
                        store_count = min(remaining, current_batch_size)
                        t_sample = t_curr[:store_count]
                        s_sample = s_curr[:store_count]
                        t_logits_sample = t_sample @ self.teacher.embed_tokens.weight.T
                        if self.config.enable_train_emb_projection:
                            s_logits_sample = s_sample @ V.T.to(t_sample.dtype) @ self.teacher.embed_tokens.weight.T
                        else:
                            s_logits_sample = s_sample @ self.student.embed_tokens.weight.T
                        sample_data['input_ids'].append(input_ids[:store_count].cpu())
                        sample_data['t_logits'].append(t_logits_sample.cpu())
                        sample_data['s_logits'].append(s_logits_sample.cpu())
                        sample_data['valid_mask'].append(valid_mask[:store_count].cpu())
                        del t_sample, s_sample, t_logits_sample, s_logits_sample
                    
                    # --- 仅提取 valid token 的 hidden states ---
                    t_curr_flat = t_curr.view(B * S, -1)
                    s_curr_flat = s_curr.view(B * S, -1)
                    valid_indices_main = valid_indices.to(t_curr.device)
                    t_valid = t_curr_flat[valid_indices_main]   # [N_valid, H]
                    s_valid = s_curr_flat[valid_indices_main]   # [N_valid, H]
                    del t_curr_flat, s_curr_flat, t_curr, s_curr  # 立即释放
                    
                    # --- 分 chunk 计算 logits 并即时计算所有指标 ---
                    chunk_size = 64
                    for i in range(0, t_valid.shape[0], chunk_size):
                        end_idx = min(i + chunk_size, t_valid.shape[0])
                        t_chunk = t_valid[i:end_idx]
                        s_chunk = s_valid[i:end_idx]
                        
                        t_log_chunk = t_chunk @ self.teacher.embed_tokens.weight.T
                        if self.config.enable_train_emb_projection:
                            s_log_chunk = s_chunk @ V.T.to(t_chunk.dtype) @ self.teacher.embed_tokens.weight.T
                        else:
                            s_log_chunk = s_chunk @ self.student.embed_tokens.weight.T
                        
                        # KL散度
                        s_prob = F.log_softmax(s_log_chunk / self.config.temperature, dim=-1)
                        t_prob = F.softmax(t_log_chunk / self.config.temperature, dim=-1)
                        total_kl_div += F.kl_div(s_prob, t_prob, reduction='sum').item()
                        
                        # Top-20
                        _, t_top20 = t_log_chunk.topk(20, dim=-1)
                        _, s_top20 = s_log_chunk.topk(20, dim=-1)
                        matches = (t_top20.unsqueeze(-1) == s_top20.unsqueeze(-2)).any(dim=-1).sum().item()
                        total_top20_retention += matches
                        
                        # Top-5
                        t_top5 = t_top20[:, :5]
                        s_top5 = s_top20[:, :5]
                        in_top5 = (s_top5.unsqueeze(-1) == t_top5.unsqueeze(-2)).any(-1).sum().item()
                        total_top5_acc += in_top5
                        
                        # Top-1
                        s_pred = s_top20[:, 0]
                        t_pred = t_top20[:, 0]
                        total_top1_acc += (s_pred == t_pred).sum().item()
                        
                        # Cosine similarity
                        chunk_sim = F.cosine_similarity(t_log_chunk, s_log_chunk, dim=-1).sum().item()
                        total_logits_cos += chunk_sim
                        
                        del t_log_chunk, s_log_chunk  # 每个chunk用完立即释放
                    
                    total_logit_tokens += valid_indices.numel()
                    del t_valid, s_valid
                    pbar.update(batch_size)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            data = {
                'kl_div': total_kl_div / total_logit_tokens,
                'top1_acc': total_top1_acc / total_logit_tokens,
                'top5_acc': total_top5_acc / (total_logit_tokens * 5),
                'top20_retention': total_top20_retention / (total_logit_tokens * 20),
                'logits_cos': total_logits_cos / total_logit_tokens,
                'attn_cos_sim': total_attn_cos_sim / (total_feature_tokens * num_layers),
                'mlp_cos_sim': total_mlp_cos_sim / (total_feature_tokens * num_layers),
                'logit_tokens': total_logit_tokens,
                'feature_tokens': total_feature_tokens,
                'samples': total_samples
            }
            
            if enable_show_detail:
                self._display_samples(data, sample_data, num_display)
            
            torch.cuda.empty_cache()
            return data



    def _display_samples(self, data, sample_data, num_display):
        """显示部分：打印指标报告和着色样本"""
        print(f"\n{'─'*60}")
        print(f"定量指标报告 (基于 {data['samples']} 样本):")
        print(f"{'─'*60}")
        print(f"  生成质量 (从valid tokens随机采样)")
        print(f"     - KL 散度:          {data['kl_div']:.4f}")
        print(f"     - Top-1 准确率:     {data['top1_acc']:.2%}")
        print(f"     - Top-5 保留率:     {data['top5_acc']:.2%}")
        print(f"     - Top-20 保留率:    {data['top20_retention']:.2%}")
        print(f"     - Logits 余弦相似度: {data['logits_cos']:.4f}")
        print(f"\n 中间层特征对齐 (仅valid tokens: {data['feature_tokens']})")
        print(f"     - Attn Mid 余弦相似度: {data['attn_cos_sim']:.4f}")
        print(f"     - MLP Mid 余弦相似度:  {data['mlp_cos_sim']:.4f}")
        print(f"{'─'*60}")
        
        print(f"\n{'='*20} 定性样本展示 (前 {num_display} 个) {'='*20}")
        
        COLOR = {
            'green': '\033[92m',
            'yellow': '\033[93m',
            'orange': '\033[38;5;208m',
            'red': '\033[91m',
            'reset': '\033[0m',
            'bold': '\033[1m',
        }
        
        sample_input_ids = torch.cat(sample_data['input_ids'], dim=0)[:num_display]
        sample_t_logits = torch.cat(sample_data['t_logits'], dim=0)[:num_display]
        sample_s_logits = torch.cat(sample_data['s_logits'], dim=0)[:num_display]
        sample_valid_mask = torch.cat(sample_data['valid_mask'], dim=0)[:num_display]
        
        for i in range(min(num_display, sample_input_ids.shape[0])):
            input_id = sample_input_ids[i]
            t_logit = sample_t_logits[i]  # [seq_len, vocab_size]
            s_logit = sample_s_logits[i]
            valid = sample_valid_mask[i]
            
            # 获取每个位置的top信息
            s_top1 = s_logit.argmax(dim=-1)  # [seq_len]
            _, t_top5 = t_logit.topk(5, dim=-1)  # [seq_len, 5]
            _, t_top20 = t_logit.topk(20, dim=-1)  # [seq_len, 20]
            
            # 构建着色文本
            colored_tokens = []
            for pos in range(input_id.shape[0]):
                if not valid[pos]:
                    continue  # 跳过padding
                
                token_id = input_id[pos].item()
                token = self.teacher.tokenizer.decode(token_id)
                
                s_pred = s_top1[pos].item()
                t_top5_set = set(t_top5[pos].tolist())
                t_top20_set = set(t_top20[pos].tolist())
                
                # 根据学生top1在教师中的排名着色
                if s_pred == t_top20[pos, 0].item():  # 教师top1
                    colored = f"{COLOR['green']}{COLOR['bold']}{token}{COLOR['reset']}"
                elif s_pred in t_top5_set:
                    colored = f"{COLOR['yellow']}{token}{COLOR['reset']}"
                elif s_pred in t_top20_set:
                    colored = f"{COLOR['orange']}{token}{COLOR['reset']}"
                else:
                    colored = f"{COLOR['red']}{token}{COLOR['reset']}"
                
                colored_tokens.append(colored)
            
            print(f"\n[样本 {i+1}]")
            print(f"  文本{''.join(colored_tokens[-200:])}")
            
            # 统计
            valid_positions = valid.sum().item()
            green_cnt = sum(1 for pos in range(input_id.shape[0]) 
                            if valid[pos] and s_top1[pos].item() == t_top20[pos, 0].item())
            yellow_cnt = sum(1 for pos in range(input_id.shape[0]) 
                            if valid[pos] and s_top1[pos].item() in t_top5[pos].tolist() 
                            and s_top1[pos].item() != t_top20[pos, 0].item())
            orange_cnt = sum(1 for pos in range(input_id.shape[0]) 
                            if valid[pos] and s_top1[pos].item() in t_top20[pos].tolist() 
                            and s_top1[pos].item() not in t_top5[pos].tolist())
            red_cnt = valid_positions - green_cnt - yellow_cnt - orange_cnt
            
            print(f"对齐分布: TOP1 {green_cnt} TOP5 {yellow_cnt} TOP20 {orange_cnt} OUT {red_cnt}")
    def print_gpu_memory_topk(self, k=20, device=None):
        """
        打印 GPU 上占用显存最大的前 k 类张量（按形状分组统计）
        修复：
        1. 兼容 torch.compile，跳过符号张量
        2. 基于物理存储地址去重
        3. 按形状分组统计，更直观地显示显存热点
        4. 显示张量的注册名称（named_parameters / named_buffers）
        """
        import torch.nn as nn

        gc.collect()
        objects = gc.get_objects()

        name_map = {}
        for obj in objects:
            if isinstance(obj, nn.Module):
                try:
                    for name, param in obj.named_parameters(recurse=True):
                        try:
                            ptr = param.untyped_storage().data_ptr()
                            if ptr not in name_map or len(name) > len(name_map[ptr]):
                                name_map[ptr] = name
                        except:
                            pass
                    for name, buf in obj.named_buffers(recurse=True):
                        try:
                            ptr = buf.untyped_storage().data_ptr()
                            if ptr not in name_map or len(name) > len(name_map[ptr]):
                                name_map[ptr] = name
                        except:
                            pass
                except:
                    pass

        unique_storages = {}
        for obj in objects:
            try:
                if torch.is_tensor(obj) and obj.is_cuda:
                    if any(isinstance(dim, torch.SymInt) for dim in obj.shape):
                        continue
                    ptr = obj.untyped_storage().data_ptr()
                    if ptr not in unique_storages:
                        unique_storages[ptr] = obj
                    else:
                        existing_obj = unique_storages[ptr]
                        if obj.is_leaf and not existing_obj.is_leaf:
                            unique_storages[ptr] = obj
            except:
                pass

        # 按设备分组
        device_tensors = {}
        for t in unique_storages.values():
            dev_id = t.get_device()
            if device is not None and dev_id != device:
                continue
            if dev_id not in device_tensors:
                device_tensors[dev_id] = []
            device_tensors[dev_id].append(t)

        if not device_tensors:
            print("No CUDA tensors found.")
            return

        for dev_id in sorted(device_tensors.keys()):
            tensors = device_tensors[dev_id]
            stats = {}
            # Key: (shape, dtype, type_str)
            # Value: {'count': int, 'total_size': int, 'single_size': int, 'names': set}

            for t in tensors:
                try:
                    size = t.untyped_storage().size()

                    # 判断类型
                    t_type = "Tensor"
                    if t.is_leaf and t.requires_grad:
                        t_type = "Leaf (Param)"
                    elif t.is_leaf:
                        t_type = "Leaf (Buffer)"

                    key = (tuple(t.shape), str(t.dtype), t_type)

                    if key not in stats:
                        stats[key] = {'count': 0, 'total_size': 0, 'single_size': size, 'names': set()}

                    stats[key]['count'] += 1
                    stats[key]['total_size'] += size

                    # ========== 新增：收集注册名称 ==========
                    ptr = t.untyped_storage().data_ptr()
                    if ptr in name_map:
                        stats[key]['names'].add(name_map[ptr])
                    # ========================================

                except:
                    pass

            # 按总大小排序
            sorted_stats = sorted(stats.items(), key=lambda x: x[1]['total_size'], reverse=True)

            print(f"\n{'='*20} GPU {dev_id} 显存分组统计 Top {min(k, len(sorted_stats))} {'='*20}")
            print(f"{'Count':<8} {'Shape':<30} {'Dtype':<15} {'Type':<15} {'Total Size (MB)':<15} {'Names'}")
            print("-" * 130)

            total_displayed_mem = 0
            for i, (key, val) in enumerate(sorted_stats[:k]):
                shape, dtype, t_type = key
                count = val['count']
                total_mb = val['total_size'] / (1024**2)
                total_displayed_mem += val['total_size']

                # ========== 新增：格式化名称显示 ==========
                names = sorted(val['names'])
                if names:
                    if len(names) <= 5:
                        names_str = ", ".join(names)
                    else:
                        names_str = ", ".join(names[:5]) + f", ... ({len(names) - 5} more)"
                    # 截断过长字符串
                    if len(names_str) > 100:
                        names_str = names_str[:97] + "..."
                else:
                    names_str = "-"


                print(f"{count:<8} {str(shape):<30} {dtype:<15} {t_type:<15} {total_mb:<15.2f} {names_str}")

            print("-" * 130)
            print(f"Displayed Total: {total_displayed_mem / (1024**2):.2f} MB")

            with torch.cuda.device(dev_id):
                print(f"GPU {dev_id} Total Allocated: {torch.cuda.memory_allocated() / (1024**2):.2f} MB")
                print(f"GPU {dev_id} Total Reserved:  {torch.cuda.memory_reserved() / (1024**2):.2f} MB")
            print("=" * 50)

        # 汇总
        print(f"\n{'='*20} 多 GPU 显存汇总 {'='*20}")
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                print(f"GPU {i} ({torch.cuda.get_device_name(i)}): "
                    f"Allocated={torch.cuda.memory_allocated(i) / (1024**2):.2f} MB, "
                    f"Reserved={torch.cuda.memory_reserved(i) / (1024**2):.2f} MB")
        print("=" * 50)
