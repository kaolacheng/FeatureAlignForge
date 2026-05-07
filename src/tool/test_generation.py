from src.model_loader.Costom_Model import Costom_Model,Costom_Config
from src.model_loader.Qwen3_Model import Qwen3_Model
from src.config.Config import Config
import torch
from transformers import AutoConfig,AutoTokenizer
class test:
    def __init__(self):
        self.config = Config()
    def load_teacher(self):
        qwen_config = AutoConfig.from_pretrained(self.config.qwen_config_path, trust_remote_code=True)
        self.model_config = qwen_config
        self.teacher =  Qwen3_Model(
            config=qwen_config, 
            tokenizer=AutoTokenizer.from_pretrained(self.config.qwen_config_path, trust_remote_code=True),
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
            'hidden_size':self.config.student_hidden_dim
        })
        if self.config.enable_train_emb_projection:
            self.student = Costom_Model(self.stu_config,device_list=self.config.device_list,v=v)
        else:
            self.student = Costom_Model(self.stu_config,device_list=self.config.device_list,emb_weight=compressed)
        
        self.student.load_state_dict(
            torch.load(r'cache/model_test_lite.pt', map_location=torch.device('cpu')),
            strict=False  # ← 关键参数
        )
        self.student.apply_device_map()
    def load_student(self,path):
        self.student = Costom_Model(config=self.model_config,device_list=self.config.device_list)
        self.student.load_state_dict(torch.load(f=path))
