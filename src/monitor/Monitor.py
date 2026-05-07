import time
import os
import json
import zipfile

class logger:
    def __init__(self):
        pass
    def warning(self,x):
        print(f'waring:{x}')
    def info(self,x):
        print(f'info:{x}')
    def error(self,x):
        print(f'error:{x}')

class Monitor:
    """
    监控类
    需要保存，提取，绘制数据

    以下为标准(扁平化):
    """
    {   
        'step':'xxx',
        'time':'xxx', #这是什么时候加入监控数据条目的
        'data_pos':'xxx',#这是数据批次在数据文件中的条目位置
        'main_loss':'xxx', #这是交叉熵损失
        'total_loss':'xxx', #这是总损失
        'is_stable_export':True, #是否固定专家
        'is_stable_GateNet':True, #是否固定门控网络
        'is_stable_Embedding':True, #是否固定嵌入层
        'forward_time':'xxx', #前向传播时间
        'backword_time':'xxx',    #反向传播时间
        'topk_value':['xxx','xxx'],  #topk的数值监控
        'combine':None,     #权重监控
        'topk_indices':None #token-专家分布
    } #或者没有记录，即为none

    
    def __init__(self,config,disable=False):
        self.data = []
        self.logger = logger()
        self.save_path = ""
        self.init_time = time.strftime("%Y%m%d%H%M%S")
        self.disable = disable
        self.init_data(config)
        pass


    def clear_data(self):
        self.data = []

    def init_data(self,config:dict):
        """
        初始化数据
        """
        self.data.append(
            {
                'config':config,
                'start_time':self.init_time
            }
        )
    def update_time(self,new_config):
        self.init_time = time.strftime("%Y%m%d%H%M%S")
        self.data = []
        self.init_data(new_config)
    def save(self):
        try:
            # 创建目录
            if self.disable:
                print('Monitor:不保存数据')
                return
            timestamp_str = self.init_time
            os.makedirs(self.save_path + 'monitor_data', exist_ok=True)
            os.makedirs(self.save_path + f"monitor_data/{timestamp_str}", exist_ok=True)
            os.makedirs(self.save_path + f"monitor_data/{self.init_time}", exist_ok=True)
            
            # 直接压缩到内存，然后写入zip文件
            zip_path = self.save_path + f"monitor_data/{self.init_time}/data.zip"
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # 将JSON数据转换为字符串
                json_str = json.dumps(self.data, indent=2)
                
                # 直接写入zip文件，不创建中间文件
                zipf.writestr('data.json', json_str)
        except Exception as e:
            print(e)
            self.logger.warning("未能成功保存日志结果")
            self.logger.warning(e)
    def load(self, file_path):
        # 确保文件路径有.zip扩展名
        if not file_path.endswith('.zip'):
            file_path += '.zip'
        
        # 从zip文件读取
        with zipfile.ZipFile(file_path, 'r') as zipf:
            # 读取压缩包内的data.json
            with zipf.open('data.json') as f:
                data = json.load(f)
        
        self.data = data

    def add_step(self,step):
        self.data.append(
            {
                'step':step,
                'time':time.strftime("%Y%m%d%H%M%S"),
                'static_time':time.time(),
            }
        )
        #print(self.data)
    def add_data(self,step,key,value):
        """
        添加训练数据
        """
        #print(self.data)
        try:
            data = self.data[step]
        except:
            for i in self.data:
                if i.get('step',None) == step:
                    data = i

        #print(self.data)
        #print(step)
        #print(key,value)
        if data['step'] == step:
            data[key] = value
    def add_data_batch(self,step,new_data):
        """
        批量添加数据
        """
        for key,value in new_data.items():
            self.add_data(step=step,key=key,value=value)

    def get_data_step(self,step,key):
        """
        获取一步的数据

        """
        data = self.data[step]
        if data['step'] == step:
            return data.get(key,None)
        else:
            self.logger.warning(f"获取数据{step}:{key}失败,未找到对应条目")
            return None

    def get_data_all(self,key):
        """
        获取这个key的所有数据
        """
        result = []
        for data in self.data[1:]:
            result.append(data.get(key,None))
        return result
    
