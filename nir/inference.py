# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch


from nir.new_batch_topK_lib import Config, ImageLoader, NormalizationCalculator, ModelManager, Evaluator, StatisticalAnalyzer, ResultVisualizer, ResultSaver, denoising

import cv2
import numpy as np
from pathlib import Path     
import os   

######################################  
from nir.paramPy.config_fluid00 import config_fluid00
from nir.paramPy.config_rigid11 import config_rigid11 #双刚体
from nir.paramPy.config_rigid12 import config_rigid12 #单刚体
from nir.paramPy.config_soft00 import config_soft00
from nir.paramPy.config_A26_03 import config_A26_03 #最好的效果
from nir.paramPy.config_A26_03_01 import config_A26_03_01 #和03一样
from nir.paramPy.config_A26_03_01B import config_A26_03_01B #
from nir.paramPy.config_A26_03_01B2 import config_A26_03_01B2
from nir.paramPy.config_A26_03_01C import config_A26_03_01C #没软体            #下降、当相对流体消融下降的很少
from nir.paramPy.config_A26_03_01D import config_A26_03_01D #没软体和流体       #显著下降(流体很重要?)
from nir.paramPy.config_A26_03_01E import config_A26_03_01E #只有宽度减半的刚体    #显著下降
from nir.paramPy.config_A26_03_01F import config_A26_03_01F #用渐进式破坏软体干扰
from nir.paramPy.config_A26_03_01F2 import config_A26_03_01F2 #关闭软体运动
from nir.paramPy.config_A26_03_01G import config_A26_03_01G #自适应遮挡（指标不够高、但对照组有明显下降）
from nir.paramPy.config_A26_03_01H import config_A26_03_01H #自适应遮挡的初值为1
from nir.paramPy.config_A26_03_01I import config_A26_03_01I #自适应遮挡的初值为1+快收敛(指标和G相似)
from nir.paramPy.config_A26_03_01I2 import config_A26_03_01I2 #高迭代数         # myLastMethod
from nir.paramPy.config_A26_03_01I2_2 import config_A26_03_01I2_2 #减少血管MASK更新次数
from nir.paramPy.config_A26_03_01I2_3 import config_A26_03_01I2_3 #1I2的消融(快更新)
from nir.paramPy.config_A26_03_01I2_4 import config_A26_03_01I2_4 #1I2的消融(流体)
from nir.paramPy.config_A26_03_01I2_5 import config_A26_03_01I2_5 #1I2的消融(软体)
from nir.paramPy.config_A26_03_01I2_6 import config_A26_03_01I2_6 #1I2的消融(自适应模块)
from nir.paramPy.config_A26_03_01I2_7 import config_A26_03_01I2_7 #1I2的消融(sharp遮挡向量)
from nir.paramPy.config_A26_03_01I2_8 import config_A26_03_01I2_8 #1I2的消融(流体+软体)
from nir.paramPy.config_A26_03_01I2_9 import config_A26_03_01I2_9 #1I2的消融(无先验)
from nir.paramPy.config_A26_03_01I2_10 import config_A26_03_01I2_10 #1I2的消融(先验不更新) 
from nir.paramPy.config_A26_03_01I2_11 import config_A26_03_01I2_11 #1I2的消融(logMSE)
from nir.paramPy.config_A26_03_NIR import config_A26_03_NIR
from nir.paramPy.config_A26_03_DIP import config_A26_03_DIP
from nir.paramPy.config_A26_03_SN75 import config_A26_03_SN75
from nir.paramPy.config_A26_03_SN50 import config_A26_03_SN50
from nir.paramPy.config_A26_03_SN25 import config_A26_03_SN25
from nir.paramPy.config_A26_03_SN_J import config_A26_03_SN_J
from nir.paramPy.config_A26_03_SN_D import config_A26_03_SN_D
from nir.paramPy.config_A26_03_01I3 import config_A26_03_01I3 #超高迭代数
# from nir.paramPy.config_A26_03_01I4 import config_A26_03_01I4 #高迭代数 + 不确定学习 
from nir.paramPy.config_A26_03_01J import config_A26_03_01J #自适应中加强软体运动
from nir.paramPy.config_A26_03_01J2 import config_A26_03_01J2 #高迭代数         # *
from nir.paramPy.config_A26_03_01J3 import config_A26_03_01J3 #高迭代数+大batch
# from nir.paramPy.config_A26_03_01K import config_A26_03_01K #不确定学习
from nir.paramPy.config_A26_03_01L import config_A26_03_01L #rv:Log=>MSE
# from nir.paramPy.config_A26_03_01M import config_A26_03_01M #不确定: {S、F}
# from nir.paramPy.config_A26_03_01N import config_A26_03_01N #不确定: &sigmoid激活 [失败]
# from nir.paramPy.config_A26_03_01O import config_A26_03_01O #不确定: (便于后续消融分析的版本) [失败]
# from nir.paramPy.config_A26_03_01O1 import config_A26_03_01O1 #不确定: (只作用于刚体)
# from nir.paramPy.config_A26_03_01O2 import config_A26_03_01O2 #不确定: (只作用于软体)
# from nir.paramPy.config_A26_03_01O3 import config_A26_03_01O3 #不确定: (只作用于流体)
# from nir.paramPy.config_A26_03_01O4 import config_A26_03_01O4 #不确定: (add混合法)
# from nir.paramPy.config_A26_03_01O5 import config_A26_03_01O5 #不确定: (只作用于流体)(MSE_noUL)
# from nir.paramPy.config_A26_03_01P import config_A26_03_01P # 复现J2        # myLastMethod
# from nir.paramPy.config_A26_03_01P1 import config_A26_03_01P1 # 刚体:微弱的不确定性
# # from nir.paramPy.config_A26_03_01P2 import config_A26_03_01P2 # follow P (使用输入数据本身进行归一化)
# # from nir.paramPy.config_A26_03_01P3 import config_A26_03_01P3 # follow P1(使用输入数据本身进行归一化)
# from nir.paramPy.config_A26_03_01P4 import config_A26_03_01P4 # 不确定: 刚体:微弱的不确定性(纠正后)
# from nir.paramPy.config_A26_03_01P5 import config_A26_03_01P5 # 减少训练数据
# from nir.paramPy.config_A26_03_01P6 import config_A26_03_01P6 # 全部使用myLog
# from nir.paramPy.config_A26_03_01P7 import config_A26_03_01P7 # myLog_UL刚体
# from nir.paramPy.config_A26_03_01P8 import config_A26_03_01P8 # 关闭软体PE
# from nir.paramPy.config_A26_03_01P9 import config_A26_03_01P9 # MSE_UL刚体(sigmoid2)
# from nir.paramPy.config_A26_03_01P10 import config_A26_03_01P10 # MSE_UL刚体(square)
# from nir.paramPy.config_A26_03_01P11 import config_A26_03_01P11 # myLogSquare_noUL流体
# from nir.paramPy.config_A26_03_01P12 import config_A26_03_01P12 # 复现01P
# from nir.paramPy.config_A26_03_01P13 import config_A26_03_01P13 # 不确定: 前后帧变化快的地方不确定
# from nir.paramPy.config_A26_03_01P14 import config_A26_03_01P14 # 不确定: 加强不确定效果
from nir.paramPy.config_A26_03_01Q import config_A26_03_01Q #降低刚体运动的总复杂度
from nir.paramPy.config_A26_03_01Q1 import config_A26_03_01Q1 #流体层只关注血管
from nir.paramPy.config_A26_03_01Q2 import config_A26_03_01Q2 #完全复现01I2（myLastMethod）
from nir.paramPy.config_A26_03_01Q3 import config_A26_03_01Q3 #流体网络宽度加倍
from nir.paramPy.config_A26_03_01Q4 import config_A26_03_01Q4 #增加流体层数
from nir.paramPy.config_A26_03_01Q5 import config_A26_03_01Q5 #关闭软体运动网络
from nir.paramPy.config_A26_03_01Q6 import config_A26_03_01Q6 #流体训练不使用MASK
from nir.paramPy.config_A26_03_01Q7 import config_A26_03_01Q7 #二值化的遮挡训练
from nir.paramPy.config_A26_03_01Q8 import config_A26_03_01Q8 #去除detach
from nir.paramPy.config_A26_03_01Q9 import config_A26_03_01Q9 #myLog=>MSE
from nir.paramPy.config_A26_03_01Q10 import config_A26_03_01Q10 #ra:"R,S"
from nir.paramPy.config_A26_03_01Q11 import config_A26_03_01Q11 #关闭'动态MASK'
from nir.paramPy.config_A26_03_01R import config_A26_03_01R #降低刚体运动的总复杂度(新)
from nir.paramPy.config_A26_03_01R1 import config_A26_03_01R1 #软体消融

### 自适应无效、框架有效 ###
from nir.paramPy.config_A26_03_01R2 import config_A26_03_01R2 #刚体运动复杂度加4倍
from nir.paramPy.config_A26_03_01R3 import config_A26_03_01R3 #关闭“快收敛”
from nir.paramPy.config_A26_03_01R4 import config_A26_03_01R4 #关闭“自适应调整”
from nir.paramPy.config_A26_03_01R5 import config_A26_03_01R5 #关闭软体
from nir.paramPy.config_A26_03_01R6 import config_A26_03_01R6 #关闭流体
from nir.paramPy.config_A26_03_01R7 import config_A26_03_01R7 #关闭刚体运动

### 自适应无效、框架有效 ###
from nir.paramPy.config_A26_03_01R8 import config_A26_03_01R8 #刚体运动复杂度加8倍
from nir.paramPy.config_A26_03_01R9 import config_A26_03_01R9 #关闭“快收敛”
from nir.paramPy.config_A26_03_01R10 import config_A26_03_01R10 #关闭“自适应调整”
from nir.paramPy.config_A26_03_01R11 import config_A26_03_01R11 #关闭软体
from nir.paramPy.config_A26_03_01R12 import config_A26_03_01R12 #关闭流体

### 失败 ###
from nir.paramPy.config_A26_03_01R13 import config_A26_03_01R13 #刚体运动复杂度加16倍
from nir.paramPy.config_A26_03_01R14 import config_A26_03_01R14 #关闭“快收敛”
from nir.paramPy.config_A26_03_01R15 import config_A26_03_01R15 #关闭软体

###################################################################################
# “特征向量遮挡”模块的消融测试
from nir.paramPy.config_A26_03_02 import config_A26_03_02 #去除渐进式特征
from nir.paramPy.config_A26_03_02B import config_A26_03_02B
from nir.paramPy.config_A26_03_02F import config_A26_03_02F
from nir.paramPy.config_A26_03_02G import config_A26_03_02G #去除自适应特征

# # “联合重构约束”模块的消融测试(这里是否有效不重要)
# from nir.paramPy.config_A26_03_03G import config_A26_03_03G

# # “不确定学习”模块的消融测试
# from nir.paramPy.config_A26_03_04N import config_A26_03_04N # rv_eps=0
# from nir.paramPy.config_A26_03_04N1 import config_A26_03_04N1 # rv_eps=0.5

from nir.paramPy.config_test import config_test
from nir.paramPy.config_soft01 import config_A26_03_soft
# c0 = config_A26_03_01I2 #config_A26_03_soft#config_A26_03_SN_D #config_A26_03_DIP #config_A26_03_01I2 #config_A26_03_01I2


# 目前最重要的是获取论文所需的量化结果
# if True:
def getConfigs(configid00="PIAD"):
    '''
config_A26_03_01I2   *79.5 #高迭代数                # PIAD
config_A26_03_01I2_2 *77.4 #减少血管MASK更新次数     
config_A26_03_01I2_3 *78.9 #1I2的消融(快更新)       # without_FastUpdate
config_A26_03_01I2_4 *78.8 #1I2的消融(流体)         # without_Fluid
config_A26_03_01I2_5 *78.9 #1I2的消融(软体)         # without_Soft
config_A26_03_01I2_6 ***** #1I2的消融(自适应模块)   # without_DCA
config_A26_03_01I2_7 ***** #1I2的消融(sharp遮挡向量)# without_Smooth-a
config_A26_03_01I2_8 ***** #1I2的消融(流体+软体)    
config_A26_03_01I2_9 ***** #1I2的消融(分割先验模块) # without_SPI       #初始分割先验+动态分割先验
config_A26_03_01I2_10 ***** #1I2的消融(静态先验)    # without_DynPrior
config_A26_03_01I2_11 ***** #1I2的消融(logMSE)     # without_LogMSE
    '''
    inf00={
        "PIAD":config_A26_03_01I2,
        "without_FastUpdate":config_A26_03_01I2_3,
        "without_Fluid":config_A26_03_01I2_4,
        "without_Soft":config_A26_03_01I2_5,
        "without_DCA":config_A26_03_01I2_6,
        "without_Smooth-a":config_A26_03_01I2_7,
        "without_SPI":config_A26_03_01I2_9,
        "without_DynPrior":config_A26_03_01I2_10,
        "without_LogMSE":config_A26_03_01I2_11
    }
    c0 = inf00[configid00]
    

    # 初始化配置和各个管理器
    config = Config()
    model_manager = ModelManager()
    image_loader = ImageLoader(config.dataset_path, model_manager.transform)
    # norm_calculator = NormalizationCalculator(config.dataset_path, image_loader)
    #os.makedirs(save_masks_dir, exist_ok=True)
    
    # 设置参数
    threshold = 0.5
    block_cath = True    
    
    # ***--零、一些测试--*** ////基于刚体提取//// 
    # config_sim

    # ***--一、提取刚体--***
    # 1.1 双层刚体 CVAI-1257RAO0_CRA1
    '''
        --test4 : 效果较差
        --test5 : 使用了渐进式流体、效果略微提升
        --test6 : 只使用刚体、不使用流体
        --test7 : 流体只拟合血管区域
        --test8 : 流体使用位置编码，刚体效果相当不错
        --test9 : 软体拟合背景（软体没有拟合出任何有效信息）
        --test10: 背景损失函数 MSE=>myLog
        --test11: 两个刚体层
    '''    
    # config_rigid11,

    # 1.2 单层刚体 CVAI-2855RAO4_CRA35
    '''
        --test12: 单个刚体层 # 最终采用了12号运动#流体层进行渐进式学习 #有一个较好的效果 #测试了刚体是否运动对整体指标的影响
        --test13: 增加优化次数 epochs 0.625=>1.0
        --test14: 刚体纹理网络的深度增加 2=>3 ❌️
        --test15: 刚体运动网络的宽度减半 2*128 => 128 (对抖动没有明显影响)
        --test16: 刚体关注全部信息=>只关注背景信息
        --test17: 更改流体对应的损失函数：MSE=>myLog
        --test18: 流体层不进行渐进式遮挡
        --test19: 尝试优化流体效果❌️ （流体效果不错、但刚体效果很差）
        --test20: 再次尝试优化流体效果（流体效果虽然好，但是有波纹、这个波纹会和刚体相互影响造成瑕疵）
        --test21: 流体模块进行渐进式遮挡 流体效果不错
        --test22: 流体网络的宽度减半、并启用位置编码❌️ 流体拟合失败
        --test23: 关闭流体拟合 ❌️ 刚体效果很差
        --test24: 两个刚体层（流体的缺乏有效信息）
        --test25: 模糊辅助刚体，增加主刚体的深度、关闭流体位置编码 流体深度减半(主刚-辅刚-流体 3-2-2)❌️ 流体信息过多
                      似乎深度增加会降低模型的学习欲望
        --test26: 主刚-辅刚-流体 3-2-2 => 2-3-4 {效果：流体包含了较多的纹理}
        --test27: 主刚-辅刚-流体 2-3-4 => 3-3-8  流体宽度减半❌️较深的网络无法获取刚体信息
        --test28: 主刚-辅刚-流体 2-2-4
                       较高的层数容易出现螺纹，或许位置编码可以缓解这一现象{❌️❌️运动不正确}
        --test29: 增加主刚的宽度 {结果：有变化、但看不出质量的提升}
        --test30: 流体只学习血管 {刚体上有噪点}
        --test31: 降低流体宽度❌️❌️运动不正确
        --test32: 主刚运动网络的宽度加倍
        --test33: 主刚运动网络的宽度加倍、batch减半
        --test34: 增加主刚纹理信息
    ''' 
    # config_rigid12
    
    # ***--二、提取流体--***
    # config_fluid00,

    # ***--三、提取软体--***
    # config_soft00

    # ***--四、最佳效果--***
    # c0 = config_A26_03_01P1_1
    print("config-name:",c0["name"])
    
    # 定义多个配置
    configs = [#在短视频数据上的测试结果
        c0
    ]#不要重复做实验，要相信之前的结果
    #分析一下batch

    
    for c in configs:
        if not "normalization" in c:
            c["normalization"] = "orig"
        # print({"n":norm_calculator.calculate_mean_variance})
        # print("c[norm_method]",c["norm_method"])
        norm_calculator = NormalizationCalculator(
            config.dataset_path, 
            image_loader,
            None if c["normalization"] == "orig" else c["input_mode"] # 使用原始数据还是输入数据来计算归一化的均值和方差
            )
        c["norm_method"] = norm_calculator.calculate_mean_variance
        c["binarize"] = False
        # c["inferenceAll"] = False
        c["mergeMask"] = False

######################################


class PostProcessing:
    def __init__(self, inpath, outpath, progress_bar):
        self.inpath =inpath
        self.outpath= outpath
        self.progress_bar = progress_bar        
        self.update_masks()

    def update_masks(self):
        input_folder=self.inpath 
        output_folder=self.outpath
        print("input_folder",input_folder)
        print("output_folder",output_folder)
        """
        通过相邻帧更新所有mask图片
        
        参数:
            input_folder: 输入图片文件夹路径
            output_folder: 输出图片文件夹路径
        """
        # 创建输出文件夹
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        
        # 获取所有png文件并按名称排序
        mask_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.png')])
        
        if not mask_files:
            print(f"在文件夹 {input_folder} 中没有找到png文件")
            return
        
        # 一、处理第一帧：取前三帧的最大值
        if len(mask_files) >= 3:
            # 有至少3帧，第一帧取前3帧的最大值
            frame0 = cv2.imread(os.path.join(input_folder, mask_files[0]), cv2.IMREAD_GRAYSCALE)
            frame1 = cv2.imread(os.path.join(input_folder, mask_files[1]), cv2.IMREAD_GRAYSCALE)
            frame2 = cv2.imread(os.path.join(input_folder, mask_files[2]), cv2.IMREAD_GRAYSCALE)
            
            # 计算前三帧的最大值
            first_frame_max = np.maximum.reduce([frame0, frame1, frame2])
            cv2.imwrite(os.path.join(output_folder, mask_files[0]), first_frame_max)
        else:
            # 只有2帧，第一帧取前2帧的最大值
            frame0 = cv2.imread(os.path.join(input_folder, mask_files[0]), cv2.IMREAD_GRAYSCALE)
            frame1 = cv2.imread(os.path.join(input_folder, mask_files[1]), cv2.IMREAD_GRAYSCALE)
            
            if frame1.shape != frame0.shape:
                frame1 = cv2.resize(frame1, (frame0.shape[1], frame0.shape[0]))
            
            first_frame_max = np.maximum(frame0, frame1)
            cv2.imwrite(os.path.join(output_folder, mask_files[0]), first_frame_max)
        
        # 二、处理中间帧：M2(i) = max(M(i-1), M(i), M(i+1))
        for i in range(1, len(mask_files) - 1):
            # 读取前一张、当前和后一张mask
            prev_mask = cv2.imread(os.path.join(input_folder, mask_files[i-1]), cv2.IMREAD_GRAYSCALE)
            curr_mask = cv2.imread(os.path.join(input_folder, mask_files[i]), cv2.IMREAD_GRAYSCALE)
            next_mask = cv2.imread(os.path.join(input_folder, mask_files[i+1]), cv2.IMREAD_GRAYSCALE)
            
            # 计算三帧的最大值
            updated_mask = np.maximum.reduce([prev_mask, curr_mask, next_mask])
            
            # 保存更新后的mask
            output_path = os.path.join(output_folder, mask_files[i])
            cv2.imwrite(output_path, updated_mask)
            
            # if (i + 1) % 100 == 0:  # 每处理100帧打印一次进度
            #     print(f"已处理第 {i+1}/{len(mask_files)} 帧")
            self.progress_bar.set_postfix(p=f"已处理第 {i+1}/{len(mask_files)} 帧")
        
        # 三、处理最后一帧：取最后三帧的最大值
        if len(mask_files)>=3:
            # 有至少3帧，最后一帧取最后3帧的最大值
            frame_last3 = cv2.imread(os.path.join(input_folder, mask_files[-3]), cv2.IMREAD_GRAYSCALE)
            frame_last2 = cv2.imread(os.path.join(input_folder, mask_files[-2]), cv2.IMREAD_GRAYSCALE)
            frame_last1 = cv2.imread(os.path.join(input_folder, mask_files[-1]), cv2.IMREAD_GRAYSCALE)
            
            # 计算最后三帧的最大值
            last_frame_max = np.maximum.reduce([frame_last3, frame_last2, frame_last1])
            cv2.imwrite(os.path.join(output_folder, mask_files[-1]), last_frame_max)
        else:
            # 只有2帧，最后一帧取最后2帧的最大值（与第一帧相同）
            frame_last2 = cv2.imread(os.path.join(input_folder, mask_files[-2]), cv2.IMREAD_GRAYSCALE)
            frame_last1 = cv2.imread(os.path.join(input_folder, mask_files[-1]), cv2.IMREAD_GRAYSCALE)
            
            if frame_last2.shape != frame_last1.shape:
                frame_last2 = cv2.resize(frame_last2, (frame_last1.shape[1], frame_last1.shape[0]))
            
            last_frame_max = np.maximum(frame_last2, frame_last1)
            cv2.imwrite(os.path.join(output_folder, mask_files[-1]), last_frame_max)
        
        # print(f"所有帧处理完成！结果保存在: {output_folder}")

class Main:
    """多组结果综合比较分析器（整合了单对比较功能）"""
    
    def _get_patient_names(self):
        """获取所有患者名称"""
        return [name for name in os.listdir(self.config.dataset_path) 
                if os.path.isdir(os.path.join(self.config.dataset_path, name))]
    
    def _count_annotated_images(self, patient_names):
        """计算有标注的图像总数"""
        total_count = 0
        for patient_id in patient_names:
            # patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "ground_truth")
            patient_gt_path = os.path.join(self.config.dataset_path, patient_id, "decouple")
            if not os.path.exists(patient_gt_path):
                continue
                
            video_names = [name for name in os.listdir(patient_gt_path) 
                          if os.path.isdir(os.path.join(patient_gt_path, name))]
            
            for video_id in video_names:
                if "CATH" not in video_id:  # 只统计非导管视频
                    video_path = os.path.join(patient_gt_path, video_id,"A.rigid.main_non1")#每个视频的全部关键帧
                    total_count += len(os.listdir(video_path))
        
        return total_count
    
    def _get_normalization_params(self, config, patient_id, video_id):
        """获取归一化参数"""
        if config.get("precomputed", False):
            return 0, 1  # 预计算方法不需要归一化
        else:
            # 使用配置中指定的归一化方法
            norm_method = config["norm_method"]
            return norm_method(config["input_mode"], self.model_manager.transform, patient_id, video_id)
    
    def _get_input_image(self, config, patient_id, video_id, frame_id):
        """根据配置获取输入图像"""
        def s(image):
            from torchvision.utils import save_image
            path_save = os.path.join(self.config.root_path, "inputs", config['name'], video_id)
            os.makedirs(path_save, exist_ok=True)
            save_image(image, os.path.join(path_save,frame_id))
        
        def s2(image_noise): #保存提取的噪声图片
            from torchvision.utils import save_image
            path_save = os.path.join(self.config.root_path, "noiseLayer", config['name'], video_id)
            os.makedirs(path_save, exist_ok=True)
            save_image(image_noise, os.path.join(path_save,frame_id))

        if config.get("precomputed", True):
            # 预计算方法使用显示模式
            input_mode = config.get("input_mode_for_display", "orig") #读取指定键的值，若键不存在则使用默认值
        else:
            # 没有进行预计算的时候，模型推理方法使用自己的输入模式
            input_mode = config["input_mode"]
        
        # print(
        #     "input_mode",input_mode, 
        #     "patient_id:",patient_id, 
        #     "video_id:",video_id, 
        #     "frame_id",frame_id
        # )
        # return self.image_loader.load_image(input_mode, patient_id, video_id, frame_id)
        img = self.image_loader.load_image(input_mode, patient_id, video_id, frame_id)
        s(img)#保存到inputs文件夹中
        if "noise_label" in config:
            img_noise = self.image_loader.load_image(config["noise_label"], patient_id, video_id, frame_id)
            if not img_noise is None:
                s2(img_noise)
        return img
    
    def _normalize_image(self, config, img, mean, std):
        """根据配置对图像进行归一化"""
        if config.get("precomputed", False):
            return img  # 预计算方法不需要归一化
        else:
            return (img - mean) / std  # 模型推理方法需要归一化
        
    def _get_prediction2(self, config, model, img_norm, threshold, patient_id, video_id, frame_id):
        """获取预测结果"""
        def s(pred):
            from torchvision.utils import save_image
            if config["mergeMask"]:
                path_save = os.path.join(self.config.root_path, "outputs", config['name']+"-temp", video_id)
            else:
                path_save = os.path.join(self.config.root_path, "outputs", config['name'], video_id)
            os.makedirs(path_save, exist_ok=True)
            save_image(pred, os.path.join(path_save,frame_id))
        
        if config.get("precomputed", False):
            # 读取预计算的分割结果
            result_path_template = config["result_path_template"]
            pred_path = result_path_template.format(
                patientID=patient_id, 
                videoId=video_id, 
                frameId=frame_id
            )
            
            if os.path.exists(pred_path):
                pred = Image.open(pred_path).convert('L')
                pred_tensor = self.model_manager.transform(pred).unsqueeze(0).cuda()
                s(pred_tensor)
            else:
                raise FileNotFoundError(f"预计算预测结果不存在: {pred_path}")
        else:
            # 使用模型进行推理
            pred = model(img_norm)["pred"]
            s(pred)
    
    def _get_image_path(self, config, patient_id, video_id, frame_id):
        """获取图像路径"""
        if config.get("precomputed", False):
            # 预计算方法的结果路径
            result_path_template = config["result_path_template"]
            return result_path_template.format(
                patientID=patient_id, 
                videoId=video_id, 
                frameId=frame_id
            )
        else:
            # 模型推理方法的输入图像路径
            input_mode = config["input_mode"]
            return self.image_loader.IMAGE_PATHS[input_mode].format(
                dataset_path=self.config.dataset_path,
                patient_id=patient_id,
                video_id=video_id,
                frame_id=frame_id
            )
    
    def _apply_catheter_mask(self, pred_tag1, pred_tag2, gt_tensor):
        """
        应用导管掩码到预测结果
            mask_cath = torch.zeros_like(gt_tensor)
            mask_vessel = torch.zeros_like(gt_tensor)
            mask_cath[gt_tensor>0.75]=1
            mask_vessel[(gt_tensor>0.25) & (gt_tensor<0.75)]=1 
            gt_tensor = mask_vessel
            pred_tag1 = pred_tag1 * ( 1 - mask_cath )
            pred_tag2 = pred_tag2 * ( 1 - mask_cath )
        """
        # 重新计算导管掩码
        mask_cath = torch.zeros_like(gt_tensor)
        mask_cath[gt_tensor>0.75]=1
        # mask_cath
        # 这里需要根据实际的ground truth值来确定导管区域
        # 假设在之前的处理中已经正确设置了gt_tensor
        
        # 屏蔽导管区域的预测
        pred_tag1 = pred_tag1 * (1 - mask_cath)
        pred_tag2 = pred_tag2 * (1 - mask_cath)
        
        return pred_tag1, pred_tag2
    
    def __init__(self, config, model_manager, image_loader, 
                #  norm_calculator,
                 usedVideoId):
        self.config = config
        self.model_manager = model_manager
        self.image_loader = image_loader
        # self.norm_calculator = norm_calculator
        self.usedVideoId = usedVideoId
        self.statistical_analyzer = StatisticalAnalyzer()
        self.visualizer = ResultVisualizer()
        self.saver = ResultSaver()
    
    # ... 之前的其他方法保持不变 ...

    def inference0(self, configs, save_path="", block_cath=False, threshold=0.85,onlyInferGT=True):    
        """        
        参数:
            configs: 配置列表
            threshold: 分割阈值
            block_cath: 是否屏蔽导管区域
            
        返回:
            dict: 包含所有配置预测结果的字典
        """
        if len(configs)==0: return
        # 检查哪些配置需要模型
        need_model = any(not config.get("precomputed", False) for config in configs)
        
        # 初始化模型（如果需要）
        if need_model:
            param_path = "../DeNVeR_in/models_config/freecos_Seg.pt"
            model = self.model_manager.init_model(param_path)
        else:
            model = None
        
        # 获取所有患者
        patient_names = self._get_patient_names()
        
        # 1.计算总图像数量
        print("1/3 : 计算总图像数量")
        # total_images = self._count_annotated_images(patient_names)
        total_images = 0
        for patient_id in patient_names:
            if onlyInferGT:#***只收集有标注图片的预测结果***
                patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "ground_truth")
            else: #推理全部
                patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "images")
                
            video_names = [name for name in os.listdir(patient_gt_path) 
                          if os.path.isdir(os.path.join(patient_gt_path, name))]
            
            for video_id in video_names:
             if self.usedVideoId is None or video_id in self.usedVideoId:
                if "CATH" not in video_id:  # 只统计非导管视频   
                    # if onlyInferGT:#***只收集有标注图片的预测结果***
                    #     video_path = os.path.join(patient_gt_path, video_id,"A.rigid.main_non1")#每个视频的全部关键帧
                    # else: #推理全部
                    #     video_path = os.path.join(patient_gt_path, video_id,"A.rigid.main_non1")
                    video_path = os.path.join(patient_gt_path, video_id)
                    total_images += len(os.listdir(video_path))
                    # print("os.listdir(video_path)",os.listdir(video_path))
        print(f"总图像数量: {total_images}")
        
        # 2.推理分割每张图片
        print("2/3 : 推理分割每张图片")
        if True:
         with tqdm(total=total_images, desc="收集预测结果") as progress_bar:
            for patient_id in patient_names:
                """处理单个患者的所有配置预测结果"""
                # patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "ground_truth")
                patient_gt_path = os.path.join(self.config.dataset_path, patient_id, "decouple")
                
                video_names = [name for name in os.listdir(patient_gt_path) 
                            if os.path.isdir(os.path.join(patient_gt_path, name))]
                
                for video_id in video_names:#逐个视频进行处理
                 if self.usedVideoId is None or video_id in self.usedVideoId:
                    if "CATH" not in video_id:  # 只处理非导管视频 
                        if onlyInferGT:#***只收集有标注图片的预测结果***
                            patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "ground_truth")
                        else: #推理全部
                            patient_gt_path = os.path.join(self.config.dataset_path_gt, patient_id, "images")
                        # print("onlyInferGT:",onlyInferGT,"patient_gt_path:",patient_gt_path)

                        # 计算归一化参数（如果需要）
                        normalization_params = {}
                        for config in configs:
                            if not config.get("precomputed", False):
                                if False:
                                    if "processed_videos" in config and not config["processed_videos"] is None:
                                        if not (patient_id+"/"+video_id) in config["processed_videos"]:#如果这个视频的解耦没有被完成
                                            continue#跳过这个视频处理下一个视频
                                mean, std = self._get_normalization_params(config, patient_id, video_id) #我发现他在使用原视频的均值和方差，而不是去噪视频的均值和方差
                                normalization_params[config["name"]] = (mean, std) #计算这个视频的均值标准差
                        # print("normalization_params",normalization_params)

                        # video_names = [name for name in os.listdir(patient_gt_path) 
                        #   if os.path.isdir(os.path.join(patient_gt_path, name))]
                        # for video_id in video_names:
                        if False:#如果这个视频的解耦没有被完成就跳过
                            if "processed_videos" in configs[0]:
                                if not configs[0]["processed_videos"] is None:
                                    if not (patient_id+"/"+video_id) in configs[0]["processed_videos"]:#如果这个视频的解耦没有被完成
                                        continue#跳过这个视频处理下一个视频
                        if True:
                        # if self.usedVideoId is None or video_id in self.usedVideoId:
                            # if "CATH" not in video_id:  # 只统计非导管视频  
                                video_path = os.path.join(patient_gt_path, video_id)
                                for frame_id in os.listdir(video_path): #逐帧推理
                                    self._process_single_image_predictions(
                                        patient_id, video_id, frame_id, configs, model, threshold, 
                                        block_cath, normalization_params
                                    )#path_save = os.path.join(self.config.root_path, "outputs", config['name']+"-orig", video_id)
                                    progress_bar.update(1)
                        
        
        print("3/3 : 根据需要对分割结果进行后处理")
        num_video=0
        for patient_id in patient_names:
                patient_gt_path = os.path.join(self.config.dataset_path, patient_id, "decouple")
                video_names = [name for name in os.listdir(patient_gt_path) 
                            if os.path.isdir(os.path.join(patient_gt_path, name))]
                for video_id in video_names:
                    if "CATH" not in video_id:  # 只处理非导管视频
                        for config in configs:
                         if config["mergeMask"]:
                            num_video=num_video+1
        if configs and num_video>0:
         with tqdm(total=num_video, desc="收集预测结果") as progress_bar:
            for patient_id in patient_names:
                """处理单个患者的所有配置预测结果"""
                patient_gt_path = os.path.join(self.config.dataset_path, patient_id, "decouple")
                
                video_names = [name for name in os.listdir(patient_gt_path) 
                            if os.path.isdir(os.path.join(patient_gt_path, name))]
                
                for video_id in video_names:
                    if "CATH" not in video_id:  # 只处理非导管视频
                        for config in configs:
                         if config["mergeMask"]:
                            path_in = os.path.join(self.config.root_path, "outputs", config['name']+"-temp", video_id)
                            path_out = os.path.join(self.config.root_path, "outputs", config['name'], video_id)
                            PostProcessing(path_in, path_out,progress_bar)
                            progress_bar.update(1)

        # print("4/4 : 整理保存分割器的输入")

    def _process_single_image_predictions(self, patient_id, video_id, frame_id, configs, 
                                        model, threshold, block_cath, normalization_params):
        """处理单张图像的所有配置预测结果"""
        
        # 处理每个配置的预测
        for config in configs:
            config_name = config["name"]
            
            # 获取输入图像
            img = self._get_input_image(config, patient_id, video_id, frame_id)
            
            # 归一化处理（如果需要）
            # print('not config.get("precomputed", False)',not config.get("precomputed", False))
            # print('config_name in normalization_params',config_name in normalization_params)
            # print('not config.get("precomputed", False) and config_name in normalization_params',not config.get("precomputed", False) and config_name in normalization_params)
            # exit(0)
            if not config.get("precomputed", False) and config_name in normalization_params:
                mean, std = normalization_params[config_name]
                img_norm = self._normalize_image(config, img, mean, std)
            else:
                img_norm = img
            
            # 获取预测结果
            self._get_prediction2(config, model, img_norm, threshold, patient_id, video_id, frame_id)

import os
import shutil

def copy_file_contents(src_folder, dest_folder,newName):
    # 确保源文件夹存在
    if not os.path.exists(src_folder):
        print(f"源文件夹 {src_folder} 不存在，请检查路径！")
        return
    # 如果目标文件夹不存在，则创建它
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    if os.path.isfile(src_folder): # 如果是文件，则直接复制
        src_item_path = src_folder 
        dest_item_path = os.path.join( dest_folder,newName ) 
        shutil.copy2(src_item_path, dest_item_path)  # copy2 会保留文件的元数据

def myCopy(folder_path,folder2_path,tag):
    # folder_path = "xca_dataset_sub2" 
    # folder2_path = "xca_dataset_sub2_copy" 
    for userId in os.listdir(folder_path):
        path_gt_user=folder_path+"/"+userId+"/decouple"#/CVAI-1207LAO44_CRA29"
        path_gt_user2=folder2_path+"/"+userId+"/decouple"#/CVAI-1207LAO44_CRA29"
        videoId_list=os.listdir(path_gt_user)
        for videoId in videoId_list:
                path_gt_video=os.path.join(path_gt_user,videoId)
                
                if len(videoId.split("CATH"))==1:
                    source_path = os.path.join(folder_path+"/"+userId+"/decouple",videoId, tag)
                    dest_path = os.path.join(folder2_path, tag, videoId)
                    for frameId in os.listdir(source_path):
                        copy_file_contents(
                            os.path.join(source_path, frameId), 
                            dest_path, 
                            frameId
                        )

def getUsedVideoId(folder_path = "xca_dataset"): 
    usedVideoId = []
    for userId in os.listdir(folder_path):
        path_gt_user=folder_path+"/"+userId+"/ground_truth"#/CVAI-1207LAO44_CRA29"
        videoId_list=os.listdir(path_gt_user)
        for videoId in videoId_list:
                if len(videoId.split("CATH"))==1:
                    usedVideoId.append(videoId)#print(videoId)
    return usedVideoId


# from nir.param import configs 
def main(): 
    """主函数"""
    # 初始化配置和各个管理器
    config = Config()
    model_manager = ModelManager()
    image_loader = ImageLoader(config.dataset_path, model_manager.transform)
    # norm_calculator = NormalizationCalculator(config.dataset_path, image_loader)
    #os.makedirs(save_masks_dir, exist_ok=True)
    
    # 设置参数
    threshold = 0.5
    block_cath = True
    
    # 定义多个配置
    #可以相信的东西：静态刚体的纹理、无局部刚体的运动
    #刚体的局部运动
    #软体使用刚体的全局运动
    [#没有进行的测试
        # {#测试不同的平滑权重的影响（因为最终收敛到0了(在2000epoch之内)，所以我感觉权重影响不大）
        #     "decouple":{#解耦
        #         ########################
        #         "de-rigid":"1",
        #         "epoch":1000,          #只兼容了startDecouple1
        #         "tag":"A-03-smooth-e1000",#只兼容了startDecouple1
        #         "useSmooth":True,
        #         ########################
        #         "de-soft":None,
        #     },
        #     "name": "_016_02_noRigid1(b4000)",
        #     "precomputed": False,
        #     "input_mode": "A-02-smooth-e4000.rigid.main_non1",
        #     "norm_method": norm_calculator.calculate_mean_variance,
        #     "binarize": True,
        #     "inferenceAll": False,#True,#False,
        #     "mergeMask": False,
        # },
    ]
    if True: # #处理全部数据 ####
        import yaml
        script_path = os.path.abspath(__file__)
        ROOT1 = os.path.dirname(script_path)
        file_path = os.path.join(ROOT1, "../",'confs/newConfig.yaml')
        with open(file_path, 'r', encoding='utf-8') as file:
            config0 = yaml.safe_load(file)
        usedVideoId=getUsedVideoId(config0["my"]["datasetPath_rigid.in"])
    else:
        # usedVideoId = ['CVAI-2855LAO26_CRA31.2','CVAI-2855LAO26_CRA31.3','CVAI-2855LAO26_CRA31.4'] #None
        usedVideoId = ['CVAI-2855LAO26_CRA31.2']
        usedVideoId = ['CVAI-2855LAO26_CRA31.3']
        # usedVideoId = ['CVAI-2855LAO26_CRA31.5']
        # usedVideoId = ["CVAI-2855LAO26_CRA31_new"]
        usedVideoId = ['CVAI-1253LAO0_CAU29']
        usedVideoId = ['CVAI-1207LAO44_CRA29']
        # usedVideoId = ['CVAI-1207LAO44_CRA29','CVAI-1253LAO0_CAU29','CVAI-2174LAO42_CRA18','CVAI-2855LAO26_CRA31']

        # usedVideoId = [
        #     'CVAI-1207LAO44_CRA29', 'CVAI-1207RAO2_CAU30', 
        #     # 'CVAI-1247RAO30_CAU24', 'CVAI-1250LAO31_CRA27', 'CVAI-1250LAO50_CAU1', 
        #     # 'CVAI-1251LAO30_CRA19', 'CVAI-1251LAO59_CAU24', 'CVAI-1253LAO0_CAU29', 'CVAI-1253RAO29_CAU19', 
        #     # 'CVAI-1255LAO52_CAU1', 'CVAI-1255LAO57_CRA18'
        #     ]
        usedVideoId = [
            # "CVAI-2855RAO4_CRA35",
            # "CVAI-1264LAO33_CRA22"
            # "CVAI-1257RAO0_CRA1"
            # "CVAI-1264LAO50_CAU21" # 去噪算法提升最高的案例
            # "CVAI-1207LAO44_CRA29",
            # "CVAI-1264LAO50_CAU21",

            # "CVAI-1207LAO44_CRA29", #静止
            # "CVAI-2862RAO34_CAU6", #运动

            "CVAI-1207LAO44_CRA29"
            ]
    ''' 将视频在这里进行解耦 '''
    
    print("代码分为三个阶段:视频解耦->分割推理->对比分析")
    print("一、视频解耦部分")
    print("configs:",configs)
    for c in configs:
        if  "decouple" in c:
            c["decouple"]["name"]=c["name"]#用于给处理进度文件命名
            processed_videos=denoising(
                      c["decouple"],
                      testName=c["name"],
                      usedVideoId=usedVideoId,
                      dataset_path_gt=config.dataset_path_gt,
                      repeating=False,#True,#False,#True,#False, #True
                      )
        else:
            arguments=c
            progress_file = os.path.join(ROOT1, "progress_newBatch"+arguments["name"]+".json")
            if True:
                import yaml
                script_path = os.path.abspath(__file__)
                ROOT1 = os.path.dirname(script_path)
                file_path = os.path.join(ROOT1, "../",'confs/newConfig.yaml')
                with open(file_path, 'r', encoding='utf-8') as file:
                    config0 = yaml.safe_load(file)
                    progress_file = os.path.join(config0["my"]["filePathRoot"], "progress_newBatch"+arguments["name"]+".json")
            # 加载进度文件
            processed_videos = []#set()
            if os.path.exists(progress_file):
                try:
                    with open(progress_file, 'r', encoding='utf-8') as f:
                        import json
                        progress_data = json.load(f)
                        processed_videos = set(progress_data.get("processed_videos", []))
                        print(f"加载进度文件，已处理 {len(processed_videos)} 个视频")
                except Exception as e:
                    processed_videos=None
        c["processed_videos"]=processed_videos
    print("视频解耦完成!")
    # exit(0)

    print("二、分割推理部分")
    configs1=[]
    configs2=[]
    for c in configs:
        if (not "inferenceAll" in c) or (c["inferenceAll"]==False):
            c["inferenceAll"]=False
            configs1.append(c)
        else:
            configs2.append(c)

    # c = configs[0]
    # norm_calculator = NormalizationCalculator(
    #         config.dataset_path, 
    #         image_loader,
    #         None if c["normalization"] == "orig" else c["input_mode"] # 使用原始数据还是输入数据来计算归一化的均值和方差
    #         )
    main = Main(config, model_manager, image_loader, 
                # norm_calculator,
                usedVideoId)
    main.inference0(
        configs1, config.root_path + "/", block_cath, threshold,onlyInferGT=True
    )#推理全部图像
    main.inference0(
        configs2, config.root_path + "/", block_cath, threshold,onlyInferGT=False
    )#只推理有标签的图像

    # print("三、计算分割指标")
    ############################
    # main #

import torch
import gc
def memoryOpt():
    # 清空未使用的缓存
    torch.cuda.empty_cache()
    gc.collect()

    # 如果还在报错，强制同步并查看实际占用
    torch.cuda.synchronize()
    print(f"当前已分配: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    print(f"缓存占用: {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GB")
# print("flag01")
# exit(0)
if __name__ == "__main__":
    import sys
    configid00="PAID"
    if len(sys.argv)>=2:
        configid00=sys.argv[1]
    configs=getConfigs(configid00)
    if True:
            import yaml
            script_path = os.path.abspath(__file__)
            ROOT1 = os.path.dirname(script_path)
            file_path = os.path.join(ROOT1, "../",'confs/newConfig.yaml')
            print("file_path:",file_path)
            with open(file_path, 'r', encoding='utf-8') as file:
                config0 = yaml.safe_load(file)
                log_path = os.path.join(config0["my"]["filePathRoot"], "RunningTime.txt")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            f = open(log_path, "w", encoding="utf-8")
    def writeln(msg=""):
        f.write(msg + "\n")

    import time
    start = time.time()
    # memoryOpt()
    if False:
        main()
        exit(0)
    try:    
        main()#测试在训练过程中f1、recall、precise的变化
    except Exception as e:
        print(f"执行过程中发生错误: {e}")
    finally:
        print("GPU 个数为:",torch.cuda.device_count())
        for c in configs: 
            if "decouple" in c: print("name:",c["name"])
        end = time.time()
        h = (end - start)/(60*60)
        print('Running time: %s hours' % h) # print('运行时间: %s 秒' % (end - start))
        writeln('Running time: %s hours' % h)
        if False: # 用于在autoDL平台测试完自动关闭服务器
            os.system("ls") 
            os.system("/usr/bin/shutdown") # 推荐使用完整路径，确保脚本可靠执行
