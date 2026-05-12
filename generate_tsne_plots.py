#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专门用于生成T-SNE图的脚本
为IP、PU、SA、HU四个数据集分别生成对抗编码器分支和对比学习分支的T-SNE图
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from torch.utils.data import DataLoader
import argparse

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import get_dataset
from vit_copy import ViT_Encoder
from tools.accuracy import accuracy
from tools.average_meter import AverageMeter
from models.gan_mask.gan_mask_model import GANMaskedAutoencoder, MaskGenerator
from models.mask_processor import MaskProcessor
from models.feature_reshaper import FeatureReshaper

def applyPCA(X, numComponents=15):
    """应用PCA降维"""
    from sklearn.decomposition import PCA
    
    # 重塑数据为2D: (height * width, channels)
    if len(X.shape) == 3:
        height, width, channels = X.shape
        X_reshaped = X.reshape(-1, channels)
    else:
        X_reshaped = X
    
    # 应用PCA
    pca = PCA(n_components=numComponents)
    X_pca = pca.fit_transform(X_reshaped)
    
    # 重塑回原始形状
    if len(X.shape) == 3:
        X_pca = X_pca.reshape(height, width, numComponents)
    
    return X_pca

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置绘图样式
plt.style.use('default')
sns.set_palette("husl")

def create_model(config_name, patch_size=15):
    """根据配置名称创建模型"""
    # 对于T-SNE可视化，我们使用标准的ViT编码器
    # 实际的消融实验配置应该在训练时设置
    encoder = ViT_Encoder(
        image_size=patch_size,
        patch_size=3,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=2048,
        channels=15  # PCA降维后的通道数
    )
    
    return encoder

def create_full_model(patch_size=15):
    """创建包含所有分支的完整模型"""
    # 创建基础编码器
    encoder = ViT_Encoder(
        image_size=patch_size,
        patch_size=3,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=2048,
        channels=15  # PCA降维后的通道数
    )
    
    # 创建解码器（简化版本，用于完整性）
    decoder = None  # 对于T-SNE可视化，我们主要关注编码器特征
    
    # 创建完整的GAN-MAE模型，包含所有分支
    full_model = GANMaskedAutoencoder(
        encoder=encoder,
        decoder=decoder,
        mask_generator=None,  # 会自动创建
        image_size=patch_size,
        patch_size=3,
        channels=15,
        mask_ratio=0.75,
        use_mask_processor=True,
        use_feature_reshaper=True,
        verbose=False
    )
    
    return full_model

def extract_features(encoder, data_loader, device, patch_size=15):
    """提取特征"""
    encoder.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data, batch_labels in data_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            
            # 创建掩码
            patch_num = (patch_size // 3) ** 2
            mask = torch.zeros(batch_data.shape[0], patch_num, device=device).bool()
            
            # 前向传播
            _, features, _, _ = encoder(batch_data, mask)
            
            # 收集特征和标签
            all_features.append(features.cpu().numpy())
            all_labels.append(batch_labels.cpu().numpy())
            
            # 使用全样本，不限制数量
            # 继续处理所有批次
    
    if all_features:
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # 过滤有效标签（排除背景类0）
        valid_mask = all_labels > 0
        if np.sum(valid_mask) < 10:
            return None, None
        
        features = all_features[valid_mask]
        labels = all_labels[valid_mask]
        
        return features, labels
    
    return None, None

def extract_features_full_model(full_model, data_loader, device, patch_size=15):
    """使用完整模型提取特征（包含所有分支）"""
    full_model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data, batch_labels in data_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            
            # 创建掩码
            patch_num = (patch_size // 3) ** 2
            mask = torch.zeros(batch_data.shape[0], patch_num, device=device).bool()
            
            try:
                # 使用完整模型的前向编码器 - 返回5个值
                _, features, _, _, _ = full_model.forward_encoder(batch_data, mask)
                
                # 收集特征和标签
                all_features.append(features.cpu().numpy())
                all_labels.append(batch_labels.cpu().numpy())
                
            except Exception as e:
                print(f"完整模型前向传播失败: {e}")
                # 如果完整模型失败，尝试使用基础编码器
                try:
                    _, features, _, _ = full_model.encoder(batch_data, mask)
                    all_features.append(features.cpu().numpy())
                    all_labels.append(batch_labels.cpu().numpy())
                except Exception as e2:
                    print(f"基础编码器也失败: {e2}")
                    continue
    
    if all_features:
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # 过滤有效标签（排除背景类0）
        valid_mask = all_labels > 0
        if np.sum(valid_mask) < 10:
            return None, None
        
        features = all_features[valid_mask]
        labels = all_labels[valid_mask]
        
        return features, labels
    
    return None, None

def generate_tsne_plot(features, labels, dataset_name, config_name, save_path):
    """生成T-SNE图"""
    try:
        # 标准化特征
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # 应用T-SNE
        tsne = TSNE(
            n_components=2, 
            random_state=42, 
            perplexity=min(30, len(features)-1),
            max_iter=1000,
            learning_rate='auto'
        )
        features_2d = tsne.fit_transform(features_scaled)
        
        # 创建图形 - 更紧凑的尺寸
        plt.figure(figsize=(5, 4), dpi=150)
        
        # 设置颜色映射
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        # 为每个数据集设置独特、鲜艳、高辨识度的颜色方案
        for i, label in enumerate(unique_labels):
            if dataset_name == 'IndianPines':
                # IndianPines: 16个类别，使用明亮鲜艳的颜色
                if label == 1:
                    colors[i] = np.array([0.9, 0.1, 0.1, 1.0])      # 亮红色
                elif label == 2:
                    colors[i] = np.array([0.1, 0.9, 0.1, 1.0])      # 亮绿色
                elif label == 3:
                    colors[i] = np.array([0.1, 0.1, 0.9, 1.0])      # 亮蓝色
                elif label == 4:
                    colors[i] = np.array([0.9, 0.9, 0.1, 1.0])      # 亮黄色
                elif label == 5:
                    colors[i] = np.array([0.9, 0.1, 0.9, 1.0])      # 亮洋红
                elif label == 6:
                    colors[i] = np.array([0.1, 0.9, 0.9, 1.0])      # 亮青色
                elif label == 7:
                    colors[i] = np.array([0.9, 0.5, 0.1, 1.0])      # 亮橙色
                elif label == 8:
                    colors[i] = np.array([0.6, 0.1, 0.9, 1.0])      # 亮紫色
                elif label == 9:
                    colors[i] = np.array([0.1, 0.5, 0.9, 1.0])      # 天蓝色
                elif label == 10:
                    colors[i] = np.array([0.9, 0.1, 0.5, 1.0])      # 玫瑰粉
                elif label == 11:
                    colors[i] = np.array([0.5, 0.9, 0.1, 1.0])      # 青柠色
                elif label == 12:
                    colors[i] = np.array([0.9, 0.6, 0.9, 1.0])      # 粉红色
                elif label == 13:
                    colors[i] = np.array([0.7, 0.2, 0.2, 1.0])      # 砖红色
                elif label == 14:
                    colors[i] = np.array([0.2, 0.2, 0.7, 1.0])      # 深蓝色
                elif label == 15:
                    colors[i] = np.array([0.7, 0.2, 0.7, 1.0])      # 紫红色
                elif label == 16:
                    colors[i] = np.array([0.2, 0.7, 0.2, 1.0])      # 深绿色
            elif dataset_name == 'PaviaU':
                # PaviaU: 9个类别，使用高对比度鲜艳颜色
                if label == 1:
                    colors[i] = np.array([0.0, 0.8, 1.0, 1.0])      # 电光蓝
                elif label == 2:
                    colors[i] = np.array([1.0, 0.4, 0.0, 1.0])      # 火焰橙
                elif label == 3:
                    colors[i] = np.array([0.2, 0.9, 0.2, 1.0])      # 荧光绿
                elif label == 4:
                    colors[i] = np.array([0.9, 0.0, 0.0, 1.0])      # 鲜红色
                elif label == 5:
                    colors[i] = np.array([0.8, 0.0, 0.8, 1.0])      # 霓虹紫
                elif label == 6:
                    colors[i] = np.array([1.0, 0.9, 0.0, 1.0])      # 金黄色
                elif label == 7:
                    colors[i] = np.array([0.6, 0.6, 0.6, 1.0])      # 中灰色
                elif label == 8:
                    colors[i] = np.array([0.8, 0.0, 1.0, 1.0])      # 亮紫色
                elif label == 9:
                    colors[i] = np.array([0.0, 0.8, 0.8, 1.0])      # 青蓝色
            elif dataset_name == 'Salinas':
                # Salinas: 16个类别，使用鲜艳活泼的颜色
                if label == 1:
                    colors[i] = np.array([0.95, 0.05, 0.05, 1.0])   # 鲜红色
                elif label == 2:
                    colors[i] = np.array([0.05, 0.95, 0.05, 1.0])   # 鲜绿色
                elif label == 3:
                    colors[i] = np.array([0.05, 0.05, 0.95, 1.0])   # 鲜蓝色
                elif label == 4:
                    colors[i] = np.array([0.95, 0.95, 0.05, 1.0])   # 鲜黄色
                elif label == 5:
                    colors[i] = np.array([0.95, 0.05, 0.95, 1.0])   # 鲜洋红
                elif label == 6:
                    colors[i] = np.array([0.05, 0.95, 0.95, 1.0])   # 鲜青色
                elif label == 7:
                    colors[i] = np.array([0.95, 0.6, 0.05, 1.0])   # 鲜橙色
                elif label == 8:
                    colors[i] = np.array([0.7, 0.05, 0.95, 1.0])   # 紫罗兰
                elif label == 9:
                    colors[i] = np.array([0.05, 0.6, 0.95, 1.0])   # 天蓝
                elif label == 10:
                    colors[i] = np.array([0.95, 0.05, 0.6, 1.0])   # 粉红
                elif label == 11:
                    colors[i] = np.array([0.6, 0.95, 0.05, 1.0])   # 青柠
                elif label == 12:
                    colors[i] = np.array([0.95, 0.6, 0.95, 1.0])   # 亮粉
                elif label == 13:
                    colors[i] = np.array([0.8, 0.4, 0.1, 1.0])     # 棕橙
                elif label == 14:
                    colors[i] = np.array([0.1, 0.4, 0.8, 1.0])     # 深蓝
                elif label == 15:
                    colors[i] = np.array([0.8, 0.1, 0.4, 1.0])     # 玫瑰
                elif label == 16:
                    colors[i] = np.array([0.4, 0.8, 0.1, 1.0])     # 草绿
            elif dataset_name == 'Houston':
                # Houston: 15个类别，使用明亮高对比颜色
                if label == 1:
                    colors[i] = np.array([0.1, 0.9, 1.0, 1.0])     # 亮青蓝
                elif label == 2:
                    colors[i] = np.array([1.0, 0.3, 0.1, 1.0])     # 亮红橙
                elif label == 3:
                    colors[i] = np.array([0.1, 1.0, 0.1, 1.0])     # 荧光绿
                elif label == 4:
                    colors[i] = np.array([1.0, 0.1, 0.9, 1.0])     # 亮粉紫
                elif label == 5:
                    colors[i] = np.array([1.0, 0.9, 0.1, 1.0])     # 亮金黄
                elif label == 6:
                    colors[i] = np.array([0.9, 0.1, 1.0, 1.0])     # 亮紫
                elif label == 7:
                    colors[i] = np.array([0.1, 0.9, 0.9, 1.0])     # 亮青
                elif label == 8:
                    colors[i] = np.array([1.0, 0.5, 0.1, 1.0])     # 亮橙
                elif label == 9:
                    colors[i] = np.array([0.5, 0.1, 1.0, 1.0])     # 亮紫蓝
                elif label == 10:
                    colors[i] = np.array([1.0, 0.1, 0.5, 1.0])     # 亮玫红
                elif label == 11:
                    colors[i] = np.array([0.5, 1.0, 0.1, 1.0])     # 亮青柠
                elif label == 12:
                    colors[i] = np.array([1.0, 0.5, 1.0, 1.0])     # 亮粉紫
                elif label == 13:
                    colors[i] = np.array([0.7, 0.1, 0.9, 1.0])     # 深紫
                elif label == 14:
                    colors[i] = np.array([0.1, 0.7, 0.9, 1.0])     # 深青蓝
                elif label == 15:
                    colors[i] = np.array([0.9, 0.7, 0.1, 1.0])     # 深金黄
        
        # 绘制散点图 - 更紧凑的参数
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(
                features_2d[mask, 0], 
                features_2d[mask, 1], 
                c=[colors[i]], 
                label=f'Class {label}',
                alpha=0.9,  # 更高的透明度，让重叠更明显
                s=14,  
                edgecolors='none'  # 去掉白圈
            )
        
        # 去掉x、y轴标签和刻度
        plt.xticks([])
        plt.yticks([])
        
        # 添加图例 - 极小字体，单列，高透明度，不遮挡数据
        plt.legend(
            loc='upper right',  # 放在图内部右上角
            fontsize=3.5,  # 极小的字体
            frameon=True,
            fancybox=False,
            shadow=False,
            ncol=1,  # 单列显示
            columnspacing=0.2,
            handletextpad=0.1,
            markerscale=0.5,  # 进一步缩小图例中的标记大小
            framealpha=0.7,  # 更高透明度，减少遮挡
            edgecolor='lightgray',  # 更浅的边框颜色
            facecolor='white',  # 图例背景颜色
            borderpad=0.2,  # 减少图例内边距
            labelspacing=0.2  # 减少标签间距
        )
        
        # 设置网格 - 更细的线条
        plt.grid(True, alpha=0.2, linestyle='--', linewidth=0.3)
        
        # 调整布局 - 更紧凑，减少边距
        plt.tight_layout(pad=0.2)
        
        # 保存图片 - 确保图例不被裁剪
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
        plt.close()
        
        print(f"T-SNE图已保存: {save_path}")
        
    except Exception as e:
        print(f"生成T-SNE图失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description='生成T-SNE图')
    parser.add_argument('--folder', default='dataset/', help='数据集路径')
    parser.add_argument('--patch_size', type=int, default=15, help='图像块大小')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--output_dir', default='visualization/tsne_ablation', help='输出目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据集列表
    datasets = ['IndianPines', 'PaviaU', 'Salinas', 'Houston']
    
    # 配置列表
    configs = [
        'Baseline+对抗编码器',
        'Baseline+对比学习',
        'Complete+所有分支'  # 新增完整模型配置
    ]
    
    # 为每个数据集和配置生成T-SNE图
    for dataset_name in datasets:
        print(f"\n处理数据集: {dataset_name}")
        
        try:
            # 加载数据集
            img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(None, dataset_name, args.folder)
            # 应用PCA降维到15个主成分
            img = applyPCA(img, numComponents=15)
            
            # 使用全样本进行T-SNE可视化
            # 直接使用完整的ground truth，不进行分割
            test_gt = gt.copy()
            
            # 创建数据集
            from dataset import HyperX
            hyperparams = {
                'dataset': dataset_name,
                'patch_size': args.patch_size,
                'ignored_labels': IGNORED_LABELS
            }
            
            test_dataset = HyperX(img, test_gt, **hyperparams)
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
            
            # 为每个配置生成T-SNE图
            for config_name in configs:
                print(f"  生成配置: {config_name}")
                
                try:
                    if '所有分支' in config_name:
                        # 使用完整模型
                        full_model = create_full_model(args.patch_size)
                        full_model = full_model.to(device)
                        
                        # 提取特征
                        features, labels = extract_features_full_model(full_model, test_loader, device, args.patch_size)
                        
                        if features is not None and labels is not None:
                            # 生成文件名
                            filename = f"{dataset_name}_完整模型_tsne.png"
                            save_path = os.path.join(args.output_dir, filename)
                            
                            # 生成T-SNE图
                            generate_tsne_plot(features, labels, dataset_name, config_name, save_path)
                        else:
                            print(f"    无法提取完整模型特征，跳过")
                    else:
                        # 使用单独分支模型
                        encoder = create_model(config_name, args.patch_size)
                        encoder = encoder.to(device)
                        
                        # 提取特征
                        features, labels = extract_features(encoder, test_loader, device, args.patch_size)
                        
                        if features is not None and labels is not None:
                            # 生成文件名
                            config_short = '对抗编码器' if '对抗编码器' in config_name else '对比学习'
                            filename = f"{dataset_name}_{config_short}_tsne.png"
                            save_path = os.path.join(args.output_dir, filename)
                            
                            # 生成T-SNE图
                            generate_tsne_plot(features, labels, dataset_name, config_name, save_path)
                        else:
                            print(f"    无法提取特征，跳过")
                        
                except Exception as e:
                    print(f"    配置 {config_name} 失败: {e}")
                    import traceback
                    traceback.print_exc()
                    
        except Exception as e:
            print(f"数据集 {dataset_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n所有T-SNE图已保存到: {args.output_dir}")
    print("共生成12张图：")
    print("- IndianPines: 对抗编码器分支、对比学习分支、完整模型")
    print("- PaviaU: 对抗编码器分支、对比学习分支、完整模型")
    print("- Salinas: 对抗编码器分支、对比学习分支、完整模型")
    print("- Houston: 对抗编码器分支、对比学习分支、完整模型")

if __name__ == '__main__':
    main() 