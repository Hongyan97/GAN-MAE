import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import data
import numpy as np
import argparse
import warnings
import datetime
import os
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import copy
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import random
import time
from einops import rearrange
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F
from torch.utils import data as torch_data
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
import numpy as np
import warnings
import datetime
import os
from torch.cuda.amp import autocast, GradScaler
from matplotlib.patches import Patch

from vit_copy import ViT_Encoder, ViT_Decoder, pretrain_MAE_VC, ViT
from dataset import get_dataset, HyperX
from utils import RandomMaskingGenerator, camel_to_snake, get_device, sample_gt, compute_imf_weights, metrics, logger, display_dataset, count_sliding_window, sliding_window, grouper, FocalLoss
from models.gan_mask.gan_mask_model import MaskGenerator, GANMaskedAutoencoder, generator_loss, encoder_loss
from visualization import Visualizer  # 导入可视化器

def create_mask(batch_size, patch_num, mask_ratio, device):
    """根据掩码比例创建掩码"""
    mask = torch.zeros(batch_size, patch_num, device=device).bool()
    num_masked = int(patch_num * mask_ratio)
    for i in range(batch_size):
        mask_indices = torch.randperm(patch_num)[:num_masked]
        mask[i, mask_indices] = True  # True表示被掩码
    return mask

def plot_classification_comparison(gt_map, pred_map, dataset_name, save_path):
    """
    绘制分类对比图：真实标签 vs 预测结果
    
    参数:
    - gt_map: 真实标签地图
    - pred_map: 预测结果地图
    - dataset_name: 数据集名称
    - save_path: 保存路径
    """
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    fig.suptitle(f'{dataset_name} Classification Comparison', fontsize=16, fontweight='bold')
    
    # 获取所有类别（排除背景类0）
    unique_classes = np.unique(gt_map)
    unique_classes = unique_classes[unique_classes > 0]  # 排除背景类
    
    # 使用与IndianPines_classification_map.png相同的颜色映射
    # 这些颜色是基于你提供的图片中的颜色选择的
    colors = [
        '#1f77b4',  # 深蓝色
        '#ff7f0e',  # 橙色
        '#2ca02c',  # 绿色
        '#d62728',  # 红色
        '#9467bd',  # 紫色
        '#8c564b',  # 棕色
        '#e377c2',  # 粉色
        '#7f7f7f',  # 灰色
        '#bcbd22',  # 黄绿色
        '#17becf',  # 青色
        '#a6cee3',  # 浅蓝色
        '#fb9a99',  # 浅红色
        '#fdbf6f',  # 浅橙色
        '#cab2d6',  # 浅紫色
        '#ffff99',  # 浅黄色
        '#b15928',  # 深棕色
        '#f0027f',  # 洋红色
        '#386cb0',  # 蓝灰色
    ]
    
    # 如果类别数量超过预定义颜色，则循环使用
    color_map = {}
    for i, cls in enumerate(unique_classes):
        color_map[cls] = colors[i % len(colors)]
    
    # 绘制真实标签
    ax1.set_title('Ground Truth', fontsize=14, fontweight='bold')
    # 创建自定义颜色映射的图像
    gt_colored = np.zeros((*gt_map.shape, 3))
    for cls in unique_classes:
        mask = gt_map == cls
        color = plt.matplotlib.colors.to_rgb(color_map[cls])
        gt_colored[mask] = color
    ax1.imshow(gt_colored)
    
    ax1.set_xlabel('X', fontsize=12)
    ax1.set_ylabel('Y', fontsize=12)
    ax1.grid(False)
    ax1.set_aspect('equal')
    
    # 绘制预测结果
    ax2.set_title('Prediction', fontsize=14, fontweight='bold')
    # 创建自定义颜色映射的图像
    pred_colored = np.zeros((*pred_map.shape, 3))
    for cls in unique_classes:
        mask = pred_map == cls
        color = plt.matplotlib.colors.to_rgb(color_map[cls])
        pred_colored[mask] = color
    ax2.imshow(pred_colored)
    
    ax2.set_xlabel('X', fontsize=12)
    ax2.set_ylabel('Y', fontsize=12)
    ax2.grid(False)
    ax2.set_aspect('equal')
    
    # 创建图例
    legend_elements = [Patch(facecolor=color_map[cls], label=f'Class {cls}') 
                      for cls in unique_classes]
    
    # 将图例放在图形下方
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.02), 
              ncol=min(8, len(unique_classes)), fontsize=10)
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15, top=0.9)
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"分类对比图已保存至: {save_path}")
    
    # 关闭图形以释放内存
    plt.close()

def plot_classification_difference(gt_map, pred_map, dataset_name, save_path):
    """
    绘制分类差异图：显示预测与真实标签的差异
    
    参数:
    - gt_map: 真实标签地图
    - pred_map: 预测结果地图
    - dataset_name: 数据集名称
    - save_path: 保存路径
    """
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建差异图
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # 设置背景为黑色
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    
    # 计算差异：0=正确分类，1=错误分类
    difference = (gt_map != pred_map).astype(int)
    
    # 只显示有标签的区域（排除背景）
    valid_mask = gt_map > 0
    difference_display = np.where(valid_mask, difference, np.nan)
    
    # 使用与IndianPines_classification_map.png一致的颜色风格
    # 正确分类用绿色，错误分类用红色
    colors = ['#2ca02c', '#d62728']  # 绿色(正确), 红色(错误)
    cmap = plt.matplotlib.colors.ListedColormap(colors)
    
    # 绘制差异图
    im = ax.imshow(difference_display, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f'{dataset_name} Classification Difference\n(Green: Correct, Red: Incorrect)', 
                fontsize=14, fontweight='bold', color='white')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Classification Status', fontsize=12, color='white')
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Correct', 'Incorrect'])
    
    # 设置坐标轴标签和刻度颜色为白色
    ax.set_xlabel('X', fontsize=12, color='white')
    ax.set_ylabel('Y', fontsize=12, color='white')
    ax.tick_params(axis='both', colors='white')
    
    # 设置坐标轴边框颜色为白色
    for spine in ax.spines.values():
        spine.set_color('white')
    
    ax.grid(False)
    ax.set_aspect('equal')
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black', edgecolor='black')
    print(f"分类差异图已保存至: {save_path}")
    
    # 关闭图形以释放内存
    plt.close()

def plot_prediction_overlay(gt_map, pred_map, dataset_name, save_path):
    """
    绘制预测结果叠加图：以真实标签为基准，在真实标签区域显示预测结果
    只显示真实标签非零的区域，在这些区域显示对应的预测标签，使用真实标签的配色方案
    
    参数:
    - gt_map: 真实标签地图（用于确定显示区域和配色方案）
    - pred_map: 预测结果地图（在真实标签区域显示的内容）
    - dataset_name: 数据集名称
    - save_path: 保存路径
    """
    
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    fig.suptitle(f'', fontsize=16, fontweight='bold')
    
    # 获取真实标签中的所有类别（用于配色方案）
    gt_unique_classes = np.unique(gt_map)
    gt_unique_classes = gt_unique_classes[gt_unique_classes > 0]  # 排除背景类
    
    # 使用与IndianPines_classification_map.png完全相同的RGB颜色配置
    predefined_colors = [
        (255, 0, 0),      # 红 - Class 1
        (0, 255, 0),      # 绿 - Class 2
        (0, 0, 255),      # 蓝 - Class 3
        (255, 255, 0),    # 黄 - Class 4
        (255, 0, 255),    # 紫红 - Class 5
        (0, 255, 255),    # 青 - Class 6
        (200, 100, 0),    # 橙 - Class 7
        (0, 200, 100),    # 绿松石 - Class 8
        (100, 0, 200),    # 紫 - Class 9
        (200, 0, 100),    # 深粉 - Class 10
        (100, 200, 0),    # 黄绿 - Class 11
        (0, 100, 200),    # 深蓝 - Class 12
        (150, 75, 75),    # 棕红 - Class 13
        (75, 150, 75),    # 绿 - Class 14
        (75, 75, 150),    # 蓝灰 - Class 15
        (255, 100, 100)   # 浅红 - Class 16
    ]
    
    # 转换为0-1范围的浮点数颜色
    colors = [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in predefined_colors]
    
    # 建立颜色映射（基于真实标签的类别，与IndianPines_classification_map.png一致）
    color_map = {}
    for cls in gt_unique_classes:
        # 类别从1开始，颜色索引从0开始，所以使用cls-1
        color_map[cls] = colors[(cls - 1) % len(colors)]
    
    # 创建掩码：只在真实标签非零的位置显示
    valid_mask = gt_map > 0
    
    # 创建叠加图像：背景为黑色，只在真实标签区域显示预测结果
    overlay_colored = np.zeros((*gt_map.shape, 3))  # 默认黑色背景
    
    # 在真实标签区域显示预测结果
    masked_pred = np.where(valid_mask, pred_map, 0)  # 只保留真实标签区域的预测结果
    
    # 获取在真实标签区域内的预测类别
    pred_in_gt_area = np.unique(masked_pred)
    pred_in_gt_area = pred_in_gt_area[pred_in_gt_area > 0]  # 排除背景类
    
    # 为每个预测类别着色（使用真实标签的配色方案）
    for pred_cls in pred_in_gt_area:
        mask = masked_pred == pred_cls
        # 如果预测类别在真实标签中存在，使用相同的颜色
        if pred_cls in color_map:
            color = plt.matplotlib.colors.to_rgb(color_map[pred_cls])
        else:
            # 如果预测出了真实标签中不存在的类别，使用灰色表示
            color = plt.matplotlib.colors.to_rgb('#808080')  # 灰色
        overlay_colored[mask] = color
    
    # 显示叠加结果
    ax.imshow(overlay_colored)
    ax.set_xticks([])  # 去掉X轴刻度
    ax.set_yticks([])  # 去掉Y轴刻度
    ax.grid(False)
    ax.set_aspect('equal')
    
    # 创建图例（基于真实标签的类别和颜色，但只显示在预测结果中实际出现的）
    legend_elements = []
    
    # 添加在真实标签区域内实际预测出现的类别
    for cls in sorted(pred_in_gt_area):
        if cls in color_map:
            legend_elements.append(Patch(facecolor=color_map[cls], label=f'Class {cls}'))
        else:
            legend_elements.append(Patch(facecolor='#808080', label=f'Class {cls} (New)'))
    
    # 将图例放在图形下方
    if legend_elements:
        fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.02), 
                  ncol=min(8, len(legend_elements)), fontsize=10)
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15, top=0.9)
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Prediction overlay saved to: {save_path}")
    
    # 关闭图形以释放内存
    plt.close()

# 忽略警告
warnings.filterwarnings("ignore")

# 配置参数
parser = argparse.ArgumentParser(description="Train a linear classifier on GAN-MAE features")

parser.add_argument('--dataset', type=str, default='IndianPines',
                    help="Dataset to train. Available: PaviaU, Houston, IndianPines, KSC, Botswana, Salinas")
parser.add_argument('--folder', type=str, default='./dataset/',
                    help="Folder containing the datasets")
parser.add_argument('--cuda', type=int, default=0,
                    help="Specify CUDA device")
parser.add_argument('--load_data', type=str, default="0.10",
                    help="Data load ratio")
parser.add_argument('--patch_size', type=int, default=15,
                    help="Size of the spatial neighborhood")
parser.add_argument('--batch_size', type=int, default=32,
                    help="Batch size")
parser.add_argument('--epoch', type=int, default=100,
                    help="Training epochs for linear classifier")
parser.add_argument('--use_gan_mae', action='store_true',
                    help="Use GAN-MAE pre-trained model")
parser.add_argument('--model_path', type=str, default=None,
                    help="Path to pre-trained model")
parser.add_argument('--mask_ratio', type=float, default=0.75, 
                   help='Mask ratio for MAE model (default: 0.75)')
parser.add_argument('--class_balancing', action='store_true',
                    help="Use class balancing")
parser.add_argument('--lr', type=float, default=5e-3,
                    help="Learning rate for linear classifier (default: 5e-3)")
parser.add_argument('--weight_decay', type=float, default=1e-4,
                    help="Weight decay for optimizer (default: 1e-4)")
parser.add_argument('--use_balanced_sampler', action='store_true', default=True,
                    help="Use WeightedRandomSampler to balance classes in mini-batches")
parser.add_argument('--label_smoothing', type=float, default=0.05,
                    help="Label smoothing for CrossEntropyLoss (default: 0.05)")
parser.add_argument('--early_stop_patience', type=int, default=12,
                    help="Early stopping patience in epochs (default: 12)")
parser.add_argument('--val_ratio', type=float, default=0.10,
                    help="Validation ratio for val split (default: 0.10)")
parser.add_argument('--use_tta', action='store_true', default=True,
                    help="Enable simple TTA (hflip/vflip/hvflip) in eval")
parser.add_argument('--no_tta', action='store_false', dest='use_tta',
                    help="Disable TTA")
parser.add_argument('--tta_rotate', action='store_true', default=True,
                    help="Include 90/180/270-degree rotations in TTA")
parser.add_argument('--no_tta_rotate', action='store_false', dest='tta_rotate',
                    help="Disable rotation in TTA")
parser.add_argument('--center_vote', action='store_true', default=True,
                    help="Full-image eval uses center-pixel vote instead of patch-wide blending")
parser.add_argument('--no_center_vote', action='store_false', dest='center_vote',
                    help="Disable center-pixel vote")
parser.add_argument('--aggregate_prob', action='store_true', default=True,
                    help="Aggregate probabilities (softmax) instead of raw logits in full-image eval")
parser.add_argument('--no_aggregate_prob', action='store_false', dest='aggregate_prob',
                    help="Aggregate raw logits")
parser.add_argument('--cosine_classifier', action='store_true', default=False,
                    help="Use cosine normalized linear classifier")
parser.add_argument('--cosine_scale', type=float, default=16.0,
                    help="Scale for cosine classifier logits (default: 16.0)")
# Margin-based options for cosine logits (training only)
parser.add_argument('--cosine_margin_type', type=str, default='none', choices=['none','cosface','arcface'],
                    help="Apply margin to cosine logits during training: none|cosface|arcface")
parser.add_argument('--cosine_margin', type=float, default=0.2,
                    help="Margin value for cosine margin loss (e.g., 0.35 for CosFace, 0.2 for ArcFace)")
# Feature-level mixup
parser.add_argument('--mixup_alpha', type=float, default=0.0,
                    help="Mixup alpha (0 to disable). Applies label mixup on batches")
parser.add_argument('--mixup_prob', type=float, default=0.0,
                    help="Probability to apply mixup per batch (0-1)")
# Classifier enhancements
parser.add_argument('--bnneck', action='store_true', default=False,
                    help="Apply BNNeck on features before classifier")
parser.add_argument('--feat_dropout', type=float, default=0.0,
                    help="Feature dropout prob before classifier during training")
parser.add_argument('--trainable_scale', action='store_true', default=False,
                    help="Use a learnable cosine scale instead of fixed --cosine_scale")
parser.add_argument('--subcenter_k', type=int, default=1,
                    help="Number of subcenters per class for cosine classifier (1=off)")
# Feature dimension (for linear probing). If not 1024, a projection 1024->K is added.
parser.add_argument('--feat_dim', type=int, default=1024,
                    help="Feature dimension K for linear head; if !=1024, add a projection from 1024 to K")
# Eval-time tweaks
parser.add_argument('--eval_temp', type=float, default=1.0,
                    help="Evaluation temperature: divide logits by this before softmax/argmax")
parser.add_argument('--label_smooth_kernel', type=int, default=0,
                    help="Majority-vote kernel size for label map smoothing at eval (0=off; use odd like 3/5)")
# Gaussian blending for full-image evaluation
parser.add_argument('--gaussian_blend', action='store_true', default=False,
                    help="Use Gaussian weighting when blending patches (effective if center_vote is disabled)")
parser.add_argument('--gaussian_sigma', type=float, default=None,
                    help="Sigma for Gaussian blending; default is patch_size/3")
# Visualization output directory
parser.add_argument('--vis_save_dir', type=str, default=None,
                    help="Directory to save visualization outputs (override default)")
# NEW: regularization & optimization
parser.add_argument('--rdrop_alpha', type=float, default=0.0,
                    help="R-Drop symmetric KL weight (0 to disable)")
parser.add_argument('--use_focal_loss', action='store_true', default=False,
                    help="Use focal loss instead of cross-entropy")
parser.add_argument('--train_aug', action='store_true', default=False,
                    help="Enable light train-time augmentation on patches")
parser.add_argument('--unfreeze_last_n', type=int, default=0,
                    help="When finetuning, unfreeze only the last N transformer layers (0=all)")
# LDAM + Class-Balanced weights
parser.add_argument('--use_ldam', action='store_true', default=False,
                    help="Use LDAM class-dependent margin on cosine logits (training only)")
parser.add_argument('--ldam_max_m', type=float, default=0.35,
                    help="Max margin for LDAM (default 0.35)")
parser.add_argument('--ldam_power', type=float, default=0.25,
                    help="Exponent for LDAM margins 1/n^power (default 0.25)")
parser.add_argument('--use_cb_weights', action='store_true', default=False,
                    help="Use Class-Balanced weights (effective number) for the loss")
parser.add_argument('--cb_beta', type=float, default=0.9999,
                    help="Beta for Class-Balanced weights (default 0.9999)")
# SWA-style EMA for classifier
parser.add_argument('--use_swa', action='store_true', default=False,
                    help="Enable SWA-style EMA for classifier weights (applied after each epoch)")
parser.add_argument('--swa_decay', type=float, default=0.95,
                    help="Decay for SWA EMA (default 0.95)")
# NEW: finetune switches
parser.add_argument('--finetune_encoder', action='store_true',
                    help="Enable end-to-end finetuning of the encoder together with the linear head")
parser.add_argument('--encoder_lr', type=float, default=1e-4,
                    help="Learning rate for encoder when finetuning (default: 1e-4)")
parser.add_argument('--force_load_best', action='store_true',
                    help="Force load best classifier even when epoch=0")
parser.add_argument('--seed', type=int, default=42,
                    help="Random seed for reproducibility")

# 组件消融实验参数
parser.add_argument('--component_ablation', action='store_true', default=False,
                    help="Enable component ablation study")
parser.add_argument('--ablation_config', type=str, default='all', 
                    choices=['all', 'baseline_only', 'adversarial_only', 'contrastive_only', 'attention_only', 'random_mask_only', 'adversarial_mask_only'],
                    help="Component ablation configuration")
parser.add_argument('--ablation_epochs', type=int, default=30,
                    help="Training epochs for each ablation configuration")
parser.add_argument('--ablation_datasets', nargs='+', default=['IndianPines', 'PaviaU', 'Salinas', 'Houston'],
                    help="Datasets for ablation study")
parser.add_argument('--generate_tsne', action='store_true', default=True,
                    help="Generate T-SNE plots for ablation study")

args = parser.parse_args()

# 设置随机种子以确保可重复性
if args.seed is not None:
    import random
    import numpy as np
    import torch
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {args.seed} for reproducibility")

# 设置设备
device = torch.device(f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu')
args.device = device

# 创建日志
file_date = datetime.datetime.now().strftime('%Y-%m-%d')
log_date = datetime.datetime.now().strftime('%Y-%m-%d:%H:%M')
log_file = f'./logs/gan_linear_logs-{file_date}_{args.dataset}.txt'
logger_instance = logger(log_file)
logger_instance.info("---------------------------------------------------------------------")
logger_instance.info("-----------------------------GAN-MAE Linear Evaluation----------------------------")
logger_instance.info("---------------------------{}--------------------------".format(log_date))
logger_instance.info("---------------------------------------------------------------------")

# 创建可视化器
vis_save_dir = args.vis_save_dir if args.vis_save_dir else f'./visualization/{args.dataset}_{file_date}'
visualizer = Visualizer(save_path=vis_save_dir, clean=True)
logger_instance.info(f"可视化保存路径: {vis_save_dir}")

# 加载数据集
img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(logger_instance, args.dataset, args.folder)

# PCA降维
def applyPCA(X, numComponents=15):
    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True, svd_solver='full')
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
    return newX

# 获取光谱波段数
N_BANDS = img.shape[-1]
img = applyPCA(img, numComponents=N_BANDS)
logger_instance.info(f"Image shape after PCA: {img.shape}")

# 获取类别数
N_CLASSES = len(LABEL_VALUES)

# 更新超参数
hyperparams = vars(args)
hyperparams.update({
    'n_classes': N_CLASSES, 
    'n_bands': N_BANDS, 
    'ignored_labels': IGNORED_LABELS, 
    'device': device
})
hyperparams = dict((k, v) for k, v in hyperparams.items() if v is not None)

# 加载或生成训练/测试集
if args.load_data:
    train_gt_file = f'./dataset/{args.dataset}/{args.load_data}/train_gt.npy'
    test_gt_file = f'./dataset/{args.dataset}/{args.load_data}/test_gt.npy'
    
    # 检查文件是否存在，如果不存在则创建
    if not os.path.exists(train_gt_file) or not os.path.exists(test_gt_file):
        logger_instance.info(f"训练集或测试集文件不存在，创建目录: ./dataset/{args.dataset}/{args.load_data}/")
        os.makedirs(os.path.dirname(train_gt_file), exist_ok=True)
        
        # 生成训练集和测试集
        train_gt, test_gt = sample_gt(gt, float(args.load_data), mode=args.sampling_mode)
        np.save(train_gt_file, train_gt)
        np.save(test_gt_file, test_gt)
        logger_instance.info(f"已生成训练集文件: {train_gt_file}")
        logger_instance.info(f"已生成测试集文件: {test_gt_file}")
    else:
        # 加载已存在的文件
        train_gt = np.load(train_gt_file, 'r')
        logger_instance.info(f"Load train_gt successfully! (PATH: {train_gt_file})")
        logger_instance.info(f"{np.count_nonzero(train_gt)} samples selected for training (over {np.count_nonzero(gt)})")
        logger_instance.info(f"Training Percentage: {np.count_nonzero(train_gt)/np.count_nonzero(gt):.2f}")
        test_gt = np.load(test_gt_file, 'r')
        logger_instance.info(f"Load test_gt successfully! (PATH: {test_gt_file})")
        logger_instance.info(f"{np.count_nonzero(test_gt)} samples selected for testing (over {np.count_nonzero(gt)})")
else:
    # 默认使用0.1数据样本
    default_sample_ratio = 0.1
    logger_instance.info(f"未指定数据样本比例，使用默认值: {default_sample_ratio}")
    train_gt, test_gt = sample_gt(gt, default_sample_ratio, mode=args.sampling_mode)
    train_gt_file = f'./dataset/{args.dataset}/gan_mae/train_gt.npy'
    test_gt_file = f'./dataset/{args.dataset}/gan_mae/test_gt.npy'
    os.makedirs(f'./dataset/{args.dataset}/gan_mae', exist_ok=True)
    np.save(train_gt_file, train_gt)
    np.save(test_gt_file, test_gt)
    logger_instance.info(f"Save train_gt successfully! (PATH: {train_gt_file})")
    logger_instance.info(f"Save test_gt successfully! (PATH: {test_gt_file})")

# 打印训练/测试集信息
mask = np.unique(train_gt)
train_samples = [np.sum(train_gt==v) for v in mask]
logger_instance.info(f"类别: {mask}")
logger_instance.info(f"训练集大小: {train_samples}")

mask = np.unique(test_gt)
test_samples = [np.sum(test_gt==v) for v in mask]
logger_instance.info(f"测试集大小: {test_samples}")

# 创建数据加载器
train_dataset = HyperX(img, train_gt, **hyperparams)
train_loader = data.DataLoader(
    train_dataset,
    batch_size=hyperparams['batch_size'],
    shuffle=True
)
logger_instance.info(f"Train dataloader: {len(train_loader)}")

# 可选：使用加权采样器平衡各类别
if args.use_balanced_sampler:
    try:
        import math
        labels_tensor = torch.tensor(train_dataset.labels, dtype=torch.long)
        # 数据集中通常不含背景0类，这里直接按实际标签统计
        max_label_id = int(labels_tensor.max().item())
        class_counts = torch.bincount(labels_tensor, minlength=max(1, max_label_id + 1)).float()
        # 避免除零
        class_counts = class_counts.clamp_min(1.0)
        # 样本权重 = 1/sqrt(freq)
        sample_weights = labels_tensor.float().clone()
        for cid in range(class_counts.shape[0]):
            mask = (labels_tensor == cid)
            if mask.any():
                sample_weights[mask] = 1.0 / torch.sqrt(class_counts[cid])
        sampler = data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = data.DataLoader(train_dataset, batch_size=hyperparams['batch_size'], sampler=sampler)
        logger_instance.info("Using WeightedRandomSampler for balanced mini-batches")
    except Exception as e:
        logger_instance.info(f"Balanced sampler setup failed, fallback to shuffle: {e}")

test_dataset = HyperX(img, test_gt, **hyperparams)
test_loader = data.DataLoader(
    test_dataset,
    batch_size=hyperparams['batch_size'],
    shuffle=True
)
logger_instance.info(f"Test dataloader: {len(test_loader)}")

# 创建验证集
val_gt, test_dataset = sample_gt(gt, args.val_ratio)
val_dataset = HyperX(img, val_gt, **hyperparams)
val_loader = data.DataLoader(
    val_dataset,
    batch_size=hyperparams['batch_size']
)

# 加载预训练模型
if args.use_gan_mae:
    # 加载GAN-MAE预训练模型
    logger_instance.info("Loading GAN-MAE pre-trained model...")
    
    # 自动计算并验证内部ViT的patch_size，与预训练脚本保持一致
    if args.patch_size % 3 == 0:
        actual_patch_size = 3
    elif args.patch_size % 5 == 0:
        actual_patch_size = 5
    else:
        actual_patch_size = 1
    
    # 初始化编码器
    model = ViT_Encoder(
        image_size=args.patch_size,
        patch_size=actual_patch_size,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=64,
        channels=N_BANDS,
        dropout=0.1,
        emb_dropout=0.1
    ).to(device)
    
    if args.model_path is None:
        # 如果未指定模型路径，使用默认路径
        model_path = f'checkpoints/gan_mae/{args.dataset}/gan_mae_final.pth'
    else:
        model_path = args.model_path
        
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['encoder'])
        logger_instance.info(f"Loaded pre-trained encoder from {model_path}")
    else:
        logger_instance.info(f"No pre-trained model found at {model_path}, using random initialization")
else:
    # 加载原始MAE-VC预训练模型
    logger_instance.info("Loading original MAE-VC pre-trained model...")
    model = ViT_Encoder(
        image_size=args.patch_size,
        patch_size=3,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=64,
        channels=103,  # 固定为103，与检查点匹配
        dropout=0.1,
        emb_dropout=0.1
    ).to(device)
    
    model_path = './checkpoints/MAE_VC/mae_vc_pretrained.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path), strict=False)
        logger_instance.info(f"Loaded pre-trained encoder from {model_path}")
    else:
        logger_instance.info(f"No pre-trained model found at {model_path}, using random initialization")

# 冻结特征提取器
for param in model.parameters():
    param.requires_grad = False

# If finetuning, unfreeze the encoder
if args.finetune_encoder:
    # 默认全解冻
    for param in model.parameters():
        param.requires_grad = True
    # 仅解冻最后N层（ViT_Encoder.transformer.layers）
    if args.unfreeze_last_n and isinstance(model, ViT_Encoder):
        # 先全部冻结
        for param in model.parameters():
            param.requires_grad = False
        try:
            layers = model.transformer.layers
            for layer in layers[-args.unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
            # 词嵌入/线性投影仍保持冻结，避免过拟合
        except Exception:
            # 若结构不同，退化为全解冻
            for param in model.parameters():
                param.requires_grad = True

# 创建特征投影层（当需要改变K时），再创建线性分类器（可选余弦分类器）
base_feat_dim = 1024
proj_layer = None
feat_dim = int(args.feat_dim) if hasattr(args, 'feat_dim') and args.feat_dim is not None else base_feat_dim
if feat_dim != base_feat_dim:
    proj_layer = nn.Linear(base_feat_dim, feat_dim, bias=False).to(device)

if args.bnneck:
    bnneck = nn.BatchNorm1d(feat_dim, affine=True).to(device)
else:
    bnneck = None

if args.cosine_classifier:
    # subcenter cosine: weight shape [n_classes*subcenter_k, feat_dim], then max over subcenters per class
    out_dim = N_CLASSES * max(1, int(args.subcenter_k))
    classifier = nn.Linear(in_features=feat_dim, out_features=out_dim, bias=False).to(device)
    if args.trainable_scale:
        cosine_scale_param = nn.Parameter(torch.tensor(float(args.cosine_scale), device=device))
    else:
        cosine_scale_param = None
else:
    classifier = nn.Linear(in_features=feat_dim, out_features=N_CLASSES).to(device)
    bnneck = bnneck  # keep for completeness

# 定义优化器与损失函数（类别权重 + label smoothing）
# 类别权重基于训练集标签统计（按 1/sqrt(freq)）
labels_tensor = torch.tensor(train_dataset.labels, dtype=torch.long)
max_label_id = int(labels_tensor.max().item())
class_counts = torch.bincount(labels_tensor, minlength=max(1, max_label_id + 1)).float()
class_counts = class_counts.clamp_min(1.0)
class_weights = (class_counts.pow(-0.5))
class_weights = class_weights / class_weights.sum() * class_weights.numel()  # 归一化到均值1
class_weights = class_weights.to(device)

# Class-Balanced effective number weights (optional)
if args.use_cb_weights:
    beta = args.cb_beta
    effective_num = (1.0 - torch.pow(beta, class_counts))
    cb_weights = (1.0 - beta) / effective_num
    cb_weights = cb_weights / cb_weights.sum() * cb_weights.numel()
    cb_weights = cb_weights.to(device)
else:
    cb_weights = class_weights

# LDAM margins (only used when --use_ldam and cosine_classifier)
if args.use_ldam:
    # m_i = max_m * (1 / n_i^power) / max(1 / n^power)
    inv_freq = class_counts.pow(-args.ldam_power)
    inv_freq = inv_freq / inv_freq.max()
    ldam_margins = (args.ldam_max_m * inv_freq).to(device)
else:
    ldam_margins = None

# 余弦退火 + 预热调度器
total_steps = max(1, len(train_loader) * args.epoch)
warmup_steps = max(10, int(0.1 * total_steps))
import math
def lr_lambda(step):
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

# 定义优化器
opt_params = []
if proj_layer is not None:
    opt_params += list(proj_layer.parameters())
opt_params += list(classifier.parameters())
if bnneck is not None:
    opt_params += list(bnneck.parameters())
optimizer = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.weight_decay)

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# 定义损失函数
if args.use_focal_loss:
    alpha_cpu = cb_weights.detach().cpu().numpy().tolist()
    criterion = FocalLoss(class_num=N_CLASSES, alpha=alpha_cpu, gamma=2, use_alpha=True, size_average=True)
else:
    criterion = torch.nn.CrossEntropyLoss(weight=cb_weights, label_smoothing=args.label_smoothing)

# SWA-style EMA state for classifier
if args.use_swa:
    swa_classifier = copy.deepcopy(classifier).to(device).eval()
    for p in swa_classifier.parameters():
        p.requires_grad = False
else:
    swa_classifier = None

# 测试函数，用于在数据集上评估模型性能
def test_on_dataset(model, classifier, test_loader, device):
    # 设置为评估模式
    model.eval()
    classifier.eval()
    if bnneck is not None:
        bnneck.eval()
    
    total_samples = 0
    correct_predictions = 0
    
    # 混淆矩阵
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device), label.to(device)
            batch_size = data.shape[0]
            
            # TTA：原图+hflip+vflip+hvflip
            datas = [data]
            if args.use_tta:
                datas.append(torch.flip(data, dims=[2]))      # hflip
                datas.append(torch.flip(data, dims=[3]))      # vflip
                datas.append(torch.flip(data, dims=[2, 3]))   # hvflip
                if args.tta_rotate:
                    datas.append(torch.rot90(data, 1, dims=[2, 3]))
                    datas.append(torch.rot90(data, 2, dims=[2, 3]))
                    datas.append(torch.rot90(data, 3, dims=[2, 3]))

            logits_list = []
            for d in datas:
                if isinstance(model, ViT_Encoder):
                    patch_num = (args.patch_size // 3) ** 2
                    mask = create_mask(batch_size, patch_num, args.mask_ratio, device)
                    _, features, _, _ = model(d, mask)
                else:
                    features = model(d)
                
                # 将features赋值给feats
                feats = features
                
                # 可选特征投影到K维
                if proj_layer is not None:
                    feats = proj_layer(feats)
                # BNNeck for eval to match training
                if bnneck is not None:
                    feats = bnneck(feats)
                if args.cosine_classifier:
                    feats_norm = F.normalize(feats, dim=1)
                    weight_norm = F.normalize(classifier.weight, dim=1)
                    logits_all = F.linear(feats_norm, weight_norm)
                    if args.subcenter_k and int(args.subcenter_k) > 1:
                        K = int(args.subcenter_k)
                        logits_all = logits_all.view(logits_all.size(0), N_CLASSES, K)
                        logits_t = logits_all.max(dim=2).values
                    else:
                        logits_t = logits_all
                    scale = cosine_scale_param if (args.trainable_scale and cosine_scale_param is not None) else torch.tensor(args.cosine_scale, device=device)
                    logits_t = scale * logits_t
                else:
                    logits_t = classifier(feats)
                logits_list.append(logits_t)

            logits = torch.stack(logits_list, dim=0).mean(dim=0)
            logits = logits / max(1e-6, args.eval_temp)
            
            # 计算准确率
            _, predicted = torch.max(logits.data, 1)
            total_samples += label.size(0)
            correct_predictions += (predicted == label).sum().item()
            
            # 收集预测结果和标签
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    # 计算准确率
    accuracy = correct_predictions / total_samples
    
    # 计算混淆矩阵
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    return accuracy, conf_matrix

# 全图测试函数
def test_on_full_image(model, classifier, full_img=None, full_gt=None, eval_mask=None):
    # 复用与训练/测试一致的 PCA 图像与标注，避免重新拟合导致分布不一致
    if full_img is None or full_gt is None:
        img, gt, _, ignored_labels = get_dataset(logger_instance, args.dataset, args.folder)
        img = applyPCA(img, numComponents=N_BANDS)
    else:
        img, gt = full_img, full_gt
        _, _, _, ignored_labels = get_dataset(logger_instance, args.dataset, args.folder)
    
    # 设置为评估模式
    model.eval()
    classifier.eval()
    if bnneck is not None:
        bnneck.eval()
    
    # 创建补丁窗口
    patch_size = args.patch_size
    window_size = (patch_size, patch_size)  # 转换为元组
    center_pixel = True
    
    # 反射填充以覆盖边界像素，滑窗在填充图上进行，再映射回原图
    pad = patch_size // 2
    padded_img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    
    # 计算窗口数量（在填充图上）
    windows = count_sliding_window(padded_img, step=1, window_size=window_size)
    
    # 创建预测图
    patch_predicted = np.zeros(img.shape[:2] + (N_CLASSES,))
    
    # 统计每个像素被处理的次数
    patch_visited = np.zeros(img.shape[:2])
    
    # 预计算高斯权重核（用于区域融合）
    gauss_kernel = None
    if args.gaussian_blend:
        yy, xx = np.mgrid[0:patch_size, 0:patch_size]
        cy, cx = (patch_size - 1) / 2.0, (patch_size - 1) / 2.0
        sigma = args.gaussian_sigma if (args.gaussian_sigma is not None and args.gaussian_sigma > 0) else (patch_size / 3.0)
        gauss = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma))
        gauss_kernel = gauss / (gauss.sum() + 1e-12)
    
    # 逐批处理滑动窗口
    with torch.no_grad():
        for batch in tqdm(grouper(hyperparams['batch_size'], sliding_window(padded_img, step=1, window_size=window_size)),
                           total=(windows // hyperparams['batch_size']),
                           desc="全图测试"):
            datas = [b[0] for b in batch]
            indices = [b[1:] for b in batch]
            
            datas = np.copy(datas)
            datas = np.transpose(datas, (0, 3, 1, 2))
            datas = torch.from_numpy(datas).to(device)
            
            # TTA
            datas_list = [datas]
            if args.use_tta:
                datas_list.append(torch.flip(datas, dims=[2]))      # hflip
                datas_list.append(torch.flip(datas, dims=[3]))      # vflip
                datas_list.append(torch.flip(datas, dims=[2, 3]))   # hvflip
                if args.tta_rotate:
                    datas_list.append(torch.rot90(datas, 1, dims=[2, 3]))
                    datas_list.append(torch.rot90(datas, 2, dims=[2, 3]))
                    datas_list.append(torch.rot90(datas, 3, dims=[2, 3]))
            
            logits_list = []
            for d in datas_list:
                if isinstance(model, ViT_Encoder):
                    curr_batch_size = d.shape[0]
                    patch_num = (args.patch_size // 3) ** 2
                    mask = create_mask(curr_batch_size, patch_num, args.mask_ratio, device)
                    _, features, _, _ = model(d, mask)
                else:
                    features = model(d)
                
                # 将features赋值给feats
                feats = features
                
                # 可选特征投影到K维
                if proj_layer is not None:
                    feats = proj_layer(feats)
                
                # BNNeck for eval to match training
                if bnneck is not None:
                    # Avoid BatchNorm training-mode check when batch=1 during eval
                    feats = bnneck(feats)
                
                if args.cosine_classifier:
                    feats_norm = F.normalize(feats, dim=1)
                    weight_norm = F.normalize(classifier.weight, dim=1)
                    logits_all = F.linear(feats_norm, weight_norm)
                    if args.subcenter_k and int(args.subcenter_k) > 1:
                        K = int(args.subcenter_k)
                        logits_all = logits_all.view(logits_all.size(0), N_CLASSES, K)
                        logits_t = logits_all.max(dim=2).values
                    else:
                        logits_t = logits_all
                    scale = cosine_scale_param if (args.trainable_scale and cosine_scale_param is not None) else torch.tensor(args.cosine_scale, device=device)
                    logits_t = scale * logits_t
                else:
                    logits_t = classifier(feats)
                logits_list.append(logits_t)
            
            output = torch.stack(logits_list, dim=0).mean(dim=0)
            # temperature
            output = output / max(1e-6, args.eval_temp)
            if args.aggregate_prob:
                output = torch.softmax(output, dim=1)
            output = output.data.cpu().numpy()
            
            # 更新预测图（从填充坐标映射回原图坐标）
            for (x, y, w, h), out in zip(indices, output):
                if args.center_vote:
                    cx_p, cy_p = x + w // 2, y + h // 2  # 在填充图上的中心
                    cx, cy = cx_p - pad, cy_p - pad      # 映射回原图
                    if 0 <= cx < patch_predicted.shape[0] and 0 <= cy < patch_predicted.shape[1]:
                        patch_predicted[cx, cy] += out
                        patch_visited[cx, cy] += 1
                else:
                    # 区域融合需要裁剪到原图范围
                    x0, y0 = x - pad, y - pad
                    x1, y1 = x0 + w, y0 + h
                    tx0, ty0 = max(0, x0), max(0, y0)
                    tx1, ty1 = min(patch_predicted.shape[0], x1), min(patch_predicted.shape[1], y1)
                    if tx0 < tx1 and ty0 < ty1:
                        ox0, oy0 = tx0 - x0, ty0 - y0
                        ox1, oy1 = ox0 + (tx1 - tx0), oy0 + (ty1 - ty0)
                        if args.gaussian_blend and gauss_kernel is not None:
                            w_local = gauss_kernel[ox0:ox1, oy0:oy1]
                            # 广播到类别维度
                            patch_predicted[tx0:tx1, ty0:ty1] += w_local[:, :, None] * out[None, None, :]
                            patch_visited[tx0:tx1, ty0:ty1] += w_local
                        else:
                            patch_predicted[tx0:tx1, ty0:ty1] += out
                            patch_visited[tx0:tx1, ty0:ty1] += 1
    
    # 平均预测结果
    patch_predicted = patch_predicted / (patch_visited + 1e-10)[:, :, np.newaxis]
    
    # 获取最终预测类别
    patch_predicted_map = np.argmax(patch_predicted, axis=2)
    
    # 可选：标签空间多数投票平滑
    if args.label_smooth_kernel and args.label_smooth_kernel > 1:
        try:
            ksz = int(args.label_smooth_kernel)
            if ksz % 2 == 0:
                ksz += 1
            patch_predicted_map = majority_vote_smooth(patch_predicted_map, ksz)
        except Exception as _:
            pass
    
    # 计算准确率（优先用测试掩码评估）
    if eval_mask is not None:
        valid_mask = eval_mask != 0
        prediction = patch_predicted_map[valid_mask]
        target = eval_mask[valid_mask]  # Use eval_mask as target, not gt
        # Remove background class (0) from evaluation
        non_zero_mask = target != 0
        prediction = prediction[non_zero_mask]
        target = target[non_zero_mask]
    else:
        valid_mask = np.ones_like(gt, dtype=bool)
        for l in ignored_labels:
            valid_mask[gt == l] = False
        prediction = patch_predicted_map[valid_mask]
        target = gt[valid_mask]
    
    # 计算指标
    results = metrics(prediction, target, ignored_labels=[], n_classes=N_CLASSES)
    
    # 添加预测地图和目标地图到结果中
    results["predicted_map"] = patch_predicted_map
    results["target_map"] = gt
    
    return results

# 用于跟踪指标的工具函数
class AverageMeter:
    def __init__(self, name):
        self.name = name
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

# Mixup utilities
def _sample_beta(alpha, size):
    if alpha <= 0:
        return 1.0
    beta = np.random.beta(alpha, alpha, size=size)
    return beta

def mixup_data(x, y, alpha):
    lam = _sample_beta(alpha, 1)[0]
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def majority_vote_smooth(label_map: np.ndarray, ksize: int) -> np.ndarray:
    if ksize is None or ksize <= 1:
        return label_map
    h, w = label_map.shape
    pad = ksize // 2
    padded = np.pad(label_map, pad_width=pad, mode='edge')
    out = label_map.copy()
    for i in range(h):
        for j in range(w):
            window = padded[i:i+ksize, j:j+ksize]
            vals, counts = np.unique(window, return_counts=True)
            out[i, j] = vals[np.argmax(counts)]
    return out

def compute_patch_level_confusion_matrix(model, classifier, test_loader, device, patch_size):
    """
    计算补丁级别的混淆矩阵和Patch AA
    
    参数:
    - model: 编码器模型
    - classifier: 分类器
    - test_loader: 测试数据加载器
    - device: 计算设备
    - patch_size: 补丁大小
    
    返回:
    - patch_conf_matrix: 补丁级别的混淆矩阵
    - patch_aa: 补丁级别的平均准确率
    """
    model.eval()
    classifier.eval()
    if proj_layer is not None:
        proj_layer.eval()
    if bnneck is not None:
        bnneck.eval()
    
    # 收集所有补丁的预测和真实标签
    all_patch_preds = []
    all_patch_labels = []
    
    print(f"开始计算补丁级别混淆矩阵，patch_size: {patch_size}")
    
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            batch_size = batch_data.shape[0]
            
            # 提取特征
            if isinstance(model, ViT_Encoder):
                patch_num = (patch_size // 3) ** 2
                mask = create_mask(batch_size, patch_num, args.mask_ratio, device)
                _, features, _, _ = model(batch_data, mask)
            else:
                features = model(batch_data)
                
            # 可选特征投影到K维
            if proj_layer is not None:
                features = proj_layer(features)
            if bnneck is not None:
                features = bnneck(features)
            
            # 获取预测标签
            logits = classifier(features)
            _, preds = torch.max(logits, dim=1)
            
            # 收集数据
            all_patch_preds.extend(preds.cpu().numpy())
            all_patch_labels.extend(batch_labels.cpu().numpy())
    
    print(f"收集了 {len(all_patch_preds)} 个预测和 {len(all_patch_labels)} 个标签")
    
    # 转换为numpy数组
    all_patch_preds = np.array(all_patch_preds)
    all_patch_labels = np.array(all_patch_labels)
    
    # 过滤背景类（标签为0）
    valid_mask = all_patch_labels > 0
    valid_preds = all_patch_preds[valid_mask]
    valid_labels = all_patch_labels[valid_mask]
    
    print(f"过滤背景类后，有效标签数量: {len(valid_labels)}")
    
    # 计算补丁级别的混淆矩阵
    if len(valid_labels) > 0:
        patch_conf_matrix = confusion_matrix(valid_labels, valid_preds)
        
        # 计算Patch AA（补丁级别的平均准确率）
        # 对每个类别计算准确率
        unique_labels = np.unique(valid_labels)
        class_accuracies = []
        
        for label in unique_labels:
            if label > 0:  # 跳过背景类
                # 找到该类别的所有样本
                class_mask = valid_labels == label
                class_preds = valid_preds[class_mask]
                class_labels = valid_labels[class_mask]
                
                # 计算该类别的准确率
                class_correct = np.sum(class_preds == class_labels)
                class_total = len(class_labels)
                class_acc = class_correct / class_total if class_total > 0 else 0.0
                class_accuracies.append(class_acc)
        
        # 计算平均准确率
        patch_aa = np.mean(class_accuracies) if class_accuracies else 0.0
        print(f"Patch AA: {patch_aa:.4f}")
    else:
        patch_conf_matrix = np.array([])
        patch_aa = 0.0
        print("没有有效标签，返回空混淆矩阵")
    
    return patch_conf_matrix, patch_aa, valid_labels, valid_preds

# 组件消融实验函数
def run_component_ablation():
    """运行组件消融实验"""
    logger_instance.info("="*60)
    logger_instance.info("开始组件消融实验")
    logger_instance.info("="*60)
    
    # 定义消融配置
    ablation_configs = {
        'baseline_only': {
            'name': '只用Baseline',
            'use_baseline': True,
            'use_adversarial': False,
            'use_contrastive': False,
            'use_attention': False,
            'use_random_mask': False,
            'use_adversarial_mask': False
        },
        'adversarial_only': {
            'name': 'Baseline+对抗编码器',
            'use_baseline': True,
            'use_adversarial': True,
            'use_contrastive': False,
            'use_attention': False,
            'use_random_mask': False,
            'use_adversarial_mask': False
        },
        'contrastive_only': {
            'name': 'Baseline+对比学习',
            'use_baseline': True,
            'use_adversarial': False,
            'use_contrastive': True,
            'use_attention': False,
            'use_random_mask': False,
            'use_adversarial_mask': False
        },
        'full_without_mask': {
            'name': 'Baseline+对抗编码器+对比学习+注意力',
            'use_baseline': True,
            'use_adversarial': True,
            'use_contrastive': True,
            'use_attention': True,
            'use_random_mask': False,
            'use_adversarial_mask': False
        },
        'full_with_random_mask': {
            'name': 'Baseline+对抗编码器+对比学习+注意力+随机掩码',
            'use_baseline': True,
            'use_adversarial': True,
            'use_contrastive': True,
            'use_attention': True,
            'use_random_mask': True,
            'use_adversarial_mask': False
        },
        'full_with_adversarial_mask': {
            'name': 'Baseline+对抗编码器+对比学习+注意力+对抗掩码',
            'use_baseline': True,
            'use_adversarial': True,
            'use_contrastive': True,
            'use_attention': True,
            'use_random_mask': False,
            'use_adversarial_mask': True
        }
    }
    
    all_results = {}
    
    for dataset_name in args.ablation_datasets:
        logger_instance.info(f"\n开始 {dataset_name} 数据集的组件消融实验")
        
        # 加载数据集
        img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(logger_instance, dataset_name, args.folder)
        img = applyPCA(img, numComponents=img.shape[-1])
        
        # 根据数据集设置不同的样本比例
        if dataset_name in ['IndianPines', 'Houston']:
            sample_ratio = 0.99  # IP和Houston数据集使用0.99样本
        else:
            sample_ratio = 0.1   # 其他数据集使用0.1样本
        
        # 创建数据分割
        train_gt, test_gt = sample_gt(gt, sample_ratio, mode='random')
        
        # 创建数据集
        hyperparams = {
            'dataset': dataset_name,
            'patch_size': args.patch_size,
            'ignored_labels': IGNORED_LABELS
        }
        
        train_dataset = HyperX(img, train_gt, **hyperparams)
        test_dataset = HyperX(img, test_gt, **hyperparams)
        
        train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        
        dataset_results = []
        
        for config_name, config in ablation_configs.items():
            logger_instance.info(f"\n测试配置: {config['name']}")
            
            try:
                # 创建模型
                if args.use_gan_mae:
                    encoder = ViT_Encoder(
                        image_size=args.patch_size,
                        patch_size=3,
                        dim=1024,
                        depth=2,
                        heads=8,
                        mlp_dim=64,
                        channels=103,  # 固定为103，与检查点匹配
                        dropout=0.1,
                        emb_dropout=0.1
                    ).to(device)
                    
                    if args.model_path and os.path.exists(args.model_path):
                        checkpoint = torch.load(args.model_path)
                        encoder.load_state_dict(checkpoint['encoder'])
                    else:
                        logger_instance.info("使用随机初始化的编码器")
                else:
                    encoder = ViT_Encoder(
                        image_size=args.patch_size,
                        patch_size=3,
                        dim=1024,
                        depth=2,
                        heads=8,
                        mlp_dim=64,
                        channels=103,  # 固定为103，与检查点匹配
                        dropout=0.1,
                        emb_dropout=0.1
                    ).to(device)
                
                # 冻结编码器
                for param in encoder.parameters():
                    param.requires_grad = False
                
                # 创建分类器
                classifier = nn.Linear(1024, len(LABEL_VALUES)).to(device)
                
                # 训练分类器
                optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                criterion = nn.CrossEntropyLoss()
                
                # 训练循环
                best_acc = 0.0
                train_losses = []
                train_accs = []
                
                for epoch in range(args.ablation_epochs):
                    encoder.eval()
                    classifier.train()
                    
                    epoch_loss = 0.0
                    correct = 0
                    total = 0
                    
                    for batch_data, batch_labels in train_loader:
                        batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                        
                        optimizer.zero_grad()
                        
                        # 前向传播
                        if isinstance(encoder, ViT_Encoder):
                            patch_num = (args.patch_size // 3) ** 2
                            mask = create_mask(batch_data.shape[0], patch_num, args.mask_ratio, device)
                            _, features, _, _ = model(batch_data, mask)
                        else:
                            features = model(batch_data)
                        
                        logits = classifier(features)
                        loss = criterion(logits, batch_labels)
                        
                        loss.backward()
                        optimizer.step()
                        
                        epoch_loss += loss.item()
                        _, predicted = torch.max(logits.data, 1)
                        total += batch_labels.size(0)
                        correct += (predicted == batch_labels).sum().item()
                    
                    # 计算准确率
                    epoch_acc = correct / total
                    train_losses.append(epoch_loss / len(train_loader))
                    train_accs.append(epoch_acc)
                    
                    # 保存最佳模型
                    if epoch_acc > best_acc:
                        best_acc = epoch_acc
                
                # 在测试集上评估
                encoder.eval()
                classifier.eval()
                
                test_correct = 0
                test_total = 0
                all_predictions = []
                all_true_labels = []
                
                with torch.no_grad():
                    for batch_data, batch_labels in test_loader:
                        batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                        
                        if isinstance(encoder, ViT_Encoder):
                            patch_num = (args.patch_size // 3) ** 2
                            mask = create_mask(batch_data.shape[0], patch_num, args.mask_ratio, device)
                            _, features, _, _ = encoder(batch_data, mask)
                        else:
                            features = encoder(batch_data)
                        
                        logits = classifier(features)
                        _, predicted = torch.max(logits.data, 1)
                        test_total += batch_labels.size(0)
                        test_correct += (predicted == batch_labels).sum().item()
                        
                        # 收集预测和真实标签用于计算Kappa
                        all_predictions.extend(predicted.cpu().numpy())
                        all_true_labels.extend(batch_labels.cpu().numpy())
                
                test_acc = test_correct / test_total
                
                # 计算Kappa系数和平均准确率
                try:
                    from sklearn.metrics import cohen_kappa_score, accuracy_score
                    from sklearn.metrics import classification_report
                    
                    kappa = cohen_kappa_score(all_true_labels, all_predictions)
                    
                    # 计算每个类别的准确率
                    report = classification_report(all_true_labels, all_predictions, output_dict=True, zero_division=0)
                    class_accuracies = []
                    for i in range(1, len(report) - 3):  # 跳过 'accuracy', 'macro avg', 'weighted avg'
                        if str(i) in report:
                            class_accuracies.append(report[str(i)]['precision'])
                    
                    # 计算平均准确率
                    aa = np.mean(class_accuracies) if class_accuracies else test_acc
                    
                    # 计算补丁级别的混淆矩阵和Patch AA
                    patch_conf_matrix, patch_aa, _, _ = compute_patch_level_confusion_matrix(
                        encoder, classifier, test_loader, device, args.patch_size
                    )
                    
                except Exception as e:
                    logger_instance.info(f"计算Kappa系数和AA失败: {e}")
                    kappa = 0.0
                    aa = test_acc
                    patch_aa = 0.0
                
                # 记录结果
                result = {
                    'config_name': config['name'],
                    'config': config,
                    'OA': test_acc * 100,
                    'AA': aa * 100,
                    'KC': kappa,
                    'Patch_AA': patch_aa * 100,
                    'train_losses': train_losses,
                    'final_loss': train_losses[-1] if train_losses else 0.0
                }
                
                dataset_results.append(result)
                
                logger_instance.info(f"配置 {config['name']}: OA = {result['OA']:.2f}%, AA = {result['AA']:.2f}%")
                
                # 为所有配置生成T-SNE图
                if args.generate_tsne:
                    generate_tsne_for_config(encoder, classifier, test_loader, dataset_name, config['name'])
                
            except Exception as e:
                logger_instance.info(f"配置 {config['name']} 实验失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 保存数据集结果
        all_results[dataset_name] = {
            'dataset': dataset_name,
            'timestamp': datetime.datetime.now().isoformat(),
            'results': dataset_results
        }
        
        # 生成可视化
        plot_ablation_results(dataset_results, dataset_name)
        
        # 打印最佳结果
        if dataset_results:
            best_result = max(dataset_results, key=lambda x: x['OA'])
            logger_instance.info(f"\n{dataset_name} 最佳组件配置:")
            logger_instance.info(f"- 配置: {best_result['config_name']}")
            logger_instance.info(f"- OA: {best_result['OA']:.2f}%")
            logger_instance.info(f"- AA: {best_result['AA']:.2f}%")
    
    # 生成汇总报告
    generate_ablation_summary(all_results)
    
    return all_results

def generate_tsne_for_config(encoder, classifier, test_loader, dataset_name, config_name):
    """为特定配置生成T-SNE图"""
    logger_instance.info(f"为 {dataset_name} - {config_name} 生成T-SNE图...")
    
    encoder.eval()
    classifier.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            
            if isinstance(encoder, ViT_Encoder):
                patch_num = (args.patch_size // 3) ** 2
                mask = create_mask(batch_data.shape[0], patch_num, args.mask_ratio, device)
                _, features, _, _ = encoder(batch_data, mask)
            else:
                features = encoder(batch_data)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(batch_labels.cpu().numpy())
            
            if len(all_features) * args.batch_size > 1000:  # 限制样本数
                break
    
    if all_features:
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # 过滤有效标签
        valid_mask = all_labels > 0
        if np.sum(valid_mask) < 10:
            return
        
        features = all_features[valid_mask]
        labels = all_labels[valid_mask]
        
        try:
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)-1))
            features_2d = tsne.fit_transform(features)
            
            # 绘制T-SNE图
            plt.figure(figsize=(8, 6))
            scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='tab10', alpha=0.7)
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            
            # 添加图例
            legend1 = plt.legend(*scatter.legend_elements(), title="类别")
            plt.gca().add_artist(legend1)
            
            # 保存图片
            save_dir = f'./visualization/ablation_tsne/{dataset_name}'
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"tsne_{config_name.replace(' ', '_').replace('+', '_')}.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            logger_instance.info(f"T-SNE图已保存: {save_path}")
            
        except Exception as e:
            logger_instance.info(f"T-SNE图生成失败: {e}")

def plot_ablation_results(results, dataset_name):
    """绘制组件消融结果"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. OA对比
        ax1 = axes[0, 0]
        config_names = [r['config_name'] for r in results]
        oa_values = [r['OA'] for r in results]
        
        bars1 = ax1.bar(range(len(config_names)), oa_values, color='skyblue')
        ax1.set_xlabel('组件配置')
        ax1.set_ylabel('OA (%)')
        ax1.set_xticks(range(len(config_names)))
        ax1.set_xticklabels(config_names, rotation=45, ha='right')
        
        # 添加数值标签
        for i, v in enumerate(oa_values):
            ax1.text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # 2. AA对比
        ax2 = axes[0, 1]
        aa_values = [r['AA'] for r in results]
        
        bars2 = ax2.bar(range(len(config_names)), aa_values, color='lightgreen')

        ax2.set_xlabel('组件配置')
        ax2.set_ylabel('AA (%)')
        ax2.set_xticks(range(len(config_names)))
        ax2.set_xticklabels(config_names, rotation=45, ha='right')
        
        # 添加数值标签
        for i, v in enumerate(aa_values):
            ax2.text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # 3. 训练损失曲线
        ax3 = axes[1, 0]
        for i, result in enumerate(results):
            if result['train_losses']:
                ax3.plot(result['train_losses'], label=result['config_name'], linewidth=2, alpha=0.8)
        

        ax3.set_xlabel('训练轮次')
        ax3.set_ylabel('损失值')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. 配置对比表格
        ax4 = axes[1, 1]
        ax4.axis('tight')
        ax4.axis('off')
        
        # 创建表格数据
        table_data = []
        for result in results:
            table_data.append([
                result['config_name'],
                f"{result['OA']:.2f}%",
                f"{result['AA']:.2f}%",
                f"{result['Patch_AA']:.2f}%",
                f"{result['final_loss']:.4f}"
            ])
        
        table = ax4.table(cellText=table_data,
                         colLabels=['配置', 'OA (%)', 'AA (%)', 'Patch AA (%)', '最终损失'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        
        plt.tight_layout()
        
        # 保存图片
        save_dir = f'./visualization/ablation_results'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"component_ablation_{dataset_name}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger_instance.info(f"组件消融结果图已保存: {save_path}")
        
    except Exception as e:
        logger_instance.info(f"绘制消融结果失败: {e}")

def generate_ablation_summary(all_results):
    """生成汇总报告"""
    try:
        # 创建汇总数据
        summary_data = []
        
        for dataset_name, dataset_results in all_results.items():
            for result in dataset_results['results']:
                summary_data.append({
                    'Dataset': dataset_name,
                    'Configuration': result['config_name'],
                    'OA (%)': f"{result['OA']:.2f}",
                    'AA (%)': f"{result['AA']:.2f}",
                    'Patch AA (%)': f"{result['Patch_AA']:.2f}",
                    'KC (κ)': f"{result['KC']:.4f}"
                })
        
        # 创建DataFrame
        import pandas as pd
        df = pd.DataFrame(summary_data)
        
        # 保存为CSV
        save_dir = './visualization/ablation_results'
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, "component_ablation_summary.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        # 保存为Excel
        excel_path = os.path.join(save_dir, "component_ablation_summary.xlsx")
        df.to_excel(excel_path, index=False, engine='openpyxl')
        
        logger_instance.info(f"汇总表格已保存: {csv_path}, {excel_path}")
        
    except Exception as e:
        logger_instance.info(f"生成汇总报告失败: {e}")

# 开始训练线性分类器
loss_meter = AverageMeter('Loss')
acc_meter = AverageMeter('Accuracy')

# 用于记录训练历史
train_losses = []
train_accs = []
val_accs = []

# 检查是否运行组件消融实验
if args.component_ablation:
    run_component_ablation()
    exit(0)

# 训练循环
logger_instance.info("Starting linear classifier training...")
best_acc = 0.0
epochs_no_improve = 0

for epoch in tqdm(range(1, args.epoch + 1), desc="Training the linear classifier"):
    loss_meter.reset()
    # Train modes
    if args.finetune_encoder:
        model.train()
    else:
        model.eval()
    classifier.train()
    if proj_layer is not None:
        proj_layer.train()
    if bnneck is not None:
        bnneck.train()
    
    for batch_idx, (data, label) in enumerate(train_loader):
        data, label = data.to(device), label.to(device)
        batch_size = data.shape[0]
        
        # optional light augmentation
        if args.train_aug:
            if np.random.rand() < 0.5:
                data = torch.flip(data, dims=[2])
            if np.random.rand() < 0.5:
                data = torch.flip(data, dims=[3])
        
        optimizer.zero_grad()
        
        def forward_once(x):
            if args.finetune_encoder:
                if args.use_gan_mae:
                    patch_num = (args.patch_size // 3) ** 2
                    mask = create_mask(x.shape[0], patch_num, args.mask_ratio, device)
                    _, feats, _, _ = model(x, mask)
                else:
                    feats = model(x)
            else:
                with torch.no_grad():
                    if args.use_gan_mae:
                        patch_num = (args.patch_size // 3) ** 2
                        mask = create_mask(x.shape[0], patch_num, args.mask_ratio, device)
                        _, feats, _, _ = model(x, mask)
                    else:
                        feats = model(x)
            # 可选特征投影到K维
            if proj_layer is not None:
                feats = proj_layer(feats)
            # BNNeck and dropout
            if bnneck is not None:
                feats = bnneck(feats)
            if args.feat_dropout > 0 and classifier.training:
                feats = F.dropout(feats, p=args.feat_dropout, training=True)
            if args.cosine_classifier:
                feats_norm = F.normalize(feats, dim=1)
                weight_norm = F.normalize(classifier.weight, dim=1)
                logits_all = F.linear(feats_norm, weight_norm)
                if args.subcenter_k and int(args.subcenter_k) > 1:
                    K = int(args.subcenter_k)
                    logits_all = logits_all.view(logits_all.size(0), N_CLASSES, K)
                    logits = logits_all.max(dim=2).values
                else:
                    logits = logits_all
                scale = cosine_scale_param if (args.trainable_scale and cosine_scale_param is not None) else torch.tensor(args.cosine_scale, device=device)
                logits = scale * logits
                if classifier.training and args.use_ldam:
                    idx = torch.arange(x.shape[0], device=device)
                    logits[idx, label] = logits[idx, label] - scale * ldam_margins[label]
            else:
                logits = classifier(feats)
            return logits
        
        # R-Drop: dual forward
        if args.rdrop_alpha > 0:
            logits1 = forward_once(data)
            logits2 = forward_once(data)
            if args.use_focal_loss:
                loss_ce = 0.5 * (criterion(logits1, label) + criterion(logits2, label))
            else:
                loss_ce = 0.5 * (criterion(logits1, label) + criterion(logits2, label))
            # symmetric KL
            p1 = F.log_softmax(logits1, dim=1)
            p2 = F.log_softmax(logits2, dim=1)
            q1 = p1.exp(); q2 = p2.exp()
            kl_12 = F.kl_div(p1, q2, reduction='batchmean')
            kl_21 = F.kl_div(p2, q1, reduction='batchmean')
            loss = loss_ce + args.rdrop_alpha * 0.5 * (kl_12 + kl_21)
            logits = (logits1 + logits2) / 2
        else:
            logits = forward_once(data)
            loss = criterion(logits, label)
        
        loss.backward()
        if args.finetune_encoder:
            torch.nn.utils.clip_grad_norm_(list(classifier.parameters()) + list(model.parameters()), max_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        acc = (logits.argmax(dim=1) == label).float().mean().item()
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(acc, batch_size)
    
    # 每个epoch结束后在验证集上评估
    val_acc, _ = test_on_dataset(model, classifier, val_loader, device)
    
    # SWA update after each epoch (classifier only)
    if args.use_swa and swa_classifier is not None:
        with torch.no_grad():
            for p_avg, p in zip(swa_classifier.parameters(), classifier.parameters()):
                p_avg.data.mul_(args.swa_decay).add_(p.data, alpha=(1.0 - args.swa_decay))
    
    # 记录训练历史
    train_losses.append(loss_meter.avg)
    train_accs.append(acc_meter.avg)
    val_accs.append(val_acc)
    
    # 打印训练信息
    logger_instance.info(f"Epoch [{epoch}/{args.epoch}] Train Loss: {loss_meter.avg:.4f} Train Acc: {acc_meter.avg*100:.2f}% Val Acc: {val_acc*100:.2f}%")
    
    # 早停与最佳模型
    if val_acc > best_acc:
        best_acc = val_acc
        epochs_no_improve = 0
        # 保存模型
        os.makedirs('checkpoints/linear_classifier', exist_ok=True)
        model_save_path = f'checkpoints/linear_classifier/{args.dataset}_linear_classifier.pth'
        # Save classifier and metadata; also save encoder_state if finetuning is enabled
        save_payload = {
            'classifier': classifier.state_dict(),
            'epoch': epoch,
            'accuracy': val_acc,
            'encoder_checkpoint': args.model_path if args.model_path else f'checkpoints/gan_mae/{args.dataset}/gan_mae_best.pth',
            'cosine_classifier': args.cosine_classifier,
            'cosine_scale': args.cosine_scale,
            'feature_dim': int(args.feat_dim) if hasattr(args,'feat_dim') and args.feat_dim is not None else 1024,
            'n_classes': N_CLASSES,
            'proj_layer': (proj_layer.state_dict() if proj_layer is not None else None)
        }
        if args.finetune_encoder:
            try:
                save_payload['encoder_state'] = model.state_dict()
            except Exception as save_err:
                logger_instance.info(f"保存encoder_state失败: {save_err}")
        torch.save(save_payload, model_save_path)
        logger_instance.info(f"保存最佳模型，准确率: {val_acc*100:.2f}%")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= args.early_stop_patience:
            logger_instance.info(f"Early stopping triggered at epoch {epoch}")
            break

# 在测试集上评估前，若存在已保存的最佳分类器，则优先加载
best_clf_path = f'checkpoints/linear_classifier/{args.dataset}_linear_classifier.pth'
if os.path.exists(best_clf_path) and (args.epoch == 0 or args.force_load_best):
    try:
        best_state = torch.load(best_clf_path, map_location=device)
        # 如果当前分类器设置与保存的不一致，则重建分类器
        saved_cosine = best_state.get('cosine_classifier', None)
        saved_scale = best_state.get('cosine_scale', None)
        saved_featdim = best_state.get('feature_dim', 1024)
        saved_nclasses = best_state.get('n_classes', N_CLASSES)
        if saved_cosine is not None and (bool(saved_cosine) != bool(args.cosine_classifier) or saved_nclasses != N_CLASSES or saved_featdim != int(args.feat_dim)):
            logger_instance.info("检测到保存的分类器配置与当前不一致，按保存的配置重建分类器以匹配权重")
            # 若保存的feature_dim与当前不同，同步args并重建proj_layer
            if int(args.feat_dim) != saved_featdim:
                args.feat_dim = int(saved_featdim)
                feat_dim = int(saved_featdim)
                if feat_dim != 1024:
                    proj_layer = nn.Linear(1024, feat_dim, bias=False).to(device)
                else:
                    proj_layer = None
            if saved_cosine:
                classifier = nn.Linear(in_features=saved_featdim, out_features=saved_nclasses, bias=False).to(device)
                args.cosine_classifier = True
                args.cosine_scale = float(saved_scale) if saved_scale is not None else args.cosine_scale
            else:
                classifier = nn.Linear(in_features=saved_featdim, out_features=saved_nclasses).to(device)
        classifier.load_state_dict(best_state['classifier'])
        # 恢复proj_layer权重
        if 'proj_layer' in best_state and best_state['proj_layer'] is not None and proj_layer is not None:
            try:
                proj_layer.load_state_dict(best_state['proj_layer'])
            except Exception as _e:
                logger_instance.info(f"恢复proj_layer失败: {_e}")
        logger_instance.info(f"已加载最佳分类器用于最终评估: {best_clf_path}")
        logger_instance.info(f"最佳分类器训练轮次: {best_state.get('epoch', 'unknown')}, 准确率: {best_state.get('accuracy', 'unknown')}")
        
        # 优先恢复训练时的encoder_state，保证与分类器匹配
        if 'encoder_state' in best_state:
            try:
                model.load_state_dict(best_state['encoder_state'])
                logger_instance.info("已恢复与最佳分类器匹配的编码器参数 (encoder_state)")
            except Exception as eenc:
                logger_instance.info(f"恢复encoder_state失败: {eenc}")
        else:
            enc_ckpt = best_state.get('encoder_checkpoint', None)
            if enc_ckpt and os.path.exists(enc_ckpt):
                try:
                    enc_state = torch.load(enc_ckpt, map_location=device)
                    model.load_state_dict(enc_state['encoder'])
                    logger_instance.info(f"已从 {enc_ckpt} 恢复编码器参数，尽量匹配分类器")
                except Exception as ee:
                    logger_instance.info(f"加载encoder_checkpoint失败: {ee}")
            elif args.use_gan_mae and (args.model_path is None or not os.path.exists(args.model_path)):
                possible_encoder = f'checkpoints/gan_mae/{args.dataset}/gan_mae_best.pth'
                if os.path.exists(possible_encoder):
                    try:
                        enc_state = torch.load(possible_encoder, map_location=device)
                        model.load_state_dict(enc_state['encoder'])
                        logger_instance.info(f"为匹配最佳分类器，已加载编码器: {possible_encoder}")
                    except Exception as ee:
                        logger_instance.info(f"加载匹配编码器失败: {ee}")
    except Exception as e:
        logger_instance.info(f"加载最佳分类器失败，使用当前分类器权重评估: {e}")

# If SWA enabled, evaluate with SWA-averaged classifier (backup and swap)
backup_classifier_state = None
if args.use_swa and swa_classifier is not None:
    backup_classifier_state = copy.deepcopy(classifier.state_dict())
    classifier.load_state_dict(swa_classifier.state_dict())
    logger_instance.info("使用SWA-EMA分类器权重进行最终评估")

# 在测试集上评估最终模型
test_acc, conf_matrix = test_on_dataset(model, classifier, test_loader, device)
logger_instance.info(f"测试集准确率: {test_acc*100:.2f}%")
logger_instance.info(f"混淆矩阵:\n{conf_matrix}")

# 计算补丁级别的混淆矩阵和Patch AA
logger_instance.info("计算补丁级别的混淆矩阵...")
patch_conf_matrix, patch_aa, valid_labels, valid_preds = compute_patch_level_confusion_matrix(
    model, classifier, test_loader, device, args.patch_size
)
logger_instance.info(f"补丁级别混淆矩阵:\n{patch_conf_matrix}")
logger_instance.info(f"Patch AA: {patch_aa*100:.2f}%")

# 将补丁级别数据保存为全局变量，供后续可视化使用
global_patch_valid_labels = valid_labels
global_patch_valid_preds = valid_preds
global_patch_aa = patch_aa

# 收集特征和标签用于t-SNE可视化
sample_features, sample_true_labels, sample_pred_labels = [], [], []
logger_instance.info("收集特征和标签用于t-SNE可视化...")

# 仅使用部分测试数据以防内存不足
max_samples = 1000
sample_count = 0

model.eval()
classifier.eval()
if proj_layer is not None:
    proj_layer.eval()
with torch.no_grad():
    for data, labels in test_loader:
        if sample_count >= max_samples:
            break
            
        data, labels = data.to(device), labels.to(device)
        batch_size = data.shape[0]
        
        # 提取特征
        if isinstance(model, ViT_Encoder):
            # GAN-MAE encoder使用不同的前向传播
            patch_num = (args.patch_size // 3) ** 2
            mask = create_mask(batch_size, patch_num, args.mask_ratio, device)
            
            x_vis, features, mu, sigma = model(data, mask)
        else:
            # 标准ViT
            features = model(data)
        # 可选特征投影到K维
        if proj_layer is not None:
            features = proj_layer(features)
        if bnneck is not None:
            features = bnneck(features)
            
        # 获取预测标签
        logits = classifier(features)
        _, preds = torch.max(logits, dim=1)
        
        # 收集数据
        sample_features.append(features.cpu().numpy())
        sample_true_labels.append(labels.cpu().numpy())
        sample_pred_labels.append(preds.cpu().numpy())
        
        sample_count += batch_size

# 合并收集的数据
if sample_features:
    sample_features = np.vstack(sample_features)
    sample_true_labels = np.concatenate(sample_true_labels)
    sample_pred_labels = np.concatenate(sample_pred_labels)
    
    logger_instance.info(f"使用{len(sample_features)}个样本进行t-SNE可视化...")
    
    # 使用新的t-SNE分类效果可视化函数
    class_names = [f"类别{i}" for i in range(N_CLASSES)]
    visualizer.plot_tsne_classification(
        features=sample_features,
        true_labels=sample_true_labels,
        pred_labels=sample_pred_labels,
        class_names=class_names,
        title=f"{args.dataset} t-SNE特征空间可视化",
        filename=f"{args.dataset}_tsne_classification.png",
        show_boundary=False
    )

# 可视化训练历史
visualizer.plot_training_history(
    losses=train_losses,
    accuracies=train_accs,
    val_accuracies=val_accs,
    title=f"{args.dataset} 线性分类器训练过程",
    filename=f"{args.dataset}_training_history.png"
)

# 在完整图像上测试
logger_instance.info("在完整图像上进行测试...")
results = test_on_full_image(model, classifier, full_img=img, full_gt=gt, eval_mask=test_gt)
logger_instance.info(f"完整图像评估结果:")
# 保存分类图（无黑边、干净风格）
try:
    visualizer.plot_classification_map(
        image=img,
        gt_map=results.get("target_map", gt),
        pred_map=results.get("predicted_map", None),
        class_names=LABEL_VALUES,
        title=f"{args.dataset} Classification",
        filename=f"{args.dataset}_classification_map.png"
    )
except Exception as vis_err:
    logger_instance.info(f"分类图保存失败: {vis_err}")
for metric_name, value in results.items():
    if isinstance(value, (int, float)):
        if metric_name == "Accuracy":
            logger_instance.info(f"{metric_name}: {value:.2f}%")  # Accuracy已经乘以100
        elif metric_name == "Kappa" or "scores" in metric_name:
            logger_instance.info(f"{metric_name}: {value*100:.2f}%")  # Kappa和F1需要乘以100
        else:
            logger_instance.info(f"{metric_name}: {value*100:.2f}%")
    else:
        if metric_name != "predicted_map" and metric_name != "target_map":
            logger_instance.info(f"{metric_name}: {value}")

# 创建t-SNE对完整图像预测结果的可视化
if "target_map" in results and "predicted_map" in results:
    # 提取非背景像素
    valid_mask = results["target_map"] > 0
    
    # 仅收集有标签的像素点
    if np.any(valid_mask):
        logger_instance.info("创建完整图像分类结果的t-SNE可视化...")
        
        # 加载图像并提取特征
        try:
            # 使用当前训练好的模型提取特征
            # 首先准备数据
            patch_size = args.patch_size
            img_data = img  # 使用之前加载的PCA处理后的图像
            target_map = results["target_map"]
            pred_map = results["predicted_map"]
            
            # 提取有效像素点的特征和标签
            # 我们将收集最多10000个样本点，以避免内存问题
            max_pixel_samples = 10000
            
            # 找到有效像素的坐标
            valid_coords = np.where(valid_mask)
            
            # 如果有效像素太多，随机采样
            if len(valid_coords[0]) > max_pixel_samples:
                logger_instance.info(f"有效像素点过多，随机采样{max_pixel_samples}个点...")
                idx = np.random.choice(len(valid_coords[0]), max_pixel_samples, replace=False)
                valid_y = valid_coords[0][idx]
                valid_x = valid_coords[1][idx]
            else:
                valid_y = valid_coords[0]
                valid_x = valid_coords[1]
            
            # 收集这些像素点周围的patch
            features_list = []
            true_labels = []
            pred_labels = []
            
            half_patch = patch_size // 2
            for i, (y, x) in enumerate(zip(valid_y, valid_x)):
                # 检查是否在边界内
                if (y >= half_patch and y < img_data.shape[0] - half_patch and 
                    x >= half_patch and x < img_data.shape[1] - half_patch):
                    
                    # 提取patch
                    patch = img_data[y-half_patch:y+half_patch+1, x-half_patch:x+half_patch+1, :]
                    
                    # 转换为PyTorch格式
                    patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
                    
                    # 使用模型提取特征
                    with torch.no_grad():
                        if isinstance(model, ViT_Encoder):
                            # GAN-MAE encoder使用不同的前向传播
                            patch_num = (args.patch_size // 3) ** 2
                            mask = torch.zeros(1, patch_num, device=device)
                            mask_bool = mask.bool()
                            
                            x_vis, feature, mu, sigma = model(patch_tensor, mask_bool)
                        else:
                            # 标准ViT
                            feature = model(patch_tensor)
                        
                    # 收集数据
                    features_list.append(feature.cpu().numpy()[0])
                    true_labels.append(target_map[y, x])
                    pred_labels.append(pred_map[y, x])
            
            # 转换为numpy数组
            if features_list:
                features_np = np.array(features_list)
                true_labels_np = np.array(true_labels)
                pred_labels_np = np.array(pred_labels)
                
                logger_instance.info(f"收集了{len(features_list)}个像素点的特征用于t-SNE可视化")
                
                # 使用t-SNE可视化函数
                class_names = [f"类别{i}" for i in range(N_CLASSES)]
                visualizer.plot_tsne_classification(
                    features=features_np,
                    true_labels=true_labels_np,
                    pred_labels=pred_labels_np,
                    class_names=class_names,
                    title=f"{args.dataset} 完整图像t-SNE特征空间可视化",
                    filename=f"{args.dataset}_full_image_tsne.png",
                    show_boundary=True,
                    perplexity=min(30, len(features_np) // 5)  # 调整perplexity以适应样本数量
                )
        except Exception as e:
            logger_instance.info(f"创建完整图像t-SNE可视化失败: {e}")

# 可视化混淆矩阵
class_names = [f"类别{i}" for i in range(N_CLASSES)]
if "target_map" in results and "predicted_map" in results:
    y_true = results["target_map"][results["target_map"] > 0].flatten()
    y_pred = results["predicted_map"][results["target_map"] > 0].flatten()

    visualizer.plot_confusion_matrix(
        y_true=y_true, 
        y_pred=y_pred,
        class_names=class_names,
        title=f"{args.dataset} 混淆矩阵",
        filename=f"{args.dataset}_confusion_matrix.png"
    )

# 自动生成分类对比图和差异图
if "target_map" in results and "predicted_map" in results:
    logger_instance.info("生成分类对比图、差异图和预测结果叠加图...")
    
    # 获取真实标签和预测结果
    gt_map = results["target_map"]
    pred_map = results["predicted_map"]
    
    # 生成分类对比图
    comparison_path = os.path.join(visualizer.save_path, f"{args.dataset}_classification_comparison.png")
    plot_classification_comparison(gt_map, pred_map, args.dataset, comparison_path)
    
    # 生成分类差异图
    difference_path = os.path.join(visualizer.save_path, f"{args.dataset}_classification_difference.png")
    plot_classification_difference(gt_map, pred_map, args.dataset, difference_path)
    
    # 生成预测结果叠加图（使用真实标签配色风格显示预测结果）
    overlay_path = os.path.join(visualizer.save_path, f"{args.dataset}_prediction_overlay.png")
    plot_prediction_overlay(gt_map, pred_map, args.dataset, overlay_path)
    
    logger_instance.info("分类对比图、差异图和预测结果叠加图生成完成！")

# 可视化补丁级别混淆矩阵
logger_instance.info("绘制补丁级别混淆矩阵...")
try:
    # 获取补丁级别的标签名称（排除背景类）
    patch_class_names = [f"类别{i}" for i in range(1, N_CLASSES)]  # 从类别1开始
    
    # 检查是否有有效的补丁级别数据
    if 'global_patch_valid_labels' in globals() and 'global_patch_valid_preds' in globals() and len(global_patch_valid_labels) > 0 and len(global_patch_valid_preds) > 0:
        # 绘制补丁级别混淆矩阵
        visualizer.plot_confusion_matrix(
            y_true=global_patch_valid_labels, 
            y_pred=global_patch_valid_preds,
            class_names=patch_class_names,
            title=f"{args.dataset} 补丁级别混淆矩阵 (Patch AA: {global_patch_aa*100:.2f}%)",
            filename=f"{args.dataset}_patch_confusion_matrix.png"
        )
        
        logger_instance.info(f"补丁级别混淆矩阵已保存: {args.dataset}_patch_confusion_matrix.png")
    else:
        logger_instance.info("补丁级别数据不可用，跳过补丁级别混淆矩阵绘制")
        
except Exception as e:
    logger_instance.info(f"绘制补丁级别混淆矩阵失败: {e}")

# 可视化分类地图
try:
    if "target_map" in results and "predicted_map" in results:
        visualizer.plot_classification_map(
            image=img, 
            gt_map=results["target_map"],
            pred_map=results["predicted_map"],
            class_names=class_names,
            title=f"{args.dataset} 分类结果图",
            filename=f"{args.dataset}_classification_map.png"
        )
        logger_instance.info("分类地图已保存")
except Exception as e:
    logger_instance.info(f"绘制分类地图失败: {e}")

print("#"*50)
if "predicted_map" in results:
    print(np.unique(results["predicted_map"]))

# 尝试提取特征并可视化 (可选)
try:
    # 获取100个随机样本用于特征可视化
    sample_data, sample_labels = [], []
    for batch_data, batch_labels in test_loader:
        if len(sample_data) < 100:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            with torch.no_grad():
                if args.use_gan_mae:
                    batch_size = batch_data.shape[0]
                    patch_num = (args.patch_size // 3) ** 2
                    mask = torch.zeros(batch_size, patch_num, device=device)
                    mask_bool = mask.bool()
                    _, features, _, _ = model(batch_data, mask_bool)
                else:
                    features = model(batch_data)
                
                sample_data.append(features.cpu().numpy())
                sample_labels.append(batch_labels.cpu().numpy())
    
    if sample_data:
        sample_data = np.concatenate(sample_data)
        sample_labels = np.concatenate(sample_labels)
        
        visualizer.plot_feature_embedding(
            features=sample_data,
            labels=sample_labels,
            class_names=class_names,
            method='t-SNE',
            title=f"{args.dataset} Feature Embedding",
            filename=f"{args.dataset}_feature_embedding.png"
        )
except Exception as e:
    logger_instance.info(f"特征可视化失败: {str(e)}")

logger_instance.info("评估和可视化完成。")
logger_instance.info(f"可视化结果保存在: {visualizer.save_path}") 