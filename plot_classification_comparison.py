import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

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
    
    # 创建颜色映射
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_classes)))
    color_map = {cls: colors[i] for i, cls in enumerate(unique_classes)}
    
    # 绘制真实标签
    ax1.set_title('Ground Truth', fontsize=14, fontweight='bold')
    for cls in unique_classes:
        mask = gt_map == cls
        ax1.imshow(np.where(mask, cls, np.nan), cmap='Set3', vmin=1, vmax=len(unique_classes))
    
    ax1.set_xlabel('X', fontsize=12)
    ax1.set_ylabel('Y', fontsize=12)
    ax1.grid(False)
    ax1.set_aspect('equal')
    
    # 绘制预测结果
    ax2.set_title('Prediction', fontsize=14, fontweight='bold')
    for cls in unique_classes:
        mask = pred_map == cls
        ax2.imshow(np.where(mask, cls, np.nan), cmap='Set3', vmin=1, vmax=len(unique_classes))
    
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
    
    # 显示图片
    plt.show()

def plot_classification_difference(gt_map, pred_map, dataset_name, save_path):
    """
    绘制分类差异图：显示预测与真实标签的差异
    
    参数:
    - gt_map: 真实标签地图
    - pred_map: 预测结果地图
    - dataset_name: 数据集名称
    - save_path: 保存路径
    """
    
    # 创建差异图
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # 计算差异：0=正确分类，1=错误分类
    difference = (gt_map != pred_map).astype(int)
    
    # 只显示有标签的区域（排除背景）
    valid_mask = gt_map > 0
    difference_display = np.where(valid_mask, difference, np.nan)
    
    # 绘制差异图
    im = ax.imshow(difference_display, cmap='RdYlBu_r', vmin=0, vmax=1)
    ax.set_title(f'{dataset_name} Classification Difference\n(Red: Correct, Blue: Incorrect)', 
                fontsize=14, fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Classification Status', fontsize=12)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Correct', 'Incorrect'])
    
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.grid(False)
    ax.set_aspect('equal')
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"分类差异图已保存至: {save_path}")
    
    # 显示图片
    plt.show()

# 示例使用
if __name__ == "__main__":
    # 这里需要你提供真实标签和预测结果的数据
    # 假设数据已经加载
    print("请提供真实标签和预测结果数据来生成分类对比图")
    print("使用方法:")
    print("plot_classification_comparison(gt_map, pred_map, 'IndianPines', 'output.png')")
    print("plot_classification_difference(gt_map, pred_map, 'IndianPines', 'difference.png')") 