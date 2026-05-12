import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score, f1_score
from sklearn.manifold import TSNE
import umap
import seaborn as sns
import torch
import torch.nn as nn
from tqdm import tqdm
import platform
import warnings

# 忽略警告
warnings.filterwarnings("ignore")

# ===== 改进的中文字体设置开始 =====
# 直接设置中文字体
plt.rcParams['font.family'] = 'sans-serif'

# 设置字体候选列表
if platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS'] + plt.rcParams.get('font.sans-serif', [])
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Source Han Sans CN', 'Droid Sans Fallback'] + plt.rcParams.get('font.sans-serif', [])

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 尝试直接加载字体文件（最可靠的方法）
CHINESE_FONT_PROP = None
try:
    if platform.system() == 'Windows':
        # Windows系统常见中文字体路径
        potential_fonts = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\msyhbd.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Users\admin\.matplotlib\fonts\ttf\msyh.ttc",  # matplotlib目录
        ]
    else:
        # Linux/Mac系统常见中文字体路径
        potential_fonts = [
            "/usr/share/fonts/wenquanyi/wqy-zenhei.ttc",
            "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ]
    
    # 尝试所有可能的字体文件
    font_found = False
    for font_path in potential_fonts:
        if os.path.exists(font_path):
            CHINESE_FONT_PROP = fm.FontProperties(fname=font_path)
            print(f"成功加载中文字体文件: {font_path}")
            font_found = True
            break
    
    # 如果没有在默认位置找到，尝试使用fontManager查找
    if not font_found:
        # 搜索包含关键字的字体
        keywords = ["msyh", "microsoft yahei", "微软雅黑", "simhei", "黑体", "simsun", "宋体", 
                   "wenquanyi", "wqy", "noto sans cjk"]
        
        for font_file in fm.findSystemFonts():
            font_file_lower = font_file.lower()
            if any(keyword in font_file_lower for keyword in keywords):
                CHINESE_FONT_PROP = fm.FontProperties(fname=font_file)
                print(f"成功加载中文字体文件: {font_file}")
                font_found = True
                break
                
    # 如果找到了字体文件，将其应用到全局配置
    if font_found and CHINESE_FONT_PROP:
        plt.rcParams['font.sans-serif'] = [CHINESE_FONT_PROP.get_name()] + plt.rcParams.get('font.sans-serif', [])
except Exception as e:
    print(f"加载中文字体文件失败: {e}")
# ===== 改进的中文字体设置结束 =====

class Visualizer:
    """
    高光谱图像分类的可视化工具类
    """
    def __init__(self, save_path='./visualization', clean=False):
        """
        初始化可视化器
        
        参数:
            save_path: 保存可视化结果的路径
            clean: 生成无中文、无网格、无黑边的干净风格图片
        """
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        
        # 是否使用干净风格
        self.clean = clean
        
        # 设置图表样式
        if self.clean:
            plt.style.use('default')
        else:
            plt.style.use('seaborn-v0_8-whitegrid')
        
        # 使用全局字体对象
        self.font_prop = None if self.clean else CHINESE_FONT_PROP
        
        # 尝试获取一个有效的中文字体（如果全局字体对象为空）
        if (not self.clean) and self.font_prop is None:
            try:
                if platform.system() == 'Windows':
                    # 尝试找到微软雅黑字体
                    for font_name in ['Microsoft YaHei', 'SimHei', 'SimSun']:
                        try:
                            self.font_prop = fm.FontProperties(family=font_name)
                            break
                        except:
                            pass
                else:
                    # 尝试找到WenQuanYi等字体
                    for font_name in ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Source Han Sans CN']:
                        try:
                            self.font_prop = fm.FontProperties(family=font_name)
                            break
                        except:
                            pass
            except Exception as e:
                print(f"设置中文字体时出错: {e}")
        
    def plot_training_history(self, losses=None, accuracies=None, val_accuracies=None, 
                              title="训练过程", filename="training_history.png"):
        """
        绘制训练历史曲线
        
        参数:
            losses: 训练损失列表
            accuracies: 训练准确率列表
            val_accuracies: 验证准确率列表
            title: 图表标题
            filename: 保存的文件名
        """
        # 确保中文标签正确显示
        plt.rcParams['font.family'] = 'sans-serif'
        if platform.system() == 'Windows':
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
        else:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])
        
        plt.figure(figsize=(12, 5))
        
        # 创建双Y轴图
        ax1 = plt.gca()
        ax2 = ax1.twinx()
        
        # 绘制损失曲线
        if losses is not None:
            epochs = range(1, len(losses) + 1)
            ax1.plot(epochs, losses, 'b-', marker='o', markersize=4, label='训练损失')
            ax1.set_xlabel('训练轮次', fontproperties=self.font_prop, fontsize=12)
            ax1.set_ylabel('损失值', color='b', fontproperties=self.font_prop, fontsize=12)
            ax1.tick_params(axis='y', labelcolor='b')
        
        # 绘制准确率曲线
        if accuracies is not None or val_accuracies is not None:
            if accuracies is not None:
                epochs = range(1, len(accuracies) + 1)
                ax2.plot(epochs, accuracies, 'r-', marker='s', markersize=4, label='训练准确率')
            
            if val_accuracies is not None:
                epochs = range(1, len(val_accuracies) + 1)
                ax2.plot(epochs, val_accuracies, 'g-', marker='^', markersize=4, label='验证准确率')
            
            ax2.set_ylabel('准确率', color='r', fontproperties=self.font_prop, fontsize=12)
            ax2.tick_params(axis='y', labelcolor='r')
            ax2.set_ylim(0, 1.05)
        
        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        legend = ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', prop=self.font_prop)
        
        # 确保图例标签使用中文字体
        for text in legend.get_texts():
            plt.setp(text, fontproperties=self.font_prop)
        
        plt.title(title if not self.clean else title, fontproperties=self.font_prop, fontsize=14)
        if not self.clean:
            plt.grid(True, linestyle='--', alpha=0.3)
        else:
            plt.grid(False)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None,
                              title="混淆矩阵", filename="confusion_matrix.png", 
                              normalize=True, figsize=(10, 8)):
        """
        绘制混淆矩阵
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            class_names: 类别名称列表
            title: 图表标题
            filename: 保存的文件名
            normalize: 是否归一化
            figsize: 图表大小
        """
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=figsize)
        
        # 确保中文标签正确显示
        plt.rcParams['font.family'] = 'sans-serif'
        if platform.system() == 'Windows':
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
        else:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])
        
        # 为数据创建中文标签（如果class_names未提供）
        if class_names is None:
            class_names = [f"类别{i}" for i in range(cm.shape[0])]
        
        # 自定义颜色映射
        cmap = plt.cm.Blues
        
        # 使用matplotlib自带的函数绘制混淆矩阵，而不是seaborn
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.colorbar()
        
        # 添加坐标轴刻度
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45, fontproperties=self.font_prop)
        plt.yticks(tick_marks, class_names, fontproperties=self.font_prop)
        
        # 添加数值标签
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if normalize:
                    plt.text(j, i, f'{cm[i, j]:.2f}',
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black")
                else:
                    plt.text(j, i, f'{cm[i, j]:d}',
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.title(title, fontproperties=self.font_prop, fontsize=14)
        plt.ylabel('真实标签', fontproperties=self.font_prop, fontsize=12)
        plt.xlabel('预测标签', fontproperties=self.font_prop, fontsize=12)
        
        # 计算评价指标
        accuracy = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        
        # 添加评价指标文本
        plt.figtext(0.5, 0.01, f'准确率: {accuracy:.4f} | Kappa系数: {kappa:.4f} | F1分数: {f1_macro:.4f}', 
                   ha='center', fontsize=11, bbox=dict(facecolor='white', alpha=0.8),
                   fontproperties=self.font_prop)
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_classification_map(self, image, gt_map, pred_map=None,
                                class_names=None, class_colors=None,
                                title="分类结果图", filename="classification_map.png"):
        """
        绘制分类结果图

        参数:
            image: 原始高光谱图像
            gt_map: 真实标签图
            pred_map: 预测标签图
            class_names: 类别名称列表
            class_colors: 类别颜色列表
            title: 图表标题
            filename: 保存的文件名
        """
        # 字体设置
        if not self.clean:
            plt.rcParams['font.family'] = 'sans-serif'
            if platform.system() == 'Windows':
                plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
            else:
                plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])

        # 为数据创建中文标签（如果class_names未提供）
        if class_names is None:
            max_class = np.max(gt_map) + 1 if np.max(pred_map if pred_map is not None else gt_map) < np.max(
                gt_map) + 1 else np.max(pred_map) + 1
            class_names = [f"类别{i}" for i in range(int(max_class))]

        if class_colors is None:
            # 使用指定的16种RGB颜色（0-255范围）
            predefined_colors = [
                (255, 0, 0),  # 红
                (0, 255, 0),  # 绿
                (0, 0, 255),  # 蓝
                (255, 255, 0),  # 黄
                (255, 0, 255),  # 紫红
                (0, 255, 255),  # 青
                (200, 100, 0),  # 橙
                (0, 200, 100),  # 绿松石
                (100, 0, 200),  # 紫
                (200, 0, 100),  # 深粉
                (100, 200, 0),  # 黄绿
                (0, 100, 200),  # 深蓝
                (150, 75, 75),  # 棕红
                (75, 150, 75),  # 绿
                (75, 75, 150),  # 蓝灰
                (255, 100, 100)  # 浅红
            ]
            n_class=np.max(pred_map)
            predefined_colors=predefined_colors[:n_class]

            # 转换为0-1范围的浮点数并添加alpha通道
            class_colors = [(r / 255.0, g / 255.0, b / 255.0, 1.0) for r, g, b in predefined_colors]

            # 确保类别0（背景）为黑色
            class_colors.insert(0, (0.0, 0.0, 0.0, 1.0))  # 黑色背景



        # 创建颜色映射
        cmap = ListedColormap(class_colors)

        if pred_map is not None:
            # 同时显示真实标签和预测标签
            fig = plt.figure(figsize=(14, 6), facecolor='white')

            # 显示真实标签图
            ax1 = plt.subplot(121)
            if not self.clean:
                ax1.set_facecolor('black')

            # 增加边距以显示背景
            height, width = gt_map.shape
            # 添加边框到图像区域使背景可见
            padded_gt_map = gt_map
            im1 = ax1.imshow(padded_gt_map, cmap=cmap)
            if self.clean:
                ax1.set_title("Ground Truth", fontsize=14)
            else:
                ax1.set_title("真实标签", fontproperties=self.font_prop, fontsize=14, color='white')

            # 隐藏坐标轴
            ax1.set_xticks([]); ax1.set_yticks([])

            if self.clean:
                for spine in ax1.spines.values():
                    spine.set_visible(False)
                ax1.axis('off')
            else:
                ax1.axis('off')

            # 显示预测标签图
            ax2 = plt.subplot(122)
            if not self.clean:
                ax2.set_facecolor('black')

            if pred_map is not None:
                padded_pred_map = pred_map
                ax2.imshow(padded_pred_map, cmap=cmap)

            if self.clean:
                ax2.set_title("Prediction", fontsize=14)
            else:
                ax2.set_title("预测标签", fontproperties=self.font_prop, fontsize=14, color='white')

            # 隐藏坐标轴
            ax2.set_xticks([]); ax2.set_yticks([])

            if self.clean:
                for spine in ax2.spines.values():
                    spine.set_visible(False)
                ax2.axis('off')
            else:
                ax2.axis('off')

            # 添加统一的类别图例
            all_handles = []
            all_labels = []
            for i in range(len(class_colors)):
                if i < len(class_colors):
                    label = (f"Class {i}" if self.clean else f"类别{i}")
                    handle = plt.Rectangle((0,0), 1, 1, color=class_colors[i])
                    all_handles.append(handle)
                    all_labels.append(label)

            # 创建图例并放在图形底部
            if len(all_handles) > 15:
                all_handles = all_handles[:15]
                all_labels = all_labels[:15]

            fig.legend(all_handles, all_labels,
                     loc='upper center', bbox_to_anchor=(0.5, 0.05),
                     ncol=5, prop=None if self.clean else self.font_prop, fontsize='small',
                     framealpha=0.0 if self.clean else 0.7, edgecolor='none' if self.clean else 'gray')

        else:
            # 仅显示真实标签
            fig = plt.figure(figsize=(8, 6), facecolor='white')

            ax = plt.gca()
            if not self.clean:
                ax.set_facecolor('black')

            # 增加边距以显示背景
            padded_gt_map = gt_map
            ax.imshow(padded_gt_map, cmap=cmap)

            if self.clean:
                ax.set_title("Ground Truth", fontsize=14)
            else:
                ax.set_title("真实标签", fontproperties=self.font_prop, fontsize=14, color='white')

            # 隐藏坐标轴
            ax.set_xticks([]); ax.set_yticks([])

            if self.clean:
                for spine in ax.spines.values():
                    spine.set_visible(False)

            # 添加类别图例
            all_handles = []
            all_labels = []
            for i in range(len(class_colors)):
                if i < len(class_colors):
                    label = (f"Class {i}" if self.clean else f"类别{i}")
                    handle = plt.Rectangle((0,0), 1, 1, color=class_colors[i])
                    all_handles.append(handle)
                    all_labels.append(label)

            # 创建图例并放在图形底部
            if len(all_handles) > 15:
                all_handles = all_handles[:15]
                all_labels = all_labels[:15]

            fig.legend(all_handles, all_labels,
                     loc='upper center', bbox_to_anchor=(0.5, 0.05),
                     ncol=5, prop=None if self.clean else self.font_prop, fontsize='small',
                     framealpha=0.0 if self.clean else 0.7, edgecolor='none' if self.clean else 'gray')

        if self.clean:
            plt.suptitle(title if isinstance(title, str) else "Classification Map", fontsize=16, color='black')
        else:
            plt.suptitle(title, fontproperties=self.font_prop, fontsize=16, color='black')

        # 调整布局，为底部图例留出空间
        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
    def plot_feature_embedding(self, features, labels, class_names=None, 
                              method='t-SNE', title="特征嵌入可视化", 
                              filename="feature_embedding.png"):
        """
        特征嵌入可视化（t-SNE或UMAP）
        
        参数:
            features: 特征向量
            labels: 对应标签
            class_names: 类别名称列表
            method: 降维方法 't-SNE' 或 'UMAP'
            title: 图表标题
            filename: 保存的文件名
        """
        # 字体设置
        if not self.clean:
            plt.rcParams['font.family'] = 'sans-serif'
            if platform.system() == 'Windows':
                plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
            else:
                plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])
        
        # 为数据创建中文标签（如果class_names未提供）
        if class_names is None:
            unique_labels = np.unique(labels)
            class_names = [f"类别{i}" for i in unique_labels]
        
        if features.shape[0] > 5000:
            # 如果特征太多，随机采样5000个
            idx = np.random.choice(features.shape[0], 5000, replace=False)
            features = features[idx]
            labels = labels[idx]
        
        # 降维
        if method.lower() == 't-sne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            title_prefix = "t-SNE"
        else:
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
            title_prefix = "UMAP"
            
        embedded = reducer.fit_transform(features)
        
        # 绘制降维结果
        plt.figure(figsize=(10, 8))
        
        # 使用自定义颜色映射 - 使用新API获取颜色映射
        try:
            # 新版matplotlib (>=3.5)使用plt.colormaps
            import matplotlib as mpl
            if hasattr(mpl, 'colormaps'):
                cmap = mpl.colormaps['tab20']
            elif hasattr(plt, 'colormaps'):
                cmap = plt.colormaps['tab20']
            else:
                # 旧版兼容
                cmap = plt.cm.tab20
        except (AttributeError, ImportError) as e:
            # 最后的备选方案
            cmap = plt.cm.tab20
        
        # 生成颜色列表
        num_unique_labels = len(np.unique(labels))
        colors = [cmap(i % 20) for i in range(num_unique_labels)]  # tab20最多支持20种颜色
        
        # 为每个类别绘制散点图
        for i, label in enumerate(np.unique(labels)):
            idx = labels == label
            plt.scatter(embedded[idx, 0], embedded[idx, 1], 
                      c=[colors[i]], 
                      label=class_names[i] if i < len(class_names) else f"类别 {label}",
                      s=20, alpha=0.7)
        
        plt.title(f"{title_prefix} {title}" if not self.clean else f"{title_prefix} Feature Embedding", fontproperties=None if self.clean else self.font_prop, fontsize=14)
        plt.xlabel("Dim 1" if self.clean else "维度 1", fontproperties=None if self.clean else self.font_prop, fontsize=12)
        plt.ylabel("Dim 2" if self.clean else "维度 2", fontproperties=None if self.clean else self.font_prop, fontsize=12)
        
        # 添加图例 - 使用更强大的方法设置中文
        # 完全自定义图例，避免使用内置legend方法
        handles, labels = plt.gca().get_legend_handles_labels()
        fig = plt.gcf()
        
        # 创建一个新的图例，并明确设置字体属性
        legend = fig.legend(handles, labels, loc='upper right', 
                           prop=None if self.clean else self.font_prop, 
                           title=(None if self.clean else "类别"), 
                           framealpha=0.0 if self.clean else 0.7,
                           edgecolor='none' if self.clean else 'gray')
        
        # 特别设置图例标题的字体属性
        title_obj = legend.get_title()
        if not self.clean and self.font_prop:
            title_obj.set_fontproperties(self.font_prop)
        
        # 确保图例中的每个文本元素都使用中文字体
        if not self.clean and self.font_prop:
            for text in legend.get_texts():
                text.set_fontproperties(self.font_prop)
            
        # 尝试第二种方式设置图例标题的字体
        plt.setp(legend.get_title(), fontproperties=self.font_prop)
            
        plt.grid(False)
        plt.tight_layout()
        
        # 在保存之前最后一次确认图例字体
        if not self.clean and self.font_prop:
            legend.set_title("类别", prop=self.font_prop)
            
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_mae_reconstruction(self, original_patches, masked_patches, reconstructed_patches, 
                               n_samples=5, title="MAE重建结果对比", 
                               filename="mae_reconstruction.png"):
        """
        可视化MAE重建结果
        
        参数:
            original_patches: 原始图像块
            masked_patches: 掩码图像块
            reconstructed_patches: 重建图像块
            n_samples: 显示的样本数量
            title: 图表标题
            filename: 保存的文件名
        """
        plt.figure(figsize=(15, 3*n_samples))
        
        for i in range(n_samples):
            # 原始图像块
            plt.subplot(n_samples, 3, i*3+1)
            plt.imshow(original_patches[i])
            if i == 0:
                plt.title("原始图像", fontproperties=self.font_prop)
            plt.axis('off')
            
            # 掩码图像块
            plt.subplot(n_samples, 3, i*3+2)
            plt.imshow(masked_patches[i])
            if i == 0:
                plt.title("掩码图像", fontproperties=self.font_prop)
            plt.axis('off')
            
            # 重建图像块
            plt.subplot(n_samples, 3, i*3+3)
            plt.imshow(reconstructed_patches[i])
            if i == 0:
                plt.title("重建图像", fontproperties=self.font_prop)
            plt.axis('off')
            
        plt.suptitle(title, fontproperties=self.font_prop)
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_attention_maps(self, attention_weights, image=None, 
                           title="注意力权重可视化", 
                           filename="attention_maps.png"):
        """
        可视化注意力权重
        
        参数:
            attention_weights: 注意力权重矩阵 [heads, patches, patches]
            image: 原始图像（可选）
            title: 图表标题
            filename: 保存的文件名
        """
        n_heads = attention_weights.shape[0]
        fig_cols = 4
        fig_rows = (n_heads + fig_cols - 1) // fig_cols
        
        plt.figure(figsize=(16, 4*fig_rows))
        
        for h in range(n_heads):
            plt.subplot(fig_rows, fig_cols, h+1)
            plt.imshow(attention_weights[h], cmap='viridis')
            plt.title(f"头 #{h+1}", fontproperties=self.font_prop)
            plt.colorbar(fraction=0.046, pad=0.04)
            
        plt.suptitle(title, fontproperties=self.font_prop)
        plt.tight_layout()
        plt.subplots_adjust(top=0.95)
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_comparison_experiments(self, results_dict, metric='Accuracy', 
                                  title="不同方法性能对比", 
                                  filename="methods_comparison.png"):
        """
        对比不同方法的实验结果
        
        参数:
            results_dict: 包含不同方法及其结果的字典 {方法名: 性能值列表}
            metric: 评价指标名称
            title: 图表标题
            filename: 保存的文件名
        """
        plt.figure(figsize=(12, 8))
        
        # 准备数据
        methods = list(results_dict.keys())
        
        # 计算均值和标准差
        means = [np.mean(results_dict[m]) for m in methods]
        stds = [np.std(results_dict[m]) for m in methods]
        
        # 绘制柱状图
        bars = plt.bar(methods, means, yerr=stds, capsize=10, 
                      color='skyblue', edgecolor='black', alpha=0.7)
        
        # 在柱状图上标注数值
        for bar, mean in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2., mean + 0.01,
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontproperties=self.font_prop)
        
        plt.ylabel(metric, fontproperties=self.font_prop)
        plt.title(title, fontproperties=self.font_prop)
        plt.ylim(0, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def visualize_spectral_signatures(self, image, gt_map, class_names=None,
                                    title="光谱特征分析", 
                                    filename="spectral_signatures.png"):
        """
        可视化各类别的光谱特征
        
        参数:
            image: 高光谱图像 [H, W, C]
            gt_map: 真实标签图
            class_names: 类别名称列表
            title: 图表标题
            filename: 保存的文件名
        """
        # 获取类别数量
        n_classes = len(np.unique(gt_map)) - 1 if 0 in np.unique(gt_map) else len(np.unique(gt_map))
        
        # 提取每个类别的平均光谱
        spectral_signatures = []
        for c in range(1, n_classes + 1):  # 假设0是背景
            mask = gt_map == c
            if np.sum(mask) > 0:
                mean_spectrum = np.mean(image[mask], axis=0)
                spectral_signatures.append(mean_spectrum)
        
        # 绘制光谱曲线
        plt.figure(figsize=(12, 8))
        
        bands = range(image.shape[-1])
        for i, sig in enumerate(spectral_signatures):
            plt.plot(bands, sig, linewidth=2, label=class_names[i] if class_names else f"类别 {i+1}")
            
        plt.xlabel("波段索引", fontproperties=self.font_prop)
        plt.ylabel("反射率", fontproperties=self.font_prop)
        plt.title(title, fontproperties=self.font_prop)
        plt.legend(loc='best', prop=self.font_prop)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_learning_curve(self, train_sizes, train_scores, val_scores,
                           title="学习曲线", filename="learning_curve.png"):
        """
        绘制学习曲线，展示模型随训练样本数量变化的性能
        
        参数:
            train_sizes: 训练样本数量列表
            train_scores: 对应的训练集分数列表
            val_scores: 对应的验证集分数列表
            title: 图表标题
            filename: 保存的文件名
        """
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color="r")
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color="g")
        
        plt.plot(train_sizes, train_mean, 'o-', color="r", label="训练分数")
        plt.plot(train_sizes, val_mean, 'o-', color="g", label="验证分数")
        
        plt.xlabel("训练样本数", fontproperties=self.font_prop)
        plt.ylabel("准确率", fontproperties=self.font_prop)
        plt.title(title, fontproperties=self.font_prop)
        plt.legend(loc="best", prop=self.font_prop)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        
    def visualize_training_patches(self, patches, labels=None, class_names=None,
                                 rows=4, cols=8, title="训练数据可视化",
                                 filename="training_patches.png"):
        """
        可视化训练数据的图像块
        
        参数:
            patches: 图像块数组 [N, C, H, W] 或 [N, H, W, C]
            labels: 对应的标签
            class_names: 类别名称列表
            rows: 行数
            cols: 列数
            title: 图表标题
            filename: 保存的文件名
        """
        n_samples = min(rows * cols, len(patches))
        plt.figure(figsize=(2*cols, 2*rows))
        
        # 确保patches维度适合显示
        if patches.ndim == 4:
            if patches.shape[1] <= 3:  # 可能是[N, C, H, W]格式
                patches_to_show = np.transpose(patches[:n_samples], (0, 2, 3, 1))
            else:  # 可能是[N, H, W, C]格式
                patches_to_show = patches[:n_samples]
        else:
            patches_to_show = patches[:n_samples]
            
        # 如果是多光谱图像，选择3个通道显示
        if patches_to_show.shape[-1] > 3:
            # 选择第一个、中间一个和最后一个通道作为RGB显示
            mid_channel = patches_to_show.shape[-1] // 2
            last_channel = patches_to_show.shape[-1] - 1
            rgb_patches = patches_to_show[:, :, :, [0, mid_channel, last_channel]]
            
            # 归一化每个通道以便显示
            for i in range(n_samples):
                for c in range(3):
                    if rgb_patches[i, :, :, c].max() > 0:
                        rgb_patches[i, :, :, c] = rgb_patches[i, :, :, c] / rgb_patches[i, :, :, c].max()
            
            patches_to_show = rgb_patches
        
        for i in range(n_samples):
            plt.subplot(rows, cols, i+1)
            plt.imshow(patches_to_show[i])
            
            if labels is not None:
                title_text = class_names[labels[i]] if class_names else f"类别 {labels[i]}"
                plt.title(title_text, fontproperties=self.font_prop, fontsize=8)
                
            plt.axis('off')
            
        plt.suptitle(title, fontproperties=self.font_prop)
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_tsne_classification(self, features, true_labels, pred_labels=None, class_names=None,
                                title="t-SNE分类效果可视化", filename="tsne_classification.png",
                                show_boundary=False, perplexity=30):
        """
        在t-SNE降维空间中可视化样本点的分类效果，展示真实标签和预测标签的对比
        
        参数:
            features: 特征向量数组 [n_samples, n_features]
            true_labels: 真实标签数组 [n_samples]
            pred_labels: 预测标签数组 [n_samples]，如果为None则只展示真实标签
            class_names: 类别名称列表
            title: 图表标题
            filename: 保存的文件名
            show_boundary: 是否显示决策边界（仅当预测标签提供时有效）
            perplexity: t-SNE的perplexity参数
        """
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        import numpy as np
        
        # 字体设置
        if not self.clean:
            plt.rcParams['font.family'] = 'sans-serif'
            if platform.system() == 'Windows':
                plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
            else:
                plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])
        
        # 获取类别数量和类别名称
        unique_labels = np.unique(true_labels)
        n_classes = len(unique_labels)
        
        if class_names is None:
            class_names = [f"类别{i}" for i in unique_labels]
        
        # 使用t-SNE进行降维（标准化 + PCA 预处理，使簇更紧凑）
        print("正在使用t-SNE进行降维...")
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA as _PCA
        from inspect import signature as _sig
        _feat = features.astype(np.float32)
        _feat = StandardScaler().fit_transform(_feat)
        if _feat.shape[1] > 50:
            _feat = _PCA(n_components=50, random_state=42).fit_transform(_feat)
        _perp = max(5, min(int(perplexity), max(5, _feat.shape[0] // 3)))
        # 兼容不同版本的 sklearn TSNE 参数
        _tsne_kwargs = dict(n_components=2, perplexity=_perp, init='pca', random_state=42, early_exaggeration=12.0)
        # learning_rate: 为兼容旧版，统一用数值
        _tsne_kwargs['learning_rate'] = 200.0
        _sig_params = set(_sig(TSNE.__init__).parameters.keys())
        if 'n_iter' in _sig_params:
            _tsne_kwargs['n_iter'] = 2000
        elif 'max_iter' in _sig_params:
            _tsne_kwargs['max_iter'] = 2000

        tsne = TSNE(**_tsne_kwargs)
        embedded_features = tsne.fit_transform(_feat)
        
        # 创建图形
        if pred_labels is not None:
            # 如果有预测标签，创建对比图，参考linear_main.py设置画布大小
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        else:
            # 如果没有预测标签，只创建单图
            fig, ax1 = plt.subplots(figsize=(5, 5))
        
        # 生成颜色映射
        try:
            # 新版matplotlib使用colormaps
            import matplotlib as mpl
            if hasattr(mpl, 'colormaps'):
                cmap = mpl.colormaps['tab20']
                colors = [cmap(i % 20) for i in range(n_classes)]
            elif hasattr(plt, 'colormaps'):
                cmap = plt.colormaps['tab20']
                colors = [cmap(i % 20) for i in range(n_classes)]
            else:
                # 直接使用tab20
                cmap = plt.cm.tab20
                colors = [cmap(i % 20) for i in range(n_classes)]
        except (AttributeError, ImportError):
            # 手动颜色列表
            from matplotlib.colors import to_rgba
            base_colors = ['red', 'green', 'blue', 'yellow', 'purple', 'cyan', 'magenta', 'orange',
                         'brown', 'pink', 'gray', 'olive', 'navy', 'teal', 'lime', 'coral', 'gold', 'violet']
            colors = [to_rgba(base_colors[i % len(base_colors)]) for i in range(n_classes)]
        
        # 绘制真实标签分布
        for i, label in enumerate(unique_labels):
            idx = true_labels == label
            ax1.scatter(embedded_features[idx, 0], embedded_features[idx, 1],
                      c=[colors[i]], alpha=0.7, s=15,
                      label=class_names[i] if i < len(class_names) else f"类别{label}")
        
        ax1.set_title("t-SNE 真实标签分布", fontproperties=self.font_prop, fontsize=14)
        ax1.set_xlabel("维度 1", fontproperties=self.font_prop, fontsize=12)
        ax1.set_ylabel("维度 2", fontproperties=self.font_prop, fontsize=12)
        ax1.grid(False)  # 移除网格线
        
        # 将图例放在单独的子图中，避免遮挡数据
        if pred_labels is not None:
            # 如果是双图模式，不显示左侧图例，右侧统一显示所有类别
            # 取消左侧图例
            ax1.get_legend().remove() if ax1.get_legend() else None
        else:
            # 单图模式时，创建共享图例并放在图表下方
            handles, labels = ax1.get_legend_handles_labels()
            # 限制图例项目数量，避免图例过大
            if len(handles) > 15:
                # 只保留前15个类别
                handles = handles[:15]
                labels = labels[:15]
            legend = ax1.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.15),
                             ncol=5, prop=self.font_prop, title="类别", 
                             framealpha=0.7, edgecolor='gray', fontsize='x-small')
            # 设置图例标题字体
            legend.get_title().set_fontproperties(self.font_prop)
        
        # 如果有预测标签，绘制预测标签分布
        if pred_labels is not None:
            # 绘制预测标签分布
            for i, label in enumerate(unique_labels):
                idx = pred_labels == label
                ax2.scatter(embedded_features[idx, 0], embedded_features[idx, 1],
                          c=[colors[i]], alpha=0.7, s=15,
                          label=class_names[i] if i < len(class_names) else f"类别{label}")
            
            # 不再标记错分类样本点
            
            ax2.set_title("t-SNE 预测标签分布", fontproperties=self.font_prop, fontsize=14)
            ax2.set_xlabel("维度 1", fontproperties=self.font_prop, fontsize=12)
            ax2.set_ylabel("维度 2", fontproperties=self.font_prop, fontsize=12)
            ax2.grid(False)  # 移除网格线
            
            # 创建一个统一的图例，放在底部，覆盖两个子图
            all_handles, all_labels = [], []
            
            # 收集所有子图的图例元素
            for ax in [ax1, ax2]:
                h, l = ax.get_legend_handles_labels()
                for handle, label in zip(h, l):
                    if label not in all_labels:
                        all_handles.append(handle)
                        all_labels.append(label)
            
            # 限制图例项目数量，避免图例过大
            if len(all_handles) > 15:
                all_handles = all_handles[:15]
                all_labels = all_labels[:15]
                
            # 删除每个子图的图例
            if ax2.get_legend():
                ax2.get_legend().remove()
                
            # 在图形级别创建一个共享图例
            legend = fig.legend(all_handles, all_labels, 
                             loc='upper center', bbox_to_anchor=(0.5, 0),
                             ncol=5, prop=self.font_prop, title="类别", 
                             framealpha=0.7, edgecolor='gray', fontsize='x-small')
            
            # 设置图例标题字体
            legend.get_title().set_fontproperties(self.font_prop)
            
            # 如果需要显示决策边界
            if show_boundary and len(unique_labels) <= 10:  # 类别太多时边界可能混乱
                try:
                    # 创建网格点
                    x_min, x_max = embedded_features[:, 0].min() - 1, embedded_features[:, 0].max() + 1
                    y_min, y_max = embedded_features[:, 1].min() - 1, embedded_features[:, 1].max() + 1
                    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                                       np.arange(y_min, y_max, 0.1))
                    
                    # 训练简单模型来近似决策边界
                    from sklearn.neighbors import KNeighborsClassifier
                    grid_model = KNeighborsClassifier(n_neighbors=5)
                    grid_model.fit(embedded_features, pred_labels)
                    
                    # 预测网格点
                    Z = grid_model.predict(np.c_[xx.ravel(), yy.ravel()])
                    Z = Z.reshape(xx.shape)
                    
                    # 绘制决策边界
                    ax2.contourf(xx, yy, Z, alpha=0.2, cmap=ListedColormap(colors[:len(unique_labels)]))
                    ax2.contour(xx, yy, Z, colors='k', linewidths=0.5, alpha=0.5)
                except Exception as e:
                    print(f"决策边界绘制失败: {e}")
        
        if not self.clean:
            plt.suptitle(title, fontproperties=self.font_prop, fontsize=16, color='black')
        
        # 隐藏坐标轴和边框，去除网格
        for ax in (ax1,) if pred_labels is None else (ax1, ax2):
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(False)
            ax.axis('off')
        
        # 调整布局
        if pred_labels is not None:
            plt.tight_layout(rect=[0, 0.02, 1, 0.98])
        else:
            plt.tight_layout(rect=[0, 0.02, 1, 0.98])
            
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"t-SNE分类效果可视化已保存至: {os.path.join(self.save_path, filename)}")

    def plot_feature_importance(self, feature_names, importances, title="特征重要性分析", 
                               filename="feature_importance.png", top_n=20):
        """
        可视化特征重要性
        
        参数:
            feature_names: 特征名称列表
            importances: 特征重要性数值列表
            title: 图表标题
            filename: 保存的文件名
            top_n: 显示前N个最重要的特征
        """
        # 字体设置
        if not self.clean:
            plt.rcParams['font.family'] = 'sans-serif'
            if platform.system() == 'Windows':
                plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun'] + plt.rcParams.get('font.sans-serif', [])
            else:
                plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC'] + plt.rcParams.get('font.sans-serif', [])
        
        # 创建特征重要性排序
        indices = np.argsort(importances)[::-1]
        
        # 如果特征太多，只取前top_n个
        if len(feature_names) > top_n:
            indices = indices[:top_n]
        
        plt.figure(figsize=(12, 8))
        
        # 创建水平条形图
        y_pos = np.arange(len(indices))
        plt.barh(y_pos, [importances[i] for i in indices], align='center', color='skyblue', edgecolor='navy', alpha=0.7)
        
        # 设置y轴标签
        plt.yticks(y_pos, [feature_names[i] if i < len(feature_names) else f"特征{i}" for i in indices], 
                  fontproperties=self.font_prop)
        
        plt.xlabel('重要性', fontproperties=self.font_prop, fontsize=12)
        plt.title(title, fontproperties=self.font_prop, fontsize=14)
        plt.grid(axis='x', linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.save_path, filename), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征重要性可视化已保存至: {os.path.join(self.save_path, filename)}") 