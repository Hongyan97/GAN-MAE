import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils import data
from tqdm import tqdm
import argparse
import datetime
import warnings
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from visualization import Visualizer
from dataset import get_dataset, HyperX
from utils import sample_gt, compute_imf_weights, metrics, logger, RandomMaskingGenerator
from vit_copy import ViT, ViT_Encoder, pretrain_MAE_VC

# 忽略警告
warnings.filterwarnings("ignore")

def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description="MAE-VC 高光谱图像分类训练")
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='IndianPines',
                        help="选择训练数据集 (PaviaU, Houston, IndianPines, Salinas)")
    parser.add_argument('--folder', type=str, default='./dataset/',
                        help="数据集存储文件夹")
    parser.add_argument('--load_data', type=str, default='0.10',
                        help="加载训练数据的比例")
    parser.add_argument('--patch_size', type=int, default=15,
                        help="图像块大小")
    
    # 训练参数
    parser.add_argument('--epoch', type=int, default=100,
                        help="训练轮数")
    parser.add_argument('--batch_size', type=int, default=64,
                        help="批处理大小")
    parser.add_argument('--lr', type=float, default=1e-3,
                        help="学习率")
    parser.add_argument('--mask_ratio', type=float, default=0.75,
                        help="MAE掩码比例")
    parser.add_argument('--class_balancing', action='store_true', 
                        help="是否使用类别平衡")
    parser.add_argument('--cuda', type=int, default=0,
                        help="CUDA设备选择")
    
    # 可视化参数
    parser.add_argument('--vis_dir', type=str, default='./visualization_results',
                        help="可视化结果保存目录")
    parser.add_argument('--save_freq', type=int, default=10,
                        help="可视化结果保存频率(轮次)")
    
    # 模型保存参数
    parser.add_argument('--model_dir', type=str, default='./checkpoints/MAE_VC',
                        help="模型保存目录")
    
    return parser.parse_args()

def get_device(logger, cuda_id):
    """
    设置计算设备
    """
    if cuda_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{cuda_id}")
        logger.info(f"使用GPU：{torch.cuda.get_device_name(cuda_id)}")
    else:
        device = torch.device("cpu")
        logger.info("使用CPU")
    return device

def train_mae_vc(args):
    """
    MAE-VC预训练函数
    """
    # 设置日志
    file_date = datetime.datetime.now().strftime('%Y-%m-%d')
    log_date = datetime.datetime.now().strftime('%Y-%m-%d:%H:%M')
    log_file = f'./logs/logs-{file_date}{args.dataset}.txt'
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logger_obj = logger(log_file)
    logger_obj.info("---------------------------------------------------------------------")
    logger_obj.info("-----------------------------Next run log----------------------------")
    logger_obj.info(f"---------------------------{log_date}--------------------------")
    logger_obj.info("---------------------------------------------------------------------")
    
    # 设置设备
    device = get_device(logger_obj, args.cuda)
    
    # 创建可视化器
    vis_path = os.path.join(args.vis_dir, args.dataset, f'mask{args.mask_ratio}_lr{args.lr}')
    visualizer = Visualizer(save_path=vis_path)
    
    # 加载数据集
    img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(logger_obj, args.dataset, args.folder)
    N_BANDS = img.shape[-1]
    N_CLASSES = len(LABEL_VALUES)
    
    # 准备训练和测试数据
    train_gt_file = os.path.join(args.folder, args.dataset, args.load_data, 'train_gt.npy')
    test_gt_file = os.path.join(args.folder, args.dataset, args.load_data, 'test_gt.npy')
    
    if os.path.exists(train_gt_file) and os.path.exists(test_gt_file):
        train_gt = np.load(train_gt_file, 'r')
        test_gt = np.load(test_gt_file, 'r')
        logger_obj.info(f"加载训练集成功！路径: {train_gt_file}")
        logger_obj.info(f"加载测试集成功！路径: {test_gt_file}")
    else:
        # 创建数据集目录
        os.makedirs(os.path.dirname(train_gt_file), exist_ok=True)
        
        # 划分训练集和测试集
        train_gt, test_gt = sample_gt(gt, float(args.load_data), mode='random')
        np.save(train_gt_file, train_gt)
        np.save(test_gt_file, test_gt)
        logger_obj.info(f"保存训练集成功！路径: {train_gt_file}")
        logger_obj.info(f"保存测试集成功！路径: {test_gt_file}")
    
    # 打印数据集信息
    logger_obj.info(f"训练样本数量：{np.count_nonzero(train_gt)}，总样本数量：{np.count_nonzero(gt)}")
    logger_obj.info(f"测试样本数量：{np.count_nonzero(test_gt)}，总样本数量：{np.count_nonzero(gt)}")
    
    # 准备DataLoader所需参数
    hyperparams = {
        'n_classes': N_CLASSES,
        'n_bands': N_BANDS,
        'ignored_labels': IGNORED_LABELS,
        'device': device,
        'patch_size': args.patch_size,
        'batch_size': args.batch_size,
        'validation_percentage': 0.1
    }
    
    # 类别平衡
    if args.class_balancing:
        weights = compute_imf_weights(train_gt, N_CLASSES, IGNORED_LABELS)
        hyperparams['weights'] = torch.from_numpy(weights).float().to(device)
    
    # 创建数据集和数据加载器
    train_dataset = HyperX(img, train_gt, **hyperparams)
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=hyperparams['batch_size'],
                                   shuffle=True,
                                   drop_last=True)
    logger_obj.info(f"训练数据加载器：{len(train_loader)}批次")
    
    # 创建验证集（使用10%的训练数据）
    val_gt, _ = sample_gt(train_gt, hyperparams['validation_percentage'], mode='random')
    val_dataset = HyperX(img, val_gt, **hyperparams)
    val_loader = data.DataLoader(val_dataset,
                                batch_size=hyperparams['batch_size'],
                                drop_last=True)
    logger_obj.info(f"验证数据加载器：{len(val_loader)}批次")
    
    # 记录训练参数
    logger_obj.info('----------训练参数----------')
    for k, v in hyperparams.items():
        logger_obj.info(f"{k}: {v}")
    
    # 创建MAE-VC模型
    logger_obj.info('---------- MAE-VC模型训练开始 ---------')
    model = pretrain_MAE_VC(
        image_size=args.patch_size,
        patch_size=3,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=64,
        channels=N_BANDS,
        dropout=0.1,
        emb_dropout=0.1,
        mask_ratio=args.mask_ratio
    ).to(device)
    
    # 创建优化器
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=0.0005)
    
    # 损失函数
    criterion = torch.nn.MSELoss()
    
    # 训练循环
    losses = []
    for epoch in tqdm(range(1, args.epoch+1), desc='训练中'):
        epoch_loss = 0.0
        model.train()
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            B = data.shape[0]
            
            optimizer.zero_grad()
            
            # 为每个样本生成掩码
            bool_masked_pos_t1 = torch.zeros(B, 25, device=device)
            bool_masked_pos_t2 = torch.zeros(B, 25, device=device)
            
            masked_positional_generator = RandomMaskingGenerator(25, args.mask_ratio)
            
            for b in range(B):
                bool_masked_pos_t1[b, :] = torch.from_numpy(masked_positional_generator())
                bool_masked_pos_t2[b, :] = torch.from_numpy(masked_positional_generator())
            
            bool_masked_pos_t1 = bool_masked_pos_t1 > 0
            bool_masked_pos_t2 = bool_masked_pos_t2 > 0
            
            # 前向传播
            pred, contrastive_loss, L = model(data, bool_masked_pos_t1, bool_masked_pos_t2)
            
            # 重塑目标数据以计算损失
            target = torch.nn.functional.unfold(
                data, kernel_size=3, stride=3
            ).transpose(1, 2)  # [B, 25, 3*3*C]
            
            labels = target[bool_masked_pos_t1].reshape(B, -1, 3*3*N_BANDS)
            
            # 计算总损失
            loss = criterion(pred, labels) + contrastive_loss + L
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 更新模型的移动平均
            model.update_moving_average()
            
            epoch_loss += loss.item()
        
        # 计算平均损失
        epoch_loss /= len(train_loader)
        losses.append(epoch_loss)
        
        # 输出训练信息
        tqdm.write(f"轮次 [{epoch}/{args.epoch}]    平均损失: {epoch_loss:.6f}")
        logger_obj.debug(f"轮次 [{epoch}/{args.epoch}]    平均损失: {epoch_loss:.6f}")
        
        # 可视化训练损失曲线
        if epoch % args.save_freq == 0 or epoch == args.epoch:
            visualizer.plot_training_history(
                losses=losses,
                title=f"{args.dataset} MAE-VC训练损失曲线 (掩码率={args.mask_ratio})",
                filename=f"training_loss_epoch{epoch}.png"
            )
            
            # 获取部分训练数据进行重建可视化
            if len(train_loader) > 0:
                with torch.no_grad():
                    # 获取一批数据
                    data_sample, _ = next(iter(train_loader))
                    data_sample = data_sample.to(device)
                    
                    # 生成掩码
                    bool_masked_pos = torch.zeros(args.batch_size, 25, device=device)
                    for b in range(args.batch_size):
                        bool_masked_pos[b, :] = torch.from_numpy(masked_positional_generator())
                    bool_masked_pos = bool_masked_pos > 0
                    
                    # 使用模型生成重建图像
                    reconstructed, _, _ = model(data_sample, bool_masked_pos, bool_masked_pos)
                    
                    # 准备可视化数据
                    # 选择前5个样本
                    n_vis = min(5, args.batch_size)
                    
                    # 选择3个通道作为RGB显示
                    # 选择第一个、中间一个和最后一个通道
                    vis_channels = [0, N_BANDS//2, N_BANDS-1]
                    
                    # 原始图像
                    originals = []
                    masked_imgs = []
                    recons = []
                    
                    for i in range(n_vis):
                        # 原始图像 - 选择3个通道并归一化
                        orig = data_sample[i].cpu().numpy().transpose(1, 2, 0)[:, :, vis_channels]
                        # 归一化每个通道
                        for c in range(3):
                            if orig[:, :, c].max() > 0:
                                orig[:, :, c] = orig[:, :, c] / orig[:, :, c].max()
                        originals.append(orig)
                        
                        # 创建掩码图像（将被掩码的区域设为0）
                        masked = orig.copy()
                        patch_size = 3
                        n_patches_per_row = args.patch_size // patch_size
                        
                        for idx in range(25):
                            if bool_masked_pos[i, idx]:
                                row = idx // n_patches_per_row
                                col = idx % n_patches_per_row
                                masked[row*patch_size:(row+1)*patch_size, 
                                      col*patch_size:(col+1)*patch_size, :] = 0
                        
                        masked_imgs.append(masked)
                        
                        # 重建图像 - 使用模型的输出重新组合图像
                        recon = orig.copy()
                        for idx in range(25):
                            if bool_masked_pos[i, idx]:
                                row = idx // n_patches_per_row
                                col = idx % n_patches_per_row
                                
                                # 从重建输出中获取对应的patch
                                patch_idx = torch.where(bool_masked_pos[i])[0]
                                patch_pos = (patch_idx == idx).nonzero()
                                
                                if len(patch_pos) > 0:
                                    patch_data = reconstructed[i, patch_pos[0], 
                                                            :].cpu().numpy().reshape(patch_size, patch_size, N_BANDS)
                                    
                                    # 只保留三个通道
                                    patch_vis = patch_data[:, :, vis_channels]
                                    # 归一化
                                    for c in range(3):
                                        if patch_vis[:, :, c].max() > 0:
                                            patch_vis[:, :, c] = patch_vis[:, :, c] / patch_vis[:, :, c].max()
                                    
                                    recon[row*patch_size:(row+1)*patch_size, 
                                         col*patch_size:(col+1)*patch_size, :] = patch_vis
                        
                        recons.append(recon)
                    
                    # 可视化重建结果
                    visualizer.plot_mae_reconstruction(
                        original_patches=originals,
                        masked_patches=masked_imgs,
                        reconstructed_patches=recons,
                        n_samples=n_vis,
                        title=f"{args.dataset} MAE重建结果 (轮次 {epoch})",
                        filename=f"mae_reconstruction_epoch{epoch}.png"
                    )
        
        # 保存模型
        if epoch % args.save_freq == 0 or epoch == args.epoch:
            # 创建保存目录
            os.makedirs(args.model_dir, exist_ok=True)
            model_path = os.path.join(
                args.model_dir, 
                f'{args.dataset}_{args.load_data}_mask{args.mask_ratio}_lr{args.lr}_epoch{epoch}.pth'
            )
            # 保存编码器部分
            torch.save(model.online_encoder.state_dict(), model_path)
            logger_obj.info(f'模型保存到：{model_path}')
    
    logger_obj.info('MAE-VC预训练模型训练完成！')
    
    # 保存最终模型
    final_model_path = os.path.join(
        args.model_dir, 
        f'{args.dataset}_{args.load_data}_mask{args.mask_ratio}_lr{args.lr}_final.pth'
    )
    torch.save(model.online_encoder.state_dict(), final_model_path)
    logger_obj.info(f'最终模型保存到：{final_model_path}')
    
    return model, final_model_path

def linear_probe(encoder_path, args):
    """
    使用线性探针评估预训练模型
    """
    # 设置日志
    file_date = datetime.datetime.now().strftime('%Y-%m-%d')
    log_date = datetime.datetime.now().strftime('%Y-%m-%d:%H:%M')
    log_file = f'./logs/linear_probe-{file_date}{args.dataset}.txt'
    
    logger_obj = logger(log_file)
    logger_obj.info("---------------------------------------------------------------------")
    logger_obj.info("---------------------------线性探针评估----------------------------")
    logger_obj.info(f"---------------------------{log_date}--------------------------")
    logger_obj.info("---------------------------------------------------------------------")
    
    # 设置设备
    device = get_device(logger_obj, args.cuda)
    
    # 创建可视化器
    vis_path = os.path.join(args.vis_dir, args.dataset, f'linear_probe_lr{args.lr}')
    visualizer = Visualizer(save_path=vis_path)
    
    # 加载数据集
    img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(logger_obj, args.dataset, args.folder)
    N_BANDS = img.shape[-1]
    N_CLASSES = len(LABEL_VALUES)
    
    # 准备训练和测试数据
    train_gt_file = os.path.join(args.folder, args.dataset, args.load_data, 'train_gt.npy')
    test_gt_file = os.path.join(args.folder, args.dataset, args.load_data, 'test_gt.npy')
    
    if os.path.exists(train_gt_file) and os.path.exists(test_gt_file):
        train_gt = np.load(train_gt_file, 'r')
        test_gt = np.load(test_gt_file, 'r')
    else:
        logger_obj.error(f"找不到训练集或测试集文件，请先运行预训练或手动创建划分")
        return
    
    # 准备DataLoader所需参数
    hyperparams = {
        'n_classes': N_CLASSES,
        'n_bands': N_BANDS,
        'ignored_labels': IGNORED_LABELS,
        'device': device,
        'patch_size': args.patch_size,
        'batch_size': args.batch_size
    }
    
    # 类别平衡
    if args.class_balancing:
        weights = compute_imf_weights(train_gt, N_CLASSES, IGNORED_LABELS)
        hyperparams['weights'] = torch.from_numpy(weights).float().to(device)
    
    # 创建数据集和数据加载器
    train_dataset = HyperX(img, train_gt, **hyperparams)
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=hyperparams['batch_size'],
                                   shuffle=True)
    
    test_dataset = HyperX(img, test_gt, **hyperparams)
    test_loader = data.DataLoader(test_dataset,
                                  batch_size=hyperparams['batch_size'])
    
    # 加载预训练编码器
    encoder = ViT_Encoder(
        image_size=args.patch_size,
        patch_size=3,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=64,
        channels=N_BANDS,
        dropout=0.1,
        emb_dropout=0.1
    ).to(device)
    
    encoder.load_state_dict(torch.load(encoder_path))
    encoder.eval()  # 设置为评估模式
    
    # 创建线性分类头
    classifier = nn.Linear(1024, N_CLASSES).to(device)
    
    # 创建优化器（只优化分类头）
    optimizer = optim.Adam(classifier.parameters(), lr=args.lr)
    
    # 损失函数
    criterion = nn.CrossEntropyLoss(weight=hyperparams.get('weights'))
    
    # 记录训练过程
    train_losses = []
    train_accs = []
    val_accs = []
    
    # 训练循环
    for epoch in tqdm(range(1, args.epoch+1), desc='线性探针训练中'):
        # 训练阶段
        classifier.train()
        epoch_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 冻结编码器，只计算前向传播
            with torch.no_grad():
                # 使用编码器提取特征
                features = encoder.forward_features(data)  # [B, N_patches, dim]
                features = torch.mean(features, dim=1)  # 池化：[B, dim]
            
            # 线性分类头
            logits = classifier(features)
            
            # 计算损失
            loss = criterion(logits, target)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # 收集预测和标签用于计算准确率
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = target.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
        
        # 计算训练指标
        train_acc = accuracy_score(all_labels, all_preds)
        avg_loss = epoch_loss / len(train_loader)
        
        train_losses.append(avg_loss)
        train_accs.append(train_acc)
        
        # 验证阶段
        classifier.eval()
        test_preds = []
        test_labels = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                # 提取特征
                features = encoder.forward_features(data)
                features = torch.mean(features, dim=1)
                
                # 分类
                logits = classifier(features)
                
                # 收集预测和标签
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                labels = target.cpu().numpy()
                test_preds.extend(preds)
                test_labels.extend(labels)
        
        # 计算验证准确率
        val_acc = accuracy_score(test_labels, test_preds)
        val_accs.append(val_acc)
        
        # 输出训练信息
        tqdm.write(f"轮次 [{epoch}/{args.epoch}] 训练损失: {avg_loss:.4f} 训练准确率: {train_acc:.4f} 测试准确率: {val_acc:.4f}")
        logger_obj.info(f"轮次 [{epoch}/{args.epoch}] 训练损失: {avg_loss:.4f} 训练准确率: {train_acc:.4f} 测试准确率: {val_acc:.4f}")
        
        # 可视化训练过程
        if epoch % args.save_freq == 0 or epoch == args.epoch:
            visualizer.plot_training_history(
                losses=train_losses,
                accuracies=train_accs,
                val_accuracies=val_accs,
                title=f"{args.dataset} 线性探针训练曲线",
                filename=f"linear_probe_history_epoch{epoch}.png"
            )
        
        # 在最后一个轮次，生成混淆矩阵和分类图
        if epoch == args.epoch:
            # 混淆矩阵
            visualizer.plot_confusion_matrix(
                y_true=test_labels,
                y_pred=test_preds,
                class_names=LABEL_VALUES,
                title=f"{args.dataset} 线性探针分类混淆矩阵",
                filename="confusion_matrix.png"
            )
            
            # 生成整个图像的预测图
            full_predictions = np.zeros_like(gt)
            classifier.eval()
            
            # 以滑动窗口方式处理图像
            patch_size = args.patch_size
            for i in tqdm(range(0, img.shape[0] - patch_size + 1, 1), desc='生成分类图'):
                for j in range(0, img.shape[1] - patch_size + 1, 1):
                    patch = img[i:i+patch_size, j:j+patch_size, :]
                    # 添加批次维度和通道维度
                    patch = torch.from_numpy(patch).unsqueeze(0).permute(0, 3, 1, 2).float().to(device)
                    
                    with torch.no_grad():
                        features = encoder.forward_features(patch)
                        features = torch.mean(features, dim=1)
                        logits = classifier(features)
                        pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
                    
                    # 将预测结果分配给中心像素
                    center_i, center_j = i + patch_size // 2, j + patch_size // 2
                    if gt[center_i, center_j] > 0:  # 只预测有标签的像素
                        full_predictions[center_i, center_j] = pred + 1  # 假设类别从1开始
            
            # 可视化分类图
            visualizer.plot_classification_map(
                image=img,
                gt_map=gt,
                pred_map=full_predictions,
                class_names=LABEL_VALUES,
                title=f"{args.dataset} 分类结果图",
                filename="classification_map.png"
            )
    
    logger_obj.info(f"线性探针最终测试准确率: {val_accs[-1]:.4f}")
    return val_accs[-1]

def main():
    args = parse_args()
    
    # 创建必要的目录
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.vis_dir, exist_ok=True)
    
    # 预训练MAE-VC模型
    model, model_path = train_mae_vc(args)
    
    # 使用线性探针评估模型
    accuracy = linear_probe(model_path, args)
    
    print(f"\n训练和评估完成！最终分类准确率: {accuracy:.4f}")
    print(f"可视化结果保存在: {args.vis_dir}")
    print(f"模型保存在: {model_path}")

if __name__ == "__main__":
    main() 