## Citation & Related Manuscript

This code is **directly associated** with the manuscript currently under review at *The Visual Computer*.

If you use this code in your research, please kindly cite the corresponding paper:

**Adversarial Masked Autoencoder with Variational Contrastive Learning for Few-Shot Hyperspectral Image Classification**

We sincerely appreciate your support!


python main.py --dataset 数据集名字  --patch_size 输入数据空间大小 --lr 学习率 --epoch 训练轮次 --run 重复进行多次实验，作用是取平均值 --load_data 加载数据比例共有（0.01，0.03，0.05，0.10，0.15）种  --class_balancing 类别平衡设置，无需更改

运行svm分类器
python svm_main.py --dataset IndianPines  --patch_size 15  --epoch 100 --batch_size 32 --load_data 0.10

########运行线性分类器######：
IndianPines:
python linear_main.py --dataset IndianPines  --patch_size 15  --epoch 100 --batch_size 32 --load_data 0.10

PaviaU:
python linear_main.py --dataset PaviaU  --patch_size 15  --epoch 100 --batch_size 32 --load_data 0.10

Salinas:
python linear_main.py --dataset Salinas  --patch_size 15  --epoch 100 --batch_size 32 --load_data 0.05

模型整体微调：
python finetune.py --dataset IndianPines  --patch_size 15  --epoch 100 --batch_size 32 --load_data 0.10


######运行对比学习模型#######：
IndianPines:
python main.py --dataset IndianPines  --patch_size 15 --lr 0.0001 --epoch 100 --run 1 --load_data 0.99 --class_balancing --batch_size 64

PaviaU:
python main.py --dataset PaviaU  --patch_size 15 --lr 0.0001 --epoch 100 --run 1 --load_data 0.99 --class_balancing --batch_size 64

Salinas:
python main.py --dataset Salinas  --patch_size 15 --lr 0.0001 --epoch 100 --run 1 --load_data 0.30 --class_balancing --batch_size 64

#目前batch_size为64，head为8最佳性能


###### 运行对抗性掩码生成模型 (GAN-MAE) ######：

# 1. 训练对抗性掩码生成模型
IndianPines:
python gan_main.py --dataset IndianPines --patch_size 15 --epoch 100 --g_lr 1e-4 --e_lr 1e-3 --batch_size 64 --load_data 0.99 --class_balancing

PaviaU:
python gan_main.py --dataset PaviaU --patch_size 15 --epoch 100 --g_lr 1e-4 --e_lr 1e-3 --batch_size 64 --load_data 0.99 --class_balancing

Salinas:
python gan_main.py --dataset Salinas --patch_size 15 --epoch 100 --g_lr 1e-4 --e_lr 1e-3 --batch_size 64 --load_data 0.30 --class_balancing

# 2. 使用GAN-MAE预训练模型训练线性分类器
IndianPines:
python gan_linear_main.py --dataset IndianPines --patch_size 15 --epoch 100 --batch_size 32 --load_data 0.10 --use_gan_mae

PaviaU:
python gan_linear_main.py --dataset PaviaU --patch_size 15 --epoch 100 --batch_size 32 --load_data 0.10 --use_gan_mae

Salinas:
python gan_linear_main.py --dataset Salinas --patch_size 15 --epoch 100 --batch_size 32 --load_data 0.05 --use_gan_mae

# 注: 对抗性掩码生成模型相比原始MAE-VC通常能提升1-2%的准确率

