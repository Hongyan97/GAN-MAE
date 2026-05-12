import random
import time
from einops import rearrange
from sklearn.decomposition import PCA
import torch
from torch.utils import data
from torchsummary import summary
import matplotlib.pyplot as plt
from tqdm import tqdm
from vit_copy import ViT_Encoder,ViT_Decoder, pretrain_MAE_VC
from dataset import get_dataset, HyperX
from utils import RandomMaskingGenerator, camel_to_snake, get_device, sample_gt, compute_imf_weights, metrics, logger, display_dataset, display_goundtruth
import argparse
import numpy as np
import warnings
import datetime
import visdom

# 忽略警告
warnings.filterwarnings("ignore")


# 配置项目参数
parser = argparse.ArgumentParser(description="Run experiments on various hyperspectral datasets")

parser.add_argument('--dataset', type=str, default='IndianPines',
                    help="Choice one dataset for training"
                         "Dataset to train. Available:\n"
                         "PaviaU"
                         "Houston"
                         "IndianPines"
                         "KSC"
                         "Botswana"
                         "Salinas")
# parser.add_argument('--model', type=str, default='BYOL',
#                     help="Model to train.")

parser.add_argument('--folder', type=str, default='./dataset/',
                    help="Folder where to store the "
                         "datasets (defaults to the current working directory).")
parser.add_argument('--cuda', type=int, default=0,
                    help="Specify CUDA device (defaults to -1, which learns on CPU)")
parser.add_argument('--restore', type=str, default=None,
                    help="Weights to use for initialization, e.g. a checkpoint")
parser.add_argument('--run', type=int, default=1,
                    help="Running times.")

group_dataset = parser.add_argument_group('Dataset')
group_dataset.add_argument('--sampling_mode', type=str, default='random',
                           help="Sampling mode (random sampling or disjoint, default:  fixed)")
group_dataset.add_argument('--training_percentage', type=float, default=0.1,
                           help="Percentage of samples to use for training")
group_dataset.add_argument('--validation_percentage', type=float,default=0.1,
                           help="In the training data set, percentage of the labeled data are randomly "
                                "assigned to validation groups.")
group_dataset.add_argument('--train_gt', action='store_true',
                           help="Samples use of training")
group_dataset.add_argument('--test_gt', action='store_true',
                           help="Samples use of testing")
group_dataset.add_argument('--load_data', type=str, default=None,
                           help="Samples use of training")
group_dataset.add_argument('--sample_nums', type=int, default=20,
                           help="Number of samples to use for training and validation")           
group_train = parser.add_argument_group('Training')
group_train.add_argument('--epoch', type=int,
                         help="Training epochs")
group_train.add_argument('--save_epoch', type=int, default=200,
                         help="Training save epoch")
group_train.add_argument('--patch_size', type=int,
                         help="Size of the spatial neighbourhood (optional, if "
                              "absent will be set by the model)")
group_train.add_argument('--lr', type=float,
                         help="Learning rate, set by the model if not specified.")
group_train.add_argument('--batch_size', type=int,
                         help="Batch size (optional, if absent will be set by the model")
group_train.add_argument('--class_balancing', action='store_true',
                         help="Inverse median frequency class balancing (default = False)")
group_train.add_argument('--test_stride', type=int, default=1,
                         help="Sliding window step stride during inference (default = 1)")

# Data augmentation parameters
group_data = parser.add_argument_group('Data augmentation')

args = parser.parse_args()

RUN = args.run


# Dataset name
DATASET = args.dataset
# 生成日志
file_date = datetime.datetime.now().strftime('%Y-%m-%d')
log_date = datetime.datetime.now().strftime('%Y-%m-%d:%H:%M')
logger = logger('./logs/logs-' + file_date + DATASET +'.txt')
logger.info("---------------------------------------------------------------------")
logger.info("-----------------------------Next run log----------------------------")
logger.info("---------------------------{}--------------------------".format(log_date))
logger.info("---------------------------------------------------------------------")
# CUDA_DEVICE
CUDA_DEVICE = get_device(logger, args.cuda)
# Model name
BATCH_SIZE = args.batch_size
# Target folder to store/download/load the datasets
FOLDER = args.folder
# Sampling mode, e.g random sampling
SAMPLING_MODE = args.sampling_mode
# Pre-computed weights to restore
CHECKPOINT = args.restore
# Automated class balancing
SAMPLE_NUMS = args.sample_nums
LOAD_DATA = args.load_data
PATCH_SIZE = args.patch_size
CLASS_BALANCING = args.class_balancing
TRAINING_PERCENTAGE = args.training_percentage
TEST_STRIDE = args.test_stride
TRAIN_GT = args.train_gt
TEST_GT = args.test_gt
EPOCH = args.epoch
SAVE_EPOCH = args.save_epoch
hyperparams = vars(args)

# Load the dataset
img, gt, LABEL_VALUES, IGNORED_LABELS = get_dataset(logger, DATASET, FOLDER)

def applyPCA(X, numComponents=15):
        newX = np.reshape(X, (-1, X.shape[2]))
        pca = PCA(n_components=numComponents, whiten=True,svd_solver='full')#不加full会报数组错误
        newX = pca.fit_transform(newX)
        newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
        return newX

# Number of spectral bands
N_BANDS = img.shape[-1]

img = applyPCA(img,numComponents=N_BANDS)#在main函数里降维
print("!!!!!!!!!!!!!!!!!!!!!!!!!")
print(img.shape)

# Number of classes
N_CLASSES = len(LABEL_VALUES)

# Instantiate the experiment based on predefined networks
hyperparams.update(
    {'n_classes': N_CLASSES, 'n_bands': N_BANDS, 'ignored_labels': IGNORED_LABELS, 'device': CUDA_DEVICE})
hyperparams = dict((k, v) for k, v in hyperparams.items() if v is not None)

for i in range(RUN):
    
    if LOAD_DATA:
        train_gt_file = './dataset/' + DATASET + '/' + LOAD_DATA + '/train_gt.npy'
        test_gt_file  = './dataset/' + DATASET + '/' + LOAD_DATA + '/test_gt.npy'
        train_gt = np.load(train_gt_file, 'r')
        logger.info("Load train_gt successfully!(PATH:{})".format(train_gt_file))
        logger.info("{} samples selected for training(over {})".format(np.count_nonzero(train_gt), np.count_nonzero(gt)))
        logger.info("Training Percentage:{:.2}".format(np.count_nonzero(train_gt)/np.count_nonzero(gt)))
        test_gt = np.load(test_gt_file, 'r')
        logger.info("Load train_gt successfully!(PATH:{})".format(test_gt_file))
        logger.info("{} samples selected for training(over {})".format(np.count_nonzero(test_gt), np.count_nonzero(gt)))
    else:
        train_gt_file = './dataset/' + DATASET + LOAD_DATA + '/train_gt.npy'
        test_gt_file  = './dataset/' + DATASET + LOAD_DATA + '/test_gt.npy'
        # Sample random training spectra
        train_gt, test_gt = sample_gt(gt, TRAINING_PERCENTAGE, mode=SAMPLING_MODE)
        logger.info("Save train_gt successfully!(PATH:{})".format(train_gt_file))
        logger.info("Save test_gt successfully!(PATH:{})".format(test_gt_file))
    logger.info("RUN:{}".format(i))
    mask = np.unique(train_gt)
    tmp = []
    for v in mask:
        tmp.append(np.sum(train_gt==v))
    print("类别：{}".format(mask))
    print("训练集大小{}".format(tmp))
    mask = np.unique(test_gt)
    tmp = []
    for v in mask:
        tmp.append(np.sum(test_gt==v))
    # print(mask)
    print("测试集大小{}".format(tmp))
    logger.info("{} samples selected for training(over {})".format(np.count_nonzero(train_gt), np.count_nonzero(gt)))
    logger.info("{} samples selected for testing(over {})".format(np.count_nonzero(test_gt), np.count_nonzero(gt)))
    logger.info("RUN:{}".format(i))
    
    val_gt, test_dataset = sample_gt(gt, train_size=hyperparams['validation_percentage'], mode=SAMPLING_MODE)

    # Class balancing
    if CLASS_BALANCING:
        weights = compute_imf_weights(train_gt, N_CLASSES, IGNORED_LABELS)
        #    hyperparams.update({'weights': torch.from_numpy(weights)})
        hyperparams['weights'] = torch.from_numpy(weights).float().cuda()
    

    train_dataset = HyperX(img, train_gt, **hyperparams)
    
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=hyperparams['batch_size'],
                                   shuffle=True,
                                   drop_last=True)
    logger.info("Train dataloader:{}".format(len(train_loader)))

    val_dataset = HyperX(img, val_gt, **hyperparams)
    val_loader = data.DataLoader(val_dataset,
                                 batch_size=hyperparams['batch_size'],
                                 drop_last=True)
    logger.info("Validation dataloader:{}".format(len(val_loader)))
    test_dataset = HyperX(img, test_dataset, **hyperparams)
    test_loader = data.DataLoader(val_dataset,
                                 batch_size=hyperparams['batch_size'])
    logger.info('----------Training parameters----------')
for k,v in hyperparams.items():
	logger.info("{}:{}".format(k,v))
 
logger.info("Network :")
print(hyperparams)
print("Network :")






logger.info('---------- MAE_C model training---------')

# #KL散度损失函数
# def latent_loss(z_mean, z_stddev):
#     mean_sq = z_mean * z_mean
#     stddev_sq = z_stddev * z_stddev
#     return 0.5 * torch.mean(mean_sq + stddev_sq - torch.log(stddev_sq) - 1)

  


#实例化encoder，decoder

# Enc_patch = ViT_Encoder(image_size = 15,patch_size = 3,dim = 1024,depth = 2,heads = 8,
#                         mlp_dim = 64,channels = N_BANDS,dropout = 0.1,emb_dropout = 0.1).cuda()

# Dec_patch = ViT_Decoder(image_size = 15,patch_size = 3,dim = 1024,depth = 1,heads = 8,
#                         mlp_dim = 64,channels = N_BANDS,dropout = 0.1,emb_dropout = 0.1).cuda()


MAE_VC_model = pretrain_MAE_VC(image_size = 15,patch_size = 3,dim = 1024,depth = 2,heads = 8,
                           mlp_dim = 64,channels = N_BANDS,dropout = 0.1,emb_dropout = 0.1,mask_ratio=0.75).cuda()


#设置encoder和decoder的优化器
# optim_enc = torch.optim.Adam(Enc_patch.parameters(), lr=1e-3, weight_decay=0.0005)
# optim_dec = torch.optim.Adam(Dec_patch.parameters(), lr=1e-3, weight_decay=0.0005)
# optim_enc = torch.optim.SGD(Enc_patch.parameters(), lr=1e-4, weight_decay=0.0005)
# optim_dec = torch.optim.SGD(Dec_patch.parameters(), lr=1e-4, weight_decay=0.0005)
optim = torch.optim.SGD(MAE_VC_model.parameters(), lr=1e-3, weight_decay=0.0005)


criterion = torch.nn.MSELoss()


for e in tqdm(range(1, EPOCH+1), desc='Training the network'):
    losses = np.zeros(1000000)
    rl=0
    
    for batch_idx, (data,_) in enumerate(train_loader): 
        
        data = data.type(torch.cuda.FloatTensor)
        B = data.shape[0]
        MAE_VC_model.train()
        
        optim.zero_grad()
    #-------------------------------------------------------------------------------------------------------------
        target = rearrange(data,'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = 3, p2 = 3)#将数据展平，便于与decoder做损失
        bool_masked_pos_t1 = torch.zeros(B,25)
        bool_masked_pos_t2 = torch.zeros(B,25)
    #-----------------------------------------------------------------------------------------------------------------      
        masked_positional_generator = RandomMaskingGenerator(25, 0.75)#实例化类，对这25个patch进行掩码,(1*25),0是未掩码，1为被掩码
        
        for b in range(B):#在一个batch内掩码的区域不同
            bool_masked_pos_t1[b,:] = torch.from_numpy(masked_positional_generator())#这里为0,1矩阵
            bool_masked_pos_t2[b,:] = torch.from_numpy(masked_positional_generator())#这里为0,1矩阵
        bool_masked_pos_t1 = bool_masked_pos_t1 > 0#这里为bool
        bool_masked_pos_t2 = bool_masked_pos_t2 > 0#这里为bool
    #-----------------------------------------------------------------------------------------    
        
        pred,contrastive_loss,L = MAE_VC_model(data,bool_masked_pos_t1,bool_masked_pos_t2)#  pred为（64,15,1024）
    #--------------------------------------------------------------------------------------------------
        target = rearrange(data,'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = 3, p2 = 3)#将数据展平，便于与decoder做损失
        labels = target[bool_masked_pos_t1].reshape(64, -1, 3*3*N_BANDS)#从25个patch取被掩码的patch来做目标损失,[64,15,1800]
    #-----------------------------------------------------------------------------------------------------------
        loss = criterion(pred,labels) + contrastive_loss + L #总损失,掩码区域的像素和预测像素的损失
        loss.backward()
        optim.step()
        rl = rl + loss.item()
        MAE_VC_model.update_moving_average()

        del(data,loss,bool_masked_pos_t1,bool_masked_pos_t2)

        
    rl /= len(train_loader)
    tqdm.write(f"Epoch [{e}/{EPOCH}]    avg_loss:{rl:.6f}")
    logger.debug(f"Epoch [{e}/{EPOCH}]    avg_loss:{rl:.6f}")
    
    
model_path = '/home/lmm/hdd2t/liuzuo/MAE-VC/checkpoints/MAE_VC/0.99_SA_0.75%_MAE_VC_lr=1e-3_epoch=100_pth'

torch.save(MAE_VC_model.online_encoder.state_dict(), model_path)

logger.info('The pretrain model training successfully!!!')
print(f"Model saved to {model_path}")