import random
import time
import numpy as np
import torch
    

def argument1(x):#空间随机像素擦除，中心点除外
    num = random.randint(0,7)
    if num >= 0 and num < 4:
        aug = np.fliplr(x)
        aug=aug.transpose(1,2,0)
        np.random.seed(int(time.time()))
        #aug = cv2.GaussianBlur(np.float32(aug), (7, 7), wz)
        noise=np.random.randint(0,2,(aug.shape[0],aug.shape[1]))
        noise[aug.shape[0]//2,aug.shape[1]//2]=1#确保中心没有噪声
        noise=noise[:,:,np.newaxis]
        noise=np.concatenate([noise]*aug.shape[2],2)
        aug=aug*noise
        aug=aug.transpose(2,0,1)
        Aug = torch.from_numpy(aug.copy())

    elif num > 3 and num < 8:
        aug = np.flipud(x)
        aug=aug.transpose(1,2,0)
        np.random.seed(int(time.time()))
        #aug = cv2.GaussianBlur(np.float32(aug), (7, 7), wz)
        noise=np.random.randint(0,2,(aug.shape[0],aug.shape[1]))
        noise[aug.shape[0]//2,aug.shape[1]//2]=1#确保中心没有噪声
        noise=noise[:,:,np.newaxis]
        noise=np.concatenate([noise]*aug.shape[2],2)
        aug=aug*noise
        aug=aug.transpose(2,0,1)
        Aug = torch.from_numpy(aug.copy())
    else:
        Aug = x
    return Aug

def argument2(x):#空间随机像素块擦除，中心点除外
    num = random.randint(0,7)
    if num >= 0 and num < 4:
        #print(x.shape)
        aug = np.fliplr(x)
        aug=aug.transpose(1,2,0)
        np.random.seed(int(time.time()))
        #aug = cv2.GaussianBlur(np.float32(aug), (7, 7), wz)
        noise=np.ones((aug.shape[0],aug.shape[1]))
        ran1=np.random.randint(0,aug.shape[0]-1)
        ran2=np.random.randint(ran1+1,aug.shape[0])
        ran3=np.random.randint(0,aug.shape[0]-1)
        ran4=np.random.randint(ran3+1,aug.shape[0])
        noise[ran1:ran2,ran3:ran4]=0
        noise[aug.shape[0]//2,aug.shape[1]//2]=1#确保中心没有噪声
        noise=noise[:,:,np.newaxis]
        noise=np.concatenate([noise]*aug.shape[2],2)
        aug=aug*noise
        aug=aug.transpose(2,0,1)
        Aug = torch.from_numpy(aug.copy())
    elif num >3 and num < 8:
        #print(x.shape)
        aug = np.flipud(x)
        aug=aug.transpose(1,2,0)
        np.random.seed(int(time.time()))
        #aug = cv2.GaussianBlur(np.float32(aug), (7, 7), wz)
        noise=np.ones((aug.shape[0],aug.shape[1]))
        ran1=np.random.randint(0,aug.shape[0]-1)
        ran2=np.random.randint(ran1+1,aug.shape[0])
        ran3=np.random.randint(0,aug.shape[0]-1)
        ran4=np.random.randint(ran3+1,aug.shape[0])
        noise[ran1:ran2,ran3:ran4]=0
        noise[aug.shape[0]//2,aug.shape[1]//2]=1#确保中心没有噪声
        noise=noise[:,:,np.newaxis]
        noise=np.concatenate([noise]*aug.shape[2],2)
        aug=aug*noise
        aug=aug.transpose(2,0,1)
        Aug = torch.from_numpy(aug.copy())
    return Aug

def argument3(data):#，3D空间随机掩码,ratio为掩码率
        a = torch.rand_like(data)
        zero = torch.zeros_like(data)
        one = torch.ones_like(data)
        b = torch.where(a > 0.25, one, zero) 
        return data*b