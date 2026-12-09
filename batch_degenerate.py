#!python
# coding=utf-8
'''
FilePath     : /SealRemoval/batch_process.py
Description  :  
Author       : desyang
Date         : 2025-11-13 19:00:30
LastEditors  : desyang
LastEditTime : 2025-11-13 19:00:37
'''
import os
import cv2
from multiprocessing import Pool
from degrade.degenerate import apply_random_aging_degradation




def task(args):
    img_path, mask_path, save_path = args

    if os.path.exists(save_path):
        return

    img = cv2.imread(img_path)
    mask= cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print (f'path {img_path} not exist')
        return
    if mask is None:
        print (f'path {mask_path} not exist')

    

    old_img = apply_random_aging_degradation(img, mask)
    cv2.imwrite(save_path, old_img)


if __name__ == '__main__':

    image_dir = r'test\images'
    mask_dir = r'test\mask'

    save_dir = r'test\aging'

    os.makedirs(save_dir, exist_ok=True)

    files = os.listdir(image_dir)

    task_params = []

    # 收集任务参数
    for file in files:
        img_path = os.path.join(image_dir, file)
        mask_path = os.path.join(mask_dir, file)
        save_path = os.path.join(save_dir, file)
        task_params.append((img_path, mask_path, save_path))



    # 多进程执行任务

    with Pool(processes=12) as pool:
        pool.map(task, task_params)


    print ('task all finish !')