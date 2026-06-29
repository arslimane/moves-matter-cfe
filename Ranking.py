import numpy as np

coverage=[[100,100,100,100,100],[100,100,88,100,100],[100,100,100,100,100],[100,100,80,90,91]]
distance=[[4.02,4.23,1.80,4.39,4.00],[2785.03,961.36,1155.66,1290.06,1360.48],[96.61,113.19,40.94,34.31,48.05],[26028.38,90526.37,323.53,25130.64,21955.43]]
sparsity=[[3.54,1.58,1.80,4.37,3.99],[12.89,1.47,7.27,3.23,3.09],[8.35,1.69,4.00,1.17,2.54],[13.16,1.32,3.75,2.56,2.64]]
implausibility=[[1.18,1.61,1.68,2.54,2.63],[412.74,545.87,36.25,883.94,942.38],[25.06,64.03,33.84,30.35,38.84],[5348.86,54383.87,137.60,6888.88,1991.37]]
scores=[]
Methods_names=["Certifia","DiCE", "GRPO","PPO","PPO3"]
Dataset_names=["breast_cancer","Bank","diabetes","adult"]
for i,n in enumerate(Dataset_names):
    c=np.array(coverage[i])/100 if max(coverage[i])==min(coverage[i]) else (coverage[i]-np.min(coverage[i]))/(np.max(coverage[i])-np.min(coverage[i]))
    d=(np.max(distance[i])-distance[i])/(np.max(distance[i])-np.min(distance[i]))
    s=(np.max(sparsity[i])-sparsity[i])/(np.max(sparsity[i])-np.min(sparsity[i]))
    p=(np.max(implausibility[i])-implausibility[i])/(np.max(implausibility[i])-np.min(implausibility[i]))
    sc=(c+d+s+p)/4
    scores.append(sc)

for i,n in enumerate(Dataset_names):
    print(f"Dataset: {n}")
    for j,method in enumerate(Methods_names):
        print(f"  Method: {method}, Score: {scores[i][j]:.4f}") 
    
    
   
    