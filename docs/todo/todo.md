帮我实现这个 /mnt/yulan_pretrain/pretrain-linear-moe/lvzhihao/PostTrain/LESS/docs/MinerU_markdown_Wang_等_-_2025_-_Data_Shapley_in_One_Training_Run_2038518874411929600.md 的数据打分。

具体而言，我的应用场景是数据打分，我用测试集作为导向 -> 从多个数据集 A, B, C 中 sample 出来指定数量的样本，利用测试集的梯度和不同数据集的 dot 计算得到分数。

需要注意以下点：
1. 由于都是指令数据所以需要 mask 掉 promt 部分；
2. /media/lvzhihao/hf_models/300B_Base：这是 model 的路径，你如果需要看看 template 之类的可以参考，这里的 300B 指的是训练了 300B 的数据，大小大概也就是 2.4 B 左右；

你可以首先向我提问来确定你的实现方案。