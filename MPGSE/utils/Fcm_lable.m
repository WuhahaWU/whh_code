function data = Fcm_lable(XTrain,YTrain,LTrain)

rng("default");
seed=600;
rng(seed);

c=size(LTrain,2);
if c==24
    K=2*size(LTrain,2);
else
    K=50;
end

optionsx = [3, 100, 1e-5, 0]; % FCM参数 [隶属度指数, 最大迭代次数, 收敛误差, 显示信息]
optionsy = [3, 100, 1e-5, 0];
[~,Lx] = fcm(XTrain, K, optionsx); % 执行FCM聚类
[~,Ly] = fcm(YTrain, K, optionsy); % 执行FCM聚类
Lx(Lx>= 1/K)=1; Lx(Lx< 1/K)=0;
Ly(Ly>= 1/K)=1; Ly(Ly< 1/K)=0;

Gx=NormalizeFea(Lx,2);
Gy=NormalizeFea(Ly,2);

data={Lx,Ly,Gx,Gy,0};
end