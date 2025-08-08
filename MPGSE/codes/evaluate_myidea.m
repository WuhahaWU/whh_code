function evaluation_info= evaluate_myidea(XTrain,YTrain,LTrain,XTest,YTest,LTest,Kdata,param)


% Train
tic;

[B1,B2,W1,W2]=train_myidea(LTrain,XTrain,YTrain,Kdata,param);
traintime=toc;
evaluation_info.trainT=traintime;

% Cross-Modal Retrieval
tic;
BxTest = compactbit(XTest * W1'> 0);
BxTrain = compactbit(B2> 0);
DHamm = hammingDist(BxTest, BxTrain);
[~, orderH] = sort(DHamm, 2);
evaluation_info.Image_VS_Text_MAP = mAP(orderH', LTrain, LTest);
[evaluation_info.Image_VS_Text_precision, evaluation_info.Image_VS_Text_recall] = precision_recall(orderH', LTrain, LTest);
evaluation_info.Image_To_Text_Precision = precision_at_k(orderH', LTrain, LTest, param.top_K);

ByTest = compactbit( YTest * W2'> 0);
ByTrain = compactbit(B1> 0);
DHamm = hammingDist(ByTest, ByTrain);
[~, orderH] = sort(DHamm, 2);
evaluation_info.Text_VS_Image_MAP = mAP(orderH', LTrain, LTest);
[evaluation_info.Text_VS_Image_precision, evaluation_info.Text_VS_Image_recall] = precision_recall(orderH', LTrain, LTest);
evaluation_info.Text_To_Image_Precision = precision_at_k(orderH', LTrain, LTest, param.top_K);
compressiontime = toc;

evaluation_info.compressT = compressiontime;






