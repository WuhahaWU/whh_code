close all; clear; clc;
addpath(genpath('./utils/'));
addpath(genpath('./codes/'));

%% load dtaset
% db = {'MIRFLICKR','NUSWIDE','IAPRTC-12'};

db_name =  'NUSWIDE';
load(['.\datasets\', db_name, '.mat']);

rng("default");
seed= 369;
rng(seed);
inx = randperm(size(L_tr,1),size(L_tr,1));
XTrain = I_tr(inx, :); YTrain = T_tr(inx, :); LTrain = L_tr(inx, :);
XTest = I_te; YTest = T_te; LTest = L_te;


% Kernel representation
[n, ~] = size(YTrain);
n_anchors = 2000;
anchor_image = XTrain(randsample(n, n_anchors),:);
anchor_text = YTrain(randsample(n, n_anchors),:);
XKTrain = RBF_fast(XTrain',anchor_image'); XKTest = RBF_fast(XTest',anchor_image');
YKTrain = RBF_fast(YTrain',anchor_text');  YKTest = RBF_fast(YTest',anchor_text');

%% Deep modal
% R = randperm(size(L,1));
% sampleInds = R(2001:end);
% queryInds = R(1:2000);
% XTrain = X(sampleInds,:); YTrain = Y(sampleInds,:); LTrain = L(sampleInds,:);
% XTest = X(queryInds,:); YTest = Y(queryInds,:); LTest = L(queryInds,:);

tic;
% Fcm_lable
Kdata=Fcm_lable(XTrain,YTrain,LTrain);
time1=toc;
disp(time1);


fprintf('initializing...\n')

if strcmp(db_name, 'MIRFLICKR')
    param.beta =5*1e3;
    param.mu=0.5;
    param.rho=5*1e1;
    param.thet=1e-2;
    param.omega=1e1;
    param.gama=1e2;
    param.xi=1e-3;

elseif strcmp(db_name, 'NUSWIDE')
    param.beta =5*1e3;
    param.mu=0.65;
    param.rho=5*1e1;
    param.thet=1e-2;
    param.omega=1e1;
    param.gama=1e2;
    param.xi=1e-3;

elseif strcmp(db_name, 'IAPRTC-12')
    param.beta =1e2;
    param.mu=0.65;
    param.rho=5*1e1;
    param.thet=1e1;
    param.omega=1e1;
    param.gama=1e2;
    param.xi=1e-3;
elseif strcmp(db_name, 'NUSWIDE21_deep')
    param.beta =5*1e3;
    param.mu=0.6;
    param.rho=5*1e1;
    param.thet=1e-2;
    param.omega=1e1;
    param.gama=1e2;
    param.xi=1e-3;
elseif   strcmp(db_name, 'MIRFLICKR_deep')
    param.beta =5*1e3;
    param.mu=0.5;
    param.rho=5*1e1;
    param.thet=1e-2;
    param.omega=1e1;
    param.gama=1e2;
    param.xi=1e-3;
end

param.max_iter = 6;
param.top_K = 1000;

if 1
    nbits_set=[8 16 32 64 128];
else
    nbits_set=64;
end

%% evaluation
eva_info=cell(1,length(nbits_set));
for bit=1:length(nbits_set)

    rng("default");
    seed = 369;
    rng(seed);

    nbits=nbits_set(bit);

    %% my1
    param.nbits=nbits;

    fprintf('======%s: start %d bits encoding======\n\n',"Myidea0",nbits);


    eva_info{1,bit} =evaluate_myidea(XKTrain,YKTrain,LTrain,XKTest,YKTest,LTest,Kdata,param);

    % train time
    trainT_1(1,bit) = eva_info{1,bit}.trainT;

    % MAP
    Image_to_Text_MAP_1(1,bit) = eva_info{1,bit}.Image_VS_Text_MAP;
    Text_to_Image_MAP_1(1,bit) = eva_info{1,bit}.Text_VS_Image_MAP;

    %     fprintf('FADCH %d bits --  Image_to_Text_MAP: %f ; Text_to_Image_MAP: %f ; train time: %f\n\n',nbits,Image_to_Text_MAP,Text_to_Image_MAP,trainT);
end