function [B1,B2,W1,W2]=train_myidea(LTrain,XTrain,YTrain,kdate,param)


% parameters
GTrain=NormalizeFea(LTrain,1);
G=GTrain';
L=LTrain';
X=XTrain';
Y=YTrain';

Lx=kdate{1};
Ly=kdate{2};
Gx=kdate{3};
Gy=kdate{4};


nbits = param.nbits;
n = size(G,2);
c = size(G,1);
beta=param.beta;
mul=param.mu;
mui=(1-mul);
rho=param.rho;
thet=param.thet;
omega=param.omega;
gama=param.gama;


tic;

% initization
B1= sign(randn(nbits, n)); B1(B1==0) = -1;
B2= sign(randn(nbits, n)); B2(B2==0) = -1;

V1 = randn(nbits, n);
V2 = randn(nbits, n);

Q1=randn(nbits, c);
Q2=randn(nbits, c);



for i = 1:param.max_iter
    fprintf('iteration %3d\n', i);
    % update L0,L1,L2
    U1=(( (X*V1'))/(gama+ n));
    U2=(( (Y*V2'))/(gama+ n));



    % update R1,R2
    Tr1=mui*beta*(V1-mui*Q1*L)*Lx';
    Tr2=mui*beta*(V2-mul*Q2*L)*Ly';
    R1=myOrth(Tr1);
    R2=myOrth(Tr2);
    clear Tr1 Tr2

    % update Q1 Q2
    Tq1=mul*beta*(V1-mui*R1*Lx)*L';
    Tq2=mul*beta*(V2-mui*R2*Ly)*L';
    Q1=myOrth(Tq1);
    Q2=myOrth(Tq2);
    clear Tq1 Tq2

    % update V0,V1,V2
    V1G= rho*nbits*(mul*(V2*G')*G+mui*(V2*Gy')*Gx);
    V1B= thet*nbits*(mul*(B1*G')*G+mui*(B1*Gx')*Gx);
    TV1=(( (U1'*X)) ...
        +V1G ...
        +beta*(mui*R1*Lx+mul*Q1*L) ...
        +V1B+omega*B1);
    V1=VSVD(TV1',n,nbits);


    V2G= rho*nbits*(mul*(V1*G')*G+mui*(V1*Gx')*Gy);

    V2B= thet*nbits*(mul*(B2*G')*G+mui*(B2*Gy')*Gy);
    TV2=(( (U2'*Y)) ...
        +V2G ...
        +beta*(mui*R2*Ly+mul*Q2*L) ...
        +V2B+omega*B2);
    V2=VSVD(TV2',n,nbits);

    clear TV1 TV2 TV0 V012  V1G  V2G

    B1=sign(thet*nbits*(mul*(V1*G')*G+mui*(V1*Gx')*Gx)+omega*V1);
    B1(B1==0)=-1;
    B2=sign(thet*nbits*(mul*(V2*G')*G+mui*(V2*Gy')*Gy)+omega*V2);
    B2(B2==0)=-1;
    clear BV0 Vg Vl
end

W1= (B1*XTrain)/(XTrain'*XTrain+(param.xi)*eye(size(XTrain,2)));
W2= (B2*YTrain)/(YTrain'*YTrain+(param.xi)*eye(size(YTrain,2)));

B1=B1';
B2=B2';
end



function [V] = VSVD(F,n,bits)
Temp = F' * F - 1 / n * (F' * ones(n, 1) * (ones(1, n) * F));
[~, Lmd, QQ] = svd(Temp); clear Temp
idx = (diag(Lmd) > 1e-6);
Q = QQ(:, idx); Q_ = orth(QQ(:, ~idx));
P = (F - 1 / n * ones(n, 1) * (ones(1, n) * F)) * (Q / (sqrt(Lmd(idx, idx))));
P_ = orth(randn(n, bits - length(find(idx == 1))));
V = sqrt(n) * [P P_] * [Q Q_]';
V=V';
end