function results = tvGARCH21_local_estimation(cfg)
% tvGARCH(2,1): local QMLE with Student-t and Gaussian likelihoods, plus
% AIC comparison with a constant-parameter Student-t GARCH(2,1).
% No toolbox is required.
%
% Usage:   results = tvGARCH21_local_estimation();
% Outputs: results_SRMISE_p2.csv, results_AIC_p2.csv, figures.

 %  if nargin < 1, cfg = struct(); end
  %  cfg = set_default(cfg,'seed',12345);
   % cfg = set_default(cfg,'Ns',[1000 2000 5000]);
  %  cfg = set_default(cfg,'Nrep',5);        % pilot run; increase for final results
  %  cfg = set_default(cfg,'nu',5);          % Student-t degrees of freedom (> 2)
  %  cfg = set_default(cfg,'h',0.08);        % bandwidth
  %  cfg = set_default(cfg,'ngrid',50);
  %  cfg = set_default(cfg,'cap',0.995);     % sum(alpha)+beta < cap
  %  cfg = set_default(cfg,'maxIter',1000);
  %  cfg = set_default(cfg,'maxFunEvals',2000);
   % cfg = set_default(cfg,'makePlots',true);
if nargin < 1
    cfg = struct();
end

cfg = set_default(cfg,'seed',12345);
cfg = set_default(cfg,'Ns',[1000 2000 5000]);
cfg = set_default(cfg,'Nrep',10);          % Pilot run; increase for final results
cfg = set_default(cfg,'nu',5);            % Student-t degrees of freedom (> 2)
cfg = set_default(cfg,'h',0.08);        % bandwidth
% Bandwidth rule: h_n = h0 * n^(-gamma)
cfg = set_default(cfg,'h0',1);
cfg = set_default(cfg,'gamma',0.35);

cfg = set_default(cfg,'ngrid',50);
cfg = set_default(cfg,'cap',0.995);       % sum(alpha)+beta < cap
cfg = set_default(cfg,'maxIter',1000);
cfg = set_default(cfg,'maxFunEvals',2000);
cfg = set_default(cfg,'makePlots',true);
    rng_seed(cfg.seed);
    p = 2;
    d = p + 2;                              % omega, alpha(1..p), beta
    names = {'omega','alpha1','alpha2','beta'};
    u_points = linspace(0.02,0.98,cfg.ngrid)';
    truth = true_parameters(u_points);
    nN = numel(cfg.Ns);
    srm = zeros(nN,d,2);                    % (N, parameter, t / Gaussian)
    aic = zeros(nN,cfg.Nrep,2);             % tvGARCH t (local), global t

    for k = 1:nN
        N = cfg.Ns(k);
        sumSq = zeros(d,2);
        sumEst = zeros(cfg.ngrid,d,2);

        for r = 1:cfg.Nrep
            x = simulate_data(N,cfg.nu);

            estT  = local_fit(x,u_points,'t',p,cfg);
            estN  = local_fit(x,u_points,'gaussian',p,cfg);

            sumSq(:,1) = sumSq(:,1) + sum((estT-truth).^2,1)';
            sumSq(:,2) = sumSq(:,2) + sum((estN-truth).^2,1)';
            sumEst(:,:,1) = sumEst(:,:,1) + estT;
            sumEst(:,:,2) = sumEst(:,:,2) + estN;

            % AIC = -2*logLik + 2*(effective number of parameters)
            RKG = 1/(2*sqrt(pi));           % integral of K^2, Gaussian
            aic(k,r,1) = -2*curve_loglik(x,estT,u_points,cfg)  + 2*d*RKG/cfg.h;
            aic(k,r,2) = -2*global_fit(x,p,cfg) + 2*d;

            fprintf('N = %d: replication %d/%d done.\n',N,r,cfg.Nrep);
        end

        for i = 1:2
            srm(k,:,i) = sqrt(sumSq(:,i)'/(cfg.Nrep*cfg.ngrid)) ./ mean(truth,1);
        end

        if cfg.makePlots
            plot_curves(u_points,truth,sumEst/cfg.Nrep,names,N,p);
        end
    end

    % ---- tables ----
    fid = fopen('results_SRMISE_p2.csv','w');
    fprintf(fid,'N,Parameter,SRMISE_t,SRMISE_Gaussian\n');
    fprintf('\n=== SRMISE: tvGARCH(%d,1) ===\n',p);
    for k = 1:nN
        for j = 1:d
            fprintf(fid,'%d,%s,%.6f,%.6f\n',cfg.Ns(k),names{j},srm(k,j,1),srm(k,j,2));
            fprintf('N=%5d  %-7s  Student-t = %.4f   Gaussian = %.4f\n', ...
                cfg.Ns(k),names{j},srm(k,j,1),srm(k,j,2));
        end
    end
    fclose(fid);

    aicMean = reshape(mean(aic,2),nN,2);
    aicSD   = reshape(std(aic,0,2),nN,2);
    delta   = aicMean(:,1) - aicMean(:,2);

    fid = fopen('results_AIC_p2.csv','w');
    fprintf(fid,'N,AIC_tv_t_mean,AIC_tv_t_sd,AIC_global_t_mean,AIC_global_t_sd,Delta_tv_minus_global\n');
    fprintf('\n=== AIC: mean (SD) over %d replications, lower is better ===\n',cfg.Nrep);
    for k = 1:nN
        fprintf(fid,'%d,%.4f,%.4f,%.4f,%.4f,%.4f\n',cfg.Ns(k), ...
            aicMean(k,1),aicSD(k,1),aicMean(k,2),aicSD(k,2),delta(k));
        fprintf('N=%5d  tvGARCH-t = %.2f (%.2f)   global = %.2f (%.2f)\n', ...
            cfg.Ns(k),aicMean(k,1),aicSD(k,1),aicMean(k,2),aicSD(k,2));
    end
    fclose(fid);

    if cfg.makePlots
        figure('Name','AIC comparison (tvGARCH(2,1))'); hold on;
        errorbar(1:nN,aicMean(:,1),aicSD(:,1),'o-');
        errorbar(1:nN,aicMean(:,2),aicSD(:,2),'d-');
        set(gca,'XTick',1:nN,'XTickLabel',cellstr(num2str(cfg.Ns(:))));
        xlabel('N'); ylabel('AIC (mean +/- SD)'); grid on;
        legend('tvGARCH t','Global t-GARCH','Location','northwest');
        print(gcf,'-dpng','Figure_AIC_p2.png');
    end

    results = struct('config',cfg,'SRMISE',srm,'AIC',aic, ...
        'AIC_mean',aicMean,'AIC_sd',aicSD,'Delta_AIC',delta);
end

% ===== Data =====

function [x] = simulate_data(N,nu)
    u = (1:N)'/N;
    th = true_parameters(u);
    % Student-t innovations standardized to variance one
    z = randn(N,1) ./ sqrt(randg(nu/2,N,1)/(nu/2)) * sqrt((nu-2)/nu);
    x = zeros(N,1);
    s2 = zeros(N,1);
    p = 2;
    s2(1:p) = th(1,1)/(1 - sum(th(1,2:end)) + 1e-4);
    x(1:p) = sqrt(s2(1:p)).*z(1:p);
    for t = p+1:N
        s2(t) = th(t,1) + th(t,end)*s2(t-1);
        for j = 1:p
            s2(t) = s2(t) + th(t,j+1)*x(t-j)^2;
        end
        x(t) = sqrt(s2(t))*z(t);
    end
end

function th = true_parameters(u)
    th = [1 + 0.5*sin(5*u), ...            % omega
          0.1 + 0.15*cos(4*u).^2, ...      % alpha1 (H8 holds for nu = 5)
          0.05 + 0.05*u.^2, ...            % alpha2 (H8 holds for nu = 5)
          0.1 + 0.04*u];                   % beta
end

% ===== Estimation =====

function est = local_fit(x,u_points,lik,p,cfg)
    N = numel(x);
    u = (1:N)'/N;
    X = lag_matrix(x,p);
    est = zeros(numel(u_points),p+2);
    z0 = start_values(x,p,cfg.cap);
    for i = 1:numel(u_points)
        v = (u - u_points(i))/cfg.h;
        w = exp(-0.5*v.^2)/sqrt(2*pi);      % Gaussian kernel
        w = w/sum(w);
        obj = @(z) -sum(w.*logdensity(x,variance_path(decode(z,cfg.cap),X),lik,cfg.nu));
        % Try the previous solution and a fresh start, and keep the better
        % one, so that a coefficient stuck near zero is not carried forward.
        za = minimize(obj,z0,cfg);
        zb = minimize(obj,start_values(x,p,cfg.cap),cfg);
        if obj(zb) < obj(za), za = zb; end
        z0 = za;
        est(i,:) = decode(z0,cfg.cap)';
    end
end

function ll = global_fit(x,p,cfg)
    X = lag_matrix(x,p);
    obj = @(z) -mean(logdensity(x,variance_path(decode(z,cfg.cap),X),'t',cfg.nu));
    z = minimize(obj,start_values(x,p,cfg.cap),cfg);
    ll = sum(logdensity(x,variance_path(decode(z,cfg.cap),X),'t',cfg.nu));
end

function ll = curve_loglik(x,est,u_points,cfg)
% Full Student-t log-likelihood along the estimated curves (linear
% interpolation to t/N, constant beyond the grid endpoints).
    N = numel(x);
    p = size(est,2) - 2;
    u = min(max((1:N)'/N,u_points(1)),u_points(end));
    th = interp1(u_points,est,u,'linear');
    X = lag_matrix(x,p);
    base = th(:,1) + sum(th(:,2:p+1).*X,2);
    s2 = zeros(N,1);
    prev = 0;
    for t = 1:N
        s2(t) = base(t) + th(t,end)*prev;
        prev = s2(t);
    end
    ll = sum(logdensity(x,s2,'t',cfg.nu));
end

function z = minimize(obj,z0,cfg)
    opts = optimset('Display','off','MaxIter',cfg.maxIter, ...
        'MaxFunEvals',cfg.maxFunEvals,'TolX',1e-5,'TolFun',1e-6);
    z = fminsearch(obj,z0,opts);
end

function X = lag_matrix(x,p)
    N = numel(x);
    X = zeros(N,p);
    for j = 1:p
        X(j+1:N,j) = x(1:N-j).^2;
    end
end

function s2 = variance_path(theta,X)
    % s2(t) = omega + alpha'*X(t,:) + beta*s2(t-1)
    s2 = filter(1,[1 -theta(end)],theta(1) + X*theta(2:end-1));
end

function ll = logdensity(x,s2,lik,nu)
    if strcmp(lik,'t')
        c = gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*log((nu-2)*pi);
        ll = c - 0.5*log(s2) - ((nu+1)/2)*log1p(x.^2./((nu-2)*s2));
    else
        ll = -0.5*(log(2*pi) + log(s2) + x.^2./s2);
    end
end

function z = start_values(x,p,cap)
    if p == 1
        c = [0.10; 0.65];
    else
        c = [0.08; 0.04; 0.65];
    end
    z = [log(max(0.10*var(x),1e-4)); log(c/(cap - sum(c)))];
end

function theta = decode(z,cap)
    % positive parameters with sum(alpha)+beta < cap
    a = exp(min(max(z(2:end),-25),25));
    theta = [exp(min(max(z(1),-20),20)); cap*a/(1+sum(a))];
end

% ===== Utilities =====

function plot_curves(u,truth,est,names,N,p)
    d = p + 2;
    figure('Name',sprintf('tvGARCH(%d,1), N = %d',p,N));
    for j = 1:d
        subplot(2,ceil(d/2),j);
        plot(u,truth(:,j),'k','LineWidth',2); hold on;
        plot(u,est(:,j,1),'b--','LineWidth',1.3);
        plot(u,est(:,j,2),'r:','LineWidth',1.3);
        title(names{j}); xlabel('u'); grid on;
        if j == 1, legend('True','Student-t','Gaussian'); end
    end
    print(gcf,'-dpng',sprintf('Figure_Curves_p%d_N%d.png',p,N));
end

function cfg = set_default(cfg,name,value)
    if ~isfield(cfg,name), cfg.(name) = value; end
end

function rng_seed(seed)
    if exist('rng','file') || exist('rng','builtin')
        rng(seed,'twister');
        if exist('OCTAVE_VERSION','builtin'), randg('state',seed); end
    else                                    % GNU Octave
        randn('state',seed); randg('state',seed);
    end
end
