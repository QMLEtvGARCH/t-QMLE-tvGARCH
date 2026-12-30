%% TV-GARCH(1,1) Estimation for the S&P 500 Index
% Local QMLE with standardized Student-t distribution using three kernels.
% Needs: estimate_tvgarch_t.m, garch_t_log_likelihood.m, sp500.txt

clear; clc; close all;

%% Settings
file_path = 'C:\Users\Hp\Desktop\work\sp500.txt';
out_dir   = fileparts(file_path);
if ~isfile(file_path)          % otherwise look in the current folder
    file_path = 'sp500.txt';
    out_dir   = pwd;
end
bandwidth = 0.09;
nu        = [];     % [] = estimated from the data; or fix it, e.g. nu = 5
n_grid    = 200;    % number of estimation points (Inf = every observation)

%% Load and Prepare Data
fprintf('Loading data from: %s\n', file_path);
[~, ~, ext] = fileparts(file_path);
if strcmpi(ext, '.txt')        % tab-separated text, dates such as Mar 31 2023
    data = readtable(file_path, 'FileType', 'text', 'Delimiter', '\t', ...
        'VariableNamingRule', 'preserve', 'DatetimeType', 'text');
else
    data = readtable(file_path, 'VariableNamingRule', 'preserve');
end
names = data.Properties.VariableNames;

date_col = find(strcmpi(names, 'Date'), 1);
price_col = [];
candidates = {'Close', 'Adj Close', 'Price', 'Close/Last', 'SP500'};
for k = 1:numel(candidates)
    price_col = find(strcmpi(names, candidates{k}), 1);
    if ~isempty(price_col), break; end
end
if isempty(price_col)          % e.g. 'SP500 Close (interpolated)'
    price_col = find(contains(lower(names), {'close', 'price'}), 1);
end
if isempty(date_col) || isempty(price_col)
    error('Date or price column not found. Columns: %s', strjoin(names, ', '));
end
fprintf('Price column used: %s\n', names{price_col});

% Dates
dates_raw = data{:, date_col};
if isdatetime(dates_raw)
    dates_all = dates_raw;
elseif isnumeric(dates_raw)
    dates_all = datetime(dates_raw, 'ConvertFrom', 'excel');
else
    formats = {'MMM dd yyyy', 'MMM dd, yyyy', 'MM/dd/yyyy', 'yyyy-MM-dd', 'dd/MM/yyyy'};
    dates_all = [];
    for k = 1:numel(formats)
        try
            d = datetime(dates_raw, 'InputFormat', formats{k}, 'Locale', 'en_US');
            if all(~isnat(d)), dates_all = d; break; end
        catch
        end
    end
    if isempty(dates_all), error('Unknown date format.'); end
end

% Prices
close_prices = data{:, price_col};
if ~isnumeric(close_prices)
    close_prices = str2double(erase(string(close_prices), [",", "$"]));
end

valid = ~isnan(close_prices) & close_prices > 0 & ~isnat(dates_all);
dates_all = dates_all(valid);
close_prices = close_prices(valid);
[dates_all, order] = sort(dates_all);
close_prices = close_prices(order);

% Log returns in percent (improves the numerical optimization)
log_ret = 100 * diff(log(close_prices));
dates = dates_all(2:end);
n = length(log_ret);
fprintf('Number of returns: %d (%s to %s)\n', n, char(dates(1)), char(dates(end)));
fprintf('Returns (%%): mean=%.4f, std=%.4f, kurtosis=%.2f\n', mean(log_ret), ...
    std(log_ret), mean((log_ret - mean(log_ret)).^4) / var(log_ret, 1)^2);

%% Degrees of freedom (constant-parameter GARCH-t on the full sample)
if isempty(nu)
    q = @(z) [exp(z(1)); 0.999*exp(z(2:3))/(1 + sum(exp(z(2:3))))];
    obj = @(z) garch_t_log_likelihood(q(z(1:3)), log_ret, [], 2.05 + exp(z(4))) / n;
    z0 = [log(0.05*var(log_ret)); log(0.08/0.039); log(0.88/0.039); log(5)];
    opts = optimset('Display', 'off', 'MaxIter', 3000, 'MaxFunEvals', 5000);
    z_hat = fminsearch(obj, z0, opts);
    nu = 2.05 + exp(z_hat(4));
    fprintf('Estimated degrees of freedom: nu = %.2f\n', nu);
end

%% Kernel Functions
kernels = {'Epanechnikov', 'Uniform', 'Gaussian'};
kernel_funcs = {@(u) 0.75 * (1 - u.^2) .* (abs(u) <= 1), ...
                @(u) 0.5 * (abs(u) <= 1), ...
                @(u) exp(-0.5 * u.^2) / sqrt(2 * pi)};
styles = {'b-', 'r--', 'g-.'};

%% Estimation
omega = zeros(n, 3); alpha = zeros(n, 3); beta = zeros(n, 3);
for k = 1:3
    fprintf('Estimating with %s kernel...\n', kernels{k});
    [omega(:,k), alpha(:,k), beta(:,k)] = ...
        estimate_tvgarch_t(log_ret, kernel_funcs{k}, bandwidth, nu, n_grid);
end
persistence = alpha + beta;

% Conditional volatility (%), one column per kernel
volatility = zeros(n, 3);
volatility(1,:) = std(log_ret);
for t = 2:n
    volatility(t,:) = sqrt(omega(t,:) + alpha(t,:) * log_ret(t-1)^2 ...
                           + beta(t,:) .* volatility(t-1,:).^2);
end

%% Parameter plots
figure('Position', [100, 100, 1400, 900]);
sgtitle('Time-Varying GARCH(1,1)-t Parameters - S&P 500', 'FontSize', 16);
series = {omega, alpha, beta, persistence};
titles = {'Omega (Constant)', 'Alpha (ARCH)', 'Beta (GARCH)', 'Alpha + Beta (Persistence)'};
for j = 1:4
    subplot(3, 2, j); hold on;
    for k = 1:3
        plot(dates, series{j}(:,k), styles{k}, 'LineWidth', 2);
    end
    title(titles{j}); ylabel('Parameter Value'); xtickangle(45);
    if j == 4, yline(1, 'k:', 'Stationarity Bound'); end
    legend(kernels, 'Location', 'best');
end
subplot(3, 2, 5);
plot(dates, log_ret, 'k-');
title('S&P 500 Log Returns (%)'); xlabel('Date'); xtickangle(45);
subplot(3, 2, 6);
plot(dates, volatility(:,1), 'b-');
title('Conditional Volatility (Epanechnikov)'); xlabel('Date'); xtickangle(45);
saveas(gcf, fullfile(out_dir, 'SP500_parameters.png'));

%% Diagnostic plots
figure('Position', [100, 100, 1200, 800]);
subplot(2, 2, 1);
histogram(log_ret, 50, 'Normalization', 'pdf'); hold on;
% Gaussian and Student-t densities fitted to the returns (maximum likelihood)
m_g = mean(log_ret); s_g = std(log_ret, 1);
t_pdf = @(x, m, sd, v) exp(gammaln((v+1)/2) - gammaln(v/2) - 0.5*log((v-2)*pi) ...
        - log(sd) - ((v+1)/2)*log1p((x - m).^2 ./ ((v-2)*sd^2)));
obj = @(z) -sum(log(t_pdf(log_ret, z(1), exp(z(2)), 2.05 + exp(z(3)))));
opts = optimset('Display', 'off', 'MaxIter', 3000, 'MaxFunEvals', 5000);
z_t = fminsearch(obj, [median(log_ret); log(s_g); log(3)], opts);
nu_ret = 2.05 + exp(z_t(3));
xx = linspace(min(log_ret), max(log_ret), 1000)';
plot(xx, exp(-0.5*((xx - m_g)/s_g).^2) / (s_g*sqrt(2*pi)), 'r--', 'LineWidth', 1.8);
plot(xx, t_pdf(xx, z_t(1), exp(z_t(2)), nu_ret), 'k-', 'LineWidth', 1.8);
legend('Returns', 'Gaussian', sprintf('Student-t (nu = %.2f)', nu_ret), 'Location', 'best');
title('Distribution of Log Returns'); xlabel('Log Return (%)'); ylabel('Density');
subplot(2, 2, 2);
plot(dates, cumsum(log_ret), 'b-');
title('Cumulative Log Returns (%)'); xlabel('Date');
acf_data = {log_ret, log_ret.^2};
acf_titles = {'ACF of Returns', 'ACF of Squared Returns'};
for j = 1:2
    y = acf_data{j} - mean(acf_data{j});
    r = zeros(20, 1);
    for lag = 1:20
        r(lag) = sum(y(1+lag:end) .* y(1:end-lag)) / sum(y.^2);
    end
    subplot(2, 2, 2+j);
    stem(1:20, r, 'filled'); hold on;
    yline(1.96/sqrt(n), 'r--'); yline(-1.96/sqrt(n), 'r--');
    title(acf_titles{j}); xlabel('Lag');
end
saveas(gcf, fullfile(out_dir, 'SP500_diagnostics.png'));

%% Volatility vs absolute returns
figure('Position', [200, 200, 1400, 700]); hold on;
plot(dates, abs(log_ret), '-', 'Color', [0.6 0.6 0.6], 'DisplayName', '|Log Returns|');
vol_colors = {'r', 'g', 'm'};
for k = 1:3
    plot(dates, volatility(:,k), styles{k}, 'Color', vol_colors{k}, 'LineWidth', 1.8, ...
        'DisplayName', ['Volatility (' kernels{k} ')']);
end
ylabel('Percent'); ylim([0, max([abs(log_ret); volatility(:)]) * 1.05]);
title('S&P 500: Absolute Log Returns vs Conditional Volatility (3 Kernels)');
xlabel('Date'); xtickformat('yyyy-MM'); xtickangle(45);
legend('Location', 'best', 'NumColumns', 2); grid on;
saveas(gcf, fullfile(out_dir, 'SP500_volatility.png'));

%% Summary statistics
fprintf('\n%s\nSUMMARY STATISTICS (nu = %.2f)\n%s\n', repmat('=',1,50), nu, repmat('=',1,50));
for k = 1:3
    fprintf('\n%s Kernel:\n', kernels{k});
    fprintf('  Omega:      Mean = %.6f, Std = %.6f\n', mean(omega(:,k)), std(omega(:,k)));
    fprintf('  Alpha:      Mean = %.6f, Std = %.6f\n', mean(alpha(:,k)), std(alpha(:,k)));
    fprintf('  Beta:       Mean = %.6f, Std = %.6f\n', mean(beta(:,k)), std(beta(:,k)));
    fprintf('  Alpha+Beta: Mean = %.6f, Std = %.6f\n', mean(persistence(:,k)), std(persistence(:,k)));
    fprintf('  Volatility: Mean = %.6f\n', mean(volatility(:,k)));
end
fprintf('\nCorrelation between |returns| and volatility:\n');
for k = 1:3
    R = corrcoef(abs(log_ret), volatility(:,k));
    fprintf('  %-13s %.4f\n', kernels{k}, R(1,2));
end
fprintf('\nVolatility correlations between kernels:\n');
disp(array2table(corrcoef(volatility), 'VariableNames', kernels, 'RowNames', kernels));

%% AIC: tvGARCH-t (three kernels) versus constant-parameter GARCH-t
% Effective number of parameters of the local estimator: 3 * R(K) / bandwidth,
% where R(K) is the integral of K^2. nu is common to all models.
c = gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*log((nu-2)*pi);
t_loglik = @(s2) sum(c - 0.5*log(s2) - ((nu+1)/2)*log1p(log_ret.^2 ./ ((nu-2)*s2)));

q = @(z) [exp(z(1)); 0.999*exp(z(2:3))/(1 + sum(exp(z(2:3))))];
obj = @(z) garch_t_log_likelihood(q(z), log_ret, [], nu) / n;
opts = optimset('Display', 'off', 'MaxIter', 3000, 'MaxFunEvals', 5000, ...
                'TolX', 1e-6, 'TolFun', 1e-9);
z_hat = fminsearch(obj, [log(0.05*var(log_ret)); log(0.08/0.039); log(0.88/0.039)], opts);
theta_global = q(z_hat);

R_K = [3/5; 1/2; 1/(2*sqrt(pi))];       % Epanechnikov, Uniform, Gaussian
logL = zeros(4,1);
n_par = [3*R_K/bandwidth; 3];
for k = 1:3
    logL(k) = t_loglik(volatility(:,k).^2);
end
logL(4) = -garch_t_log_likelihood(theta_global, log_ret, [], nu);
AIC = -2*logL + 2*n_par;

Model = {'tvGARCH-t Epanechnikov'; 'tvGARCH-t Uniform'; ...
         'tvGARCH-t Gaussian'; 'GARCH-t (constant)'};
aic_table = table(Model, logL, n_par, AIC, AIC - AIC(4), ...
    'VariableNames', {'Model', 'LogLik', 'NumParams', 'AIC', 'Delta_vs_GARCH'});
fprintf('\nAIC comparison (lower is better):\n');
disp(aic_table);
writetable(aic_table, fullfile(out_dir, 'SP500_AIC.csv'));

%% Save results
results_table = table(dates, log_ret);
for k = 1:3
    s = kernels{k};
    results_table.(['volatility_' s])  = volatility(:,k);
    results_table.(['omega_' s])       = omega(:,k);
    results_table.(['alpha_' s])       = alpha(:,k);
    results_table.(['beta_' s])        = beta(:,k);
    results_table.(['persistence_' s]) = persistence(:,k);
end
writetable(results_table, fullfile(out_dir, 'SP500_TVGARCH_results.csv'));
save(fullfile(out_dir, 'SP500_TVGARCH_results.mat'), 'results_table', 'nu', 'bandwidth');
fprintf('\nResults saved in: %s\n', out_dir);
