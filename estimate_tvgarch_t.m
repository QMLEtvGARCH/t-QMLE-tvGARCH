function [omega_hat, alpha_hat, beta_hat] = estimate_tvgarch_t(returns, kernel_func, bandwidth, nu, n_grid)
% Local Student-t QMLE of tvGARCH(1,1). The parameters are estimated at
% n_grid points and linearly interpolated to all observations.
% Set n_grid = length(returns) to estimate at every observation.
    returns = returns(:);
    n = length(returns);
    t_grid = linspace(0, 1, n)';
    idx = unique(round(linspace(1, n, min(n_grid, n))))';

    start = encode_params([0.05*var(returns); 0.08; 0.88]);
    previous = start;
    est = zeros(length(idx), 3);
    options = optimset('Display', 'off', 'MaxIter', 1000, ...
                       'MaxFunEvals', 2000, 'TolX', 1e-5, 'TolFun', 1e-7);

    for i = 1:length(idx)
        w = kernel_func((t_grid - t_grid(idx(i))) / bandwidth);
        w = w / sum(w);
        obj = @(z) garch_t_log_likelihood(decode_params(z), returns, w, nu);

        % Previous solution and a fresh start: keep the better one
        [z1, f1] = fminsearch(obj, previous, options);
        [z2, f2] = fminsearch(obj, start, options);
        if f2 < f1, z1 = z2; end
        previous = z1;
        est(i, :) = decode_params(z1)';

        if mod(i, 50) == 0
            fprintf('  Progress: %d/%d\n', i, length(idx));
        end
    end

    omega_hat = interp1(t_grid(idx), est(:,1), t_grid, 'linear');
    alpha_hat = interp1(t_grid(idx), est(:,2), t_grid, 'linear');
    beta_hat  = interp1(t_grid(idx), est(:,3), t_grid, 'linear');
end

function z = encode_params(p)
    rest = 0.999 - p(2) - p(3);
    z = [log(p(1)); log(p(2)/rest); log(p(3)/rest)];
end

function p = decode_params(z)
% omega > 0, alpha > 0, beta > 0, alpha + beta < 0.999
    a = exp(min(max(z(2:3), -25), 25));
    p = [exp(min(max(z(1), -25), 10)); 0.999 * a / (1 + sum(a))];
end
