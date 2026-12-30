function [nll, sigma2] = garch_t_log_likelihood(params, returns, weights, nu)
% Negative (weighted) log-likelihood of GARCH(1,1) with standardized
% Student-t errors (variance one), so sigma2 is the conditional variance.
    omega = params(1);
    alpha = params(2);
    beta  = params(3);
    returns = returns(:);
    n = length(returns);
   
    sigma2 = zeros(n, 1);
    sigma2(1) = var(returns);
    %sigma2(t) = omega + alpha*r(t-1)^2 + beta*sigma2(t-1)
    sigma2(2:n) = filter(1, [1 -beta], omega + alpha * returns(1:n-1).^2, ...
                         beta * sigma2(1));
   %sigma2(2:n) = omega + alpha * returns(1:n-1).^2 + beta * sigma2(1:n-1);
    c = gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*log((nu-2)*pi);
    log_lik = c - 0.5*log(sigma2) ...
              - ((nu+1)/2) * log1p(returns.^2 ./ ((nu-2)*sigma2));

    if ~isempty(weights)
        log_lik = weights(:) .* log_lik;
    end
    nll = -sum(log_lik);
    if ~isfinite(nll), nll = 1e10; end
end
