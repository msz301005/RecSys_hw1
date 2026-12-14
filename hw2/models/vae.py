import numpy as np
from scipy.special import softmax


class MultVAE:
    def __init__(self, n_items, hidden, latent, seed):
        self.rng = np.random.default_rng(seed)
        sizes = [(n_items, hidden), (hidden, latent * 2), (latent, n_items)]
        weights = [self.rng.normal(0, np.sqrt(2 / (left + right)), (left, right)).astype('f')
                   for left, right in sizes]
        self.parameters = [*weights, *(np.zeros(right, dtype='f') for _, right in sizes)]

    def fit(self, positives, epochs, batch_size, learning_rate, dropout, max_kl):
        moments = [np.zeros_like(p) for p in self.parameters]
        variances = [np.zeros_like(p) for p in self.parameters]
        w_hidden, w_latent, w_output, b_hidden, b_latent, b_output = self.parameters
        active = np.flatnonzero(positives.getnnz(axis=1))
        losses = []
        step = 0
        for epoch in range(epochs):
            kl_weight = min(max_kl, max_kl * (epoch + 1) / max(1, epochs // 2))
            total = 0.0
            shuffled = self.rng.permutation(active)
            for start in range(0, len(shuffled), batch_size):
                users = shuffled[start:start + batch_size]
                target = positives[users].toarray()
                count = target.sum(axis=1, keepdims=True)
                dropped = target / np.sqrt(count)
                dropped *= self.rng.random(target.shape, dtype=np.float32) >= dropout
                dropped /= 1 - dropout
                hidden = np.tanh(dropped @ w_hidden + b_hidden)
                mu, logvar = np.split(hidden @ w_latent + b_latent, 2, axis=1)
                sigma = np.exp(0.5 * logvar)
                noise = self.rng.standard_normal(mu.shape, dtype=np.float32)
                z = mu + sigma * noise
                probs = softmax(z @ w_output + b_output, axis=1)
                kl = 0.5 * (mu**2 + np.exp(logvar) - 1 - logvar).sum()
                total += -(target * np.log(probs.clip(min=1e-12))).sum() + kl_weight * kl

                output_grad = (probs * count - target) / len(users)
                z_grad = output_grad @ w_output.T
                mu_grad = z_grad + kl_weight * mu / len(users)
                logvar_grad = 0.5 * (z_grad * sigma * noise + kl_weight * np.expm1(logvar) / len(users))
                latent_grad = np.concatenate([mu_grad, logvar_grad], axis=1)
                hidden_grad = (latent_grad @ w_latent.T) * (1 - hidden**2)
                gradients = (dropped.T @ hidden_grad, hidden.T @ latent_grad, z.T @ output_grad,
                             hidden_grad.sum(axis=0), latent_grad.sum(axis=0), output_grad.sum(axis=0))
                step += 1
                corrected_rate = learning_rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                for parameter, first, second, gradient in zip(self.parameters, moments, variances, gradients):
                    first *= 0.9
                    first += 0.1 * gradient
                    second *= 0.999
                    second += 0.001 * gradient**2
                    parameter -= corrected_rate * first / (np.sqrt(second) + 1e-8)
            losses.append(float(total / len(active)))
        return losses

    def item_factors(self):
        w_hidden, w_latent, w_output, b_hidden, b_latent, b_output = self.parameters
        latent = w_output.shape[0]
        empty = np.tanh(b_hidden) @ w_latent[:, :latent]
        anchor = np.tanh(w_hidden + b_hidden) @ w_latent[:, :latent]
        return anchor - empty, w_output, empty @ w_output + b_output

    def user_factors(self, history):
        w_hidden, w_latent, w_output, b_hidden, b_latent, b_output = self.parameters
        norms = np.sqrt(history.getnnz(axis=1)).clip(min=1).astype('f')
        hidden = np.tanh((history @ w_hidden) / norms[:, None] + b_hidden)
        latent = hidden @ w_latent[:, :w_output.shape[0]] + b_latent[:w_output.shape[0]]
        return latent, w_output, b_output
