import json

import torch
from torch import nn


def pytorch_exercises() -> dict:
    torch.manual_seed(42)
    X = torch.randn((64, 17), dtype=torch.float32)
    linear = nn.Linear(17, 128)
    x = torch.tensor(2., requires_grad=True)
    y = torch.tensor(4., requires_grad=True)
    (x.square() * y + 3 * y).backward()
    first = [x.grad.item(), y.grad.item()]
    (x.square() * y + 3 * y).backward()
    second = [x.grad.item(), y.grad.item()]
    dropout = nn.Dropout(0.2)
    a, b = dropout(X), dropout(X)
    dropout.eval()
    eval_a, eval_b = dropout(X), dropout(X)
    norm = nn.BatchNorm1d(3)
    batch = torch.tensor([[1., 4., 7.], [3., 8., 11.]])
    running_before = norm.running_mean.clone()
    train_output = norm(batch)
    running_after = norm.running_mean.clone()
    variance_after = norm.running_var.clone()
    norm.eval()
    eval_output = norm(batch)
    result = {
        "features_shape": list(X.shape), "features_dtype": str(X.dtype), "linear_shape": list(linear(X).shape),
        "analytic_derivatives": [16., 7.], "autograd_derivatives": first, "accumulated_derivatives": second,
        "dropout_train_equal": torch.equal(a, b), "dropout_eval_equal": torch.equal(eval_a, eval_b),
        "dropout_eval_identity": torch.equal(eval_a, X),
        "batchnorm_running_mean_before": running_before.tolist(), "batchnorm_running_mean_after": running_after.tolist(),
        "batchnorm_running_var_after": variance_after.tolist(), "batchnorm_train_mean": train_output.mean(0).tolist(),
        "batchnorm_eval_mean": eval_output.mean(0).tolist(),
        "batchnorm_eval_statistics_unchanged": torch.equal(running_after, norm.running_mean)
                                             and torch.equal(variance_after, norm.running_var),
    }
    if max(abs(a - b) for a, b in zip(first, result["analytic_derivatives"], strict=True)) > 1e-6:
        raise ArithmeticError("Ручной расчёт производных расходится с Autograd")
    return result


if __name__ == "__main__":
    print(json.dumps(pytorch_exercises(), ensure_ascii=False, indent=2))
