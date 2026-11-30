import numpy as np

from examples.pytorch_basics import pytorch_exercises


def test_six_tensor_exercises():
    results = pytorch_exercises()
    assert results["features_shape"] == [64, 17] and results["features_dtype"] == "torch.float32"
    assert results["linear_shape"] == [64, 128]
    assert results["autograd_derivatives"] == [16., 7.]
    assert results["accumulated_derivatives"] == [32., 14.]
    assert not results["dropout_train_equal"]
    assert results["dropout_eval_equal"] and results["dropout_eval_identity"]
    np.testing.assert_allclose(results["batchnorm_running_mean_after"], [0.2, 0.6, 0.9], atol=1e-6)
    assert results["batchnorm_eval_statistics_unchanged"]
