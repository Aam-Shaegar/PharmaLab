def suggest_parameters(trial, model_name: str) -> dict:
    integer, real, choice = trial.suggest_int, trial.suggest_float, trial.suggest_categorical
    if model_name == "ridge":
        return {"alpha": real("alpha", 1e-4, 1e3, log=True)}
    if model_name in ("lasso", "elastic_net"):
        params = {"alpha": real("alpha", 1e-5, 1., log=True)}
        if model_name == "elastic_net":
            params["l1_ratio"] = real("l1_ratio", .05, .95)
        return params
    if model_name in ("knn", "tanimoto_knn"):
        params = {"n_neighbors": integer("n_neighbors", 1, 30)}
        if model_name == "tanimoto_knn":
            params["similarity_power"] = real("similarity_power", 0., 5.)
        else:
            params.update(weights=choice("weights", ["uniform", "distance"]), p=integer("p", 1, 2),
                          metric="minkowski")
        return params
    if model_name == "svr":
        return {"C": real("C", .1, 1000., log=True), "epsilon": real("epsilon", .01, .5, log=True),
                "gamma": real("gamma", 1e-5, 1., log=True)}
    if model_name in ("random_forest", "extra_trees"):
        return {"n_estimators": integer("n_estimators", 200, 800, step=100),
                "max_depth": integer("max_depth", 8, 40, step=4),
                "min_samples_leaf": integer("min_samples_leaf", 1, 10),
                "min_samples_split": integer("min_samples_split", 2, 20),
                "max_features": real("max_features", .1, 1.), "bootstrap": choice("bootstrap", [True, False])}
    if model_name == "gradient_boosting":
        return {"n_estimators": integer("n_estimators", 100, 800), "learning_rate": real("learning_rate", .005, .2, log=True),
                "max_depth": integer("max_depth", 2, 6), "min_samples_leaf": integer("min_samples_leaf", 1, 20),
                "subsample": real("subsample", .5, 1.), "loss": choice("loss", ["squared_error", "huber"])}
    if model_name == "catboost":
        return {"iterations": integer("iterations", 200, 1000), "depth": integer("depth", 4, 8),
                "learning_rate": real("learning_rate", .005, .2, log=True),
                "l2_leaf_reg": real("l2_leaf_reg", .1, 30., log=True), "random_strength": real("random_strength", 0., 5.),
                "bagging_temperature": real("bagging_temperature", 0., 2.), "bootstrap_type": "Bayesian"}
    if model_name in ("xgboost", "lightgbm"):
        params = {"n_estimators": integer("n_estimators", 200, 1000), "learning_rate": real("learning_rate", .005, .2, log=True),
                  "max_depth": integer("max_depth", 3, 8) if model_name == "xgboost" else integer("max_depth", 3, 10),
                  "subsample": real("subsample", .5, 1.), "colsample_bytree": real("colsample_bytree", .3, 1.),
                  "reg_alpha": real("reg_alpha", 1e-6, 10., log=True), "reg_lambda": real("reg_lambda", 1e-4, 100., log=True)}
        if model_name == "xgboost":
            params.update(min_child_weight=real("min_child_weight", 1., 15.), gamma=real("gamma", 0., 5.))
        else:
            params.update(num_leaves=integer("num_leaves", 8, min(127, 2**params["max_depth"])),
                          min_child_samples=integer("min_child_samples", 5, 60), subsample_freq=1)
        return params
    if model_name in ("mlp_small", "mlp_medium", "mlp_large", "mlp"):
        params = {"learning_rate": real("learning_rate", .0001, .005, log=True),
                  "weight_decay": real("weight_decay", 1e-6, .01, log=True), "dropout": real("dropout", 0., .5),
                  "batch_size": choice("batch_size", [32, 64, 128, 256]),
                  "activation": choice("activation", ["relu", "leaky_relu", "gelu"]), "loss": choice("loss", ["mse", "huber"])}
        if params["loss"] == "huber":
            params["huber_delta"] = real("huber_delta", .5, 2.)
        return params
    raise ValueError(f"Нет пространства поиска для {model_name}")
