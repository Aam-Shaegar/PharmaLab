def atom_sensitivity(model, graph):
    from ..gnn.analysis_explanations import input_times_gradient

    _, scores = input_times_gradient(model, graph)
    return {
        "method": "input_times_gradient",
        "contributions": [
            {"feature": f"atom:{index}", "value": float(score)}
            for index, score in enumerate(scores)
        ],
        "interpretation": "Чувствительность прогноза по атомам в каноническом порядке. "
        "Сумма модулей произведений входных признаков и градиентов показывает "
        "локальную чувствительность и не устанавливает причинность.",
    }
