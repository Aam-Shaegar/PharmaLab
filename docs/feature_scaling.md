# Масштабирование признаков

Для моделей, чувствительных к масштабу признаков, среднее и стандартное отклонение каждого из 17 дескрипторов оцениваются на Train. Строки всех трёх выборок преобразуются по формуле `z = (x − μ_train) / σ_train`. При кросс-валидации преобразование обучается заново внутри каждого обучающего фолда. Деревья решений и основанные на них ансамбли обычно работают с исходным масштабом.

В `combined` дескрипторы занимают первые 17 столбцов. Для них можно настроить `ColumnTransformer` с `StandardScaler` и `slice(0, 17)`. Остальные 2 048 столбцов передаются через `remainder="passthrough"`, чтобы сохранить биты Morgan. Целевую переменную передают в исходных единицах LogS. Загрузчик возвращает исходные массивы для всех трёх выборок.

## Эксперимент на искусственных данных

В первом столбце находится числовой признак, во втором — бит. Для воспроизведения примера нужна библиотека `scikit-learn==1.9.1`.

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

train = np.array([[1., 1.], [3., 0.]])
validation = np.array([[10., 0.], [14., 1.]])

columns = ColumnTransformer([("descriptor", StandardScaler(), [0])], remainder="passthrough")
pipeline = Pipeline([("columns", columns)])
pipeline.fit(train)
fitted = pipeline.named_steps["columns"].named_transformers_["descriptor"]
print(fitted.mean_, fitted.scale_)
print(pipeline.transform(validation))

validation_scaler = StandardScaler().fit(validation[:, :1])
print(validation_scaler.mean_, validation_scaler.scale_)
print(validation_scaler.transform(validation[:, :1]))
```

| Источник параметров | Среднее | Стандартное отклонение | Преобразованные значения Validation |
| --- | ---: | ---: | --- |
| Train | 2 | 1 | 8 и 12 |
| Validation | 12 | 2 | −1 и 1 |

Обучение на Validation центрирует контрольные объекты относительно их собственного среднего. В примере это скрывает сдвиг распределения относительно Train. При использовании обученного на Train конвейера значения 8 и 12 отражают этот сдвиг, а биты сохраняют значения 0 и 1. [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) · [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html) · [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
