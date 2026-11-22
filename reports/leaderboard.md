# Tuning leaderboard (sorted by class-1 F1)

|   iteration | run_name                     | run_id                           | model              | strategy   |   precision_1 |   recall_1 |      f1_1 |      C | class_weight   | scaler         |
|------------:|:-----------------------------|:---------------------------------|:-------------------|:-----------|--------------:|-----------:|----------:|-------:|:---------------|:---------------|
|           2 | iter2-logreg_C0.01_wbalanced | 68d9e34a9c7748aab9673fb049073b40 | LogisticRegression | nan        |     0.535909  |  0.949275  | 0.685067  |   0.01 | balanced       | StandardScaler |
|           2 | iter2-logreg_C1.0_wbalanced  | a0ab0e7cad774080a2479061f7e52397 | LogisticRegression | nan        |     0.535147  |  0.950081  | 0.684653  |   1    | balanced       | StandardScaler |
|           2 | iter2-logreg_C0.1_wbalanced  | 5e166e43688047eeadb5e788993c5cd1 | LogisticRegression | nan        |     0.535147  |  0.950081  | 0.684653  |   0.1  | balanced       | StandardScaler |
|           2 | iter2-logreg_C10.0_wbalanced | a9e843847e6d42778cd0608f8b33a9f9 | LogisticRegression | nan        |     0.535147  |  0.950081  | 0.684653  |  10    | balanced       | StandardScaler |
|           1 | iter1-logreg_C0.1_wbalanced  | c8df8d3c0bb34d89b96dc993e0862f6a | LogisticRegression | nan        |     0.497143  |  0.966667  | 0.656604  |   0.1  | balanced       | StandardScaler |
|           1 | iter1-logreg_C1.0_wbalanced  | 6dc59cb4812f4080a40e705667153e59 | LogisticRegression | nan        |     0.497143  |  0.966667  | 0.656604  |   1    | balanced       | StandardScaler |
|           1 | iter1-logreg_C0.01_wbalanced | 6d4fbe7d64934d37a1ca3b794fe562cd | LogisticRegression | nan        |     0.497848  |  0.963889  | 0.656575  |   0.01 | balanced       | StandardScaler |
|           1 | iter1-logreg_C10.0_wbalanced | 8a73de81ef474e9e9dcc48db6adadd59 | LogisticRegression | nan        |     0.496434  |  0.966667  | 0.655985  |  10    | balanced       | StandardScaler |
|           1 | iter1-logreg_C1.0_wNone      | afe5781b1c164c24bbf822503083ed3e | LogisticRegression | nan        |     0.699301  |  0.555556  | 0.619195  |   1    |                | StandardScaler |
|           1 | iter1-logreg_C10.0_wNone     | 8dc342ad5278459ab4fc60fe791931a5 | LogisticRegression | nan        |     0.699301  |  0.555556  | 0.619195  |  10    |                | StandardScaler |
|           1 | iter1-logreg_C0.1_wNone      | b6b06521d3204f8cba4d8fe0bf3d47f9 | LogisticRegression | nan        |     0.698582  |  0.547222  | 0.613707  |   0.1  |                | StandardScaler |
|           2 | iter2-logreg_C1.0_wNone      | de61874b0c79498c9a9f814b7d6aa360 | LogisticRegression | nan        |     0.713043  |  0.52818   | 0.606846  |   1    |                | StandardScaler |
|           2 | iter2-logreg_C10.0_wNone     | 0aac6eae6f1d4e08b4b26de14a86bd48 | LogisticRegression | nan        |     0.711957  |  0.527375  | 0.60592   |  10    |                | StandardScaler |
|           2 | iter2-logreg_C0.1_wNone      | b8ecac4b16c5410fadbab518c1373b8b | LogisticRegression | nan        |     0.712882  |  0.525765  | 0.60519   |   0.1  |                | StandardScaler |
|           1 | iter1-logreg_C0.01_wNone     | adc3213053aa4e8da6c1d335f401c912 | LogisticRegression | nan        |     0.707865  |  0.525     | 0.602871  |   0.01 |                | StandardScaler |
|           2 | iter2-logreg_C0.01_wNone     | d7faff4e31ef4e4981ed06d208fe421d | LogisticRegression | nan        |     0.716518  |  0.516908  | 0.600561  |   0.01 |                | StandardScaler |
|           2 | iter2-dummy                  | afdbe79ad10f4d2597b1fe98088d92f3 | DummyClassifier    | stratified |     0.0609003 |  0.0555556 | 0.0581053 | nan    | nan            | nan            |
|           1 | iter1-dummy                  | 3348f930fac24e8e8a7fc73682af37a5 | DummyClassifier    | stratified |     0.0318091 |  0.0444444 | 0.03708   | nan    | nan            | nan            |

Promoted: run `68d9e34a9c7748aab9673fb049073b40` -> `overheat-predictor` v1 @`champion`
