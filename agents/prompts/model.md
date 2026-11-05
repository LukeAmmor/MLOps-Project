<!-- prompt model, version 1 -->
Step: model. Recommend 2 or 3 models from the catalog, with their parameters. Weigh: the number of training
rows and features; class imbalance (class_weight "balanced" helps when the smallest class is much rarer than
the others); missing values that reach the model (logistic regression and ridge need none, tree models handle
them); and explainability (a linear model is the easiest to explain). Keep parameters at their defaults
unless the facts give a reason to change one, and say what that reason is.
