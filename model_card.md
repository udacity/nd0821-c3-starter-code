# Model Card

## Model Details

This model is a binary classifier that predicts whether a person's annual income is above $50,000 (`>50K`) or not (`<=50K`) based on census attributes. It is a scikit-learn (1.9) `RandomForestClassifier` with 100 trees, `min_samples_leaf=5` and `random_state=42`; all other hyperparameters use the scikit-learn defaults. The `min_samples_leaf` setting was chosen to keep the saved model small and it gave a slightly higher F1 score than the default setting. Categorical features are one-hot encoded with a `OneHotEncoder` that ignores unknown categories, numeric features are used without scaling, and the label is encoded with a `LabelBinarizer`. The model, encoder and label binarizer are saved in `model/` and are created by `starter/train_model.py`. The model was developed in November 2026 as part of the Udacity "Deploying a Scalable ML Pipeline with FastAPI" project.

## Intended Use

The model is intended for educational purposes: it demonstrates how to train, evaluate, test and deploy a machine learning model behind a REST API. It may be used to explore how income predictions vary across demographic groups. It is not intended for real decisions about individuals, such as hiring, lending, insurance, housing or eligibility for benefits.

## Training Data

The model was trained on the Census Income ("Adult") dataset from the UCI Machine Learning Repository, which was extracted from the 1994 US Census database (https://archive.ics.uci.edu/dataset/20/census+income). The provided file `data/census.csv` has 32,561 rows and 15 columns: 6 numeric features (age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week), 8 categorical features (workclass, education, marital-status, occupation, relationship, race, sex, native-country) and the label `salary`. The raw file contains a space after every comma; these spaces are stripped when the data is loaded, and no other cleaning was done. Missing values are recorded as `?` in workclass, occupation and native-country (2,399 rows) and are kept as their own category. The data was split into 80% training data (26,048 rows) and 20% test data (6,513 rows), stratified by the label so that both sets have the same share of high-income people.

## Evaluation Data

The model was evaluated on the 20% test split described above, which was not used for training or for fitting the encoders. About 24.1% of the test rows have the label `>50K`, the same share as in the full dataset. In addition to the overall evaluation, the test data was sliced by every value of each categorical feature (101 slices), and the metrics for each slice are saved in `slice_output.txt`.

## Metrics

The model is evaluated with precision, recall and F1 score, treating `>50K` as the positive class. Precision is the share of people predicted to earn more than $50K who actually do, recall is the share of people earning more than $50K whom the model finds, and F1 is the harmonic mean of the two. Accuracy is not reported because the classes are imbalanced (about 76% of people earn `<=50K`), so a model that always predicts `<=50K` would already reach 76% accuracy.

On the test set, the model achieves the following performance:

| Metric    | Value  |
|-----------|--------|
| Precision | 0.7847 |
| Recall    | 0.6135 |
| F1 score  | 0.6886 |

The model is therefore fairly reliable when it predicts a high income, but it misses about 39% of the people who actually earn more than $50K.

Performance differs across slices of the data. For example, the F1 score is 0.6920 for men and 0.6683 for women, and 0.6937 for White people compared with 0.6447 for Black people and 0.4615 for American Indian or Eskimo people. Performance is much higher for people with advanced education (F1 of 0.8723 for Masters and 0.8475 for Prof-school) than for people with little formal education (F1 of 0.2353 for 10th grade) or for the "Own-child" relationship group (F1 of 0.1176). The full list of slice metrics is in `slice_output.txt`.

## Ethical Considerations

The dataset includes sensitive attributes such as race, sex, marital status and native country, and the model uses them directly as features. Its predictions therefore reflect income differences that existed between these groups in 1994, including differences caused by discrimination, and using the model to make decisions could reinforce those inequalities. The groups are also unevenly represented: about 85% of the people are White, 67% are male and 90% were born in the United States, so the model has much less data to learn from for other groups. This shows up in the lower recall for women (0.5429 compared with 0.6266 for men) and for Black people (0.5269 compared with 0.6199 for White people), which means that high earners in these groups are more often missed.

## Caveats and Recommendations

The data is more than 30 years old, and incomes, occupations and the $50K threshold itself have changed a lot since 1994, so the model should not be applied to present-day populations. Metrics for small slices are unreliable: several slices contain fewer than 50 test rows (for example, the "Other" race group has 45 rows and a perfect but meaningless score of 1.0). In addition, precision is reported as 1.0 when the model predicts no positive cases for a slice (for example, the 7th-8th education slice has a precision of 1.0 and a recall of 0.0), so precision should always be read together with recall. The model's hyperparameters were not tuned systematically, and its results come from a single train-test split, so future work could use cross-validation and hyperparameter search, could evaluate whether removing or reweighting sensitive features improves fairness, and could adjust the decision threshold to trade precision for recall.
