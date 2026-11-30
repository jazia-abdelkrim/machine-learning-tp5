# Lab 5 -- Feature Selection

## 1. Overview

This lab explores different **feature selection techniques** using the
Breast Cancer Wisconsin dataset. The objective is to identify relevant
features for classifying tumors as **Benign (B)** or **Malignant (M)**.

Instead of always using all 30 available features, we investigate
whether selecting a smaller subset can reduce model complexity while
maintaining or improving classification performance.

## 2. Dataset

The dataset contains numerical measurements extracted from breast mass
images.

-   **Features:** 30 numerical attributes describing characteristics
    such as radius, texture, perimeter, area, smoothness, compactness,
    concavity, symmetry, and fractal dimension.
-   **Target:** Two classes:
    -   `B`: Benign
    -   `M`: Malignant
-   **Task:** Binary classification.

## 3. Experimental Setup

We divided the dataset into training and testing sets:

-   70% for training and 30% for testing.
-   `stratify=y` to preserve the class distribution.
-   `random_state=42` to make the split reproducible.

For model evaluation during feature selection, we used **5-Fold
Stratified Cross-Validation**. Logistic Regression was used as the
classification model, with `StandardScaler` applied where appropriate.

To avoid data leakage, feature selection and scaling were placed inside
Scikit-learn Pipelines. This ensures that these steps are fitted only on
the training portion of each cross-validation fold. The test set was
kept separate for final evaluation.

## 4. Feature Selection Methods

We explored both **filter methods** and **wrapper methods**.

### A. Filter Methods

Filter methods evaluate features using statistical properties,
independently of the final learning algorithm.

#### 1. Variance Threshold

We tested thresholds of `0`, `0.01`, and `0.1`.

Variance Threshold removes features whose variance is below the chosen
threshold. It does not use the target labels.

**Note:** This method is sensitive to feature scales. A feature with low
variance is not necessarily irrelevant, and scaling can change the
effect of a variance threshold.

#### 2. Correlation Filtering

We examined correlations between features and tested thresholds of
`0.95`, `0.90`, and `0.80`.

When two features were highly correlated, we retained the one with the
stronger absolute relationship with the target.

**Observation:** This method helps reduce redundancy, especially among
measurements that describe similar properties, such as radius,
perimeter, and area.

#### 3. Univariate Feature Selection

We used two scoring methods:

-   **ANOVA F-score:** Evaluates how strongly each feature differs
    between the two target classes.
-   **Mutual Information:** Measures the statistical dependency between
    each feature and the target.

We tested the following values of `k` with `SelectKBest`:

`k = [2, 5, 10, 15, 20, 25, 30]`

**Observation:** Univariate methods evaluate each feature independently.
As a result, they may select multiple highly correlated features because
they do not directly account for redundancy between features.

### B. Wrapper Methods

Wrapper methods evaluate feature subsets using a machine learning
estimator.

We implemented:

-   **Forward Selection:** Starts with an empty subset and adds the
    feature that gives the best improvement at each step.
-   **Backward Elimination:** Starts with all features and progressively
    removes features.
-   **RFE (Recursive Feature Elimination):** Recursively removes
    features based on the estimator's feature importance.
-   **RFECV:** Uses cross-validation to determine how many features to
    retain.

Forward Selection, Backward Elimination, and RFE were configured to
retain 10 features. RFECV selected the number of features automatically.

**Observation:** Wrapper methods take the model's performance into
account, but they are generally more computationally expensive than
filter methods.

## 5. Evaluation Metrics

We compared the methods using:

  Metric               What it measures
  -------------------- ----------------------------------------------------
  Accuracy             The proportion of all predictions that are correct
  F1-score             The balance between precision and recall
  Number of features   How much the feature set was reduced
  Execution time       The computational cost of fitting and selection

For the binary F1-score, we used `pos_label="M"` because malignant
tumors were treated as the positive class.

Accuracy alone does not describe every aspect of classification
performance. In this medical classification task, it is also useful to
pay attention to the F1-score and, where available, recall for the
malignant class.

## 6. Final Model Comparison

The final comparison evaluates each pipeline on the held-out test set
after fitting the feature selection process on the training data.

Fill in the table with the actual values produced by `final_results_df`.

  --------------------------------------------------------------------------
  Method              Number of  Test accuracy  Test F1-score    Selection +
                       features                           (M)   fit time (s)
  -------------- -------------- -------------- -------------- --------------
  Baseline (all              30            ---            ---            ---
  features)                                                   

  Filter:                    21            ---            ---            ---
  Correlation                                                 

  Filter:                    25            ---            ---            ---
  SelectKBest,                                                
  F-score                                                     

  Filter:                    30            ---            ---            ---
  SelectKBest,                                                
  Mutual                                                      
  Information                                                 

  Wrapper:                   10            ---            ---            ---
  Forward                                                     
  Selection                                                   

  Wrapper:                   10            ---            ---            ---
  Backward                                                    
  Elimination                                                 

  Wrapper: RFE               10            ---            ---            ---

  Wrapper: RFECV             29            ---            ---            ---
  --------------------------------------------------------------------------

*The feature counts above reflect the selection matrix from this
experiment. Replace the dashes with the actual evaluation results.*

## 7. Feature Selection Presence Matrix

The following matrix shows which features were retained by each method.

-   `1`: The feature was selected.
-   `0`: The feature was not selected.

  -----------------------------------------------------------------------------------------------------------------------
  Feature                 Baseline   Correlation   SelectKBest    SelectKBest     Forward      Backward      RFE    RFECV
                              (all                   (F-score)        (Mutual   Selection   Elimination          
                         features)                               Information)                                    
  -------------------- ----------- ------------- ------------- -------------- ----------- ------------- -------- --------
  radius1                        1             0             1              1           1             0        0        1

  texture1                       1             1             1              1           0             1        0        1

  perimeter1                     1             0             1              1           1             0        0        1

  area1                          1             0             1              1           0             0        0        1

  smoothness1                    1             1             1              1           0             0        0        1

  compactness1                   1             1             1              1           0             0        0        1

  concavity1                     1             1             1              1           1             0        0        1

  concave_points1                1             1             1              1           0             1        1        1

  symmetry1                      1             1             1              1           0             0        0        1

  fractal_dimension1             1             1             0              1           1             0        0        1

  radius2                        1             1             1              1           0             1        1        1

  texture2                       1             1             0              1           1             1        0        1

  perimeter2                     1             0             1              1           0             0        0        1

  area2                          1             0             1              1           0             0        1        1

  smoothness2                    1             1             0              1           0             0        0        1

  compactness2                   1             1             1              1           0             1        1        1

  concavity2                     1             1             1              1           0             0        0        1

  concave_points2                1             1             1              1           1             0        0        1

  symmetry2                      1             1             0              1           0             0        0        1

  fractal_dimension2             1             1             0              1           0             0        0        1

  radius3                        1             0             1              1           1             0        1        1

  texture3                       1             1             1              1           1             1        1        1

  perimeter3                     1             1             1              1           1             0        1        1

  area3                          1             0             1              1           0             1        1        1

  smoothness3                    1             1             1              1           1             1        0        1

  compactness3                   1             1             1              1           0             0        0        1

  concavity3                     1             1             1              1           0             1        1        1

  concave_points3                1             1             1              1           0             0        1        1

  symmetry3                      1             1             1              1           0             1        0        1

  fractal_dimension3             1             1             1              1           0             0        0        0
  -----------------------------------------------------------------------------------------------------------------------

## 8. Feature Selection Results and Observations

Based on the presence matrix:

  Method                               Number of selected features
  ---------------------------------- -----------------------------
  Baseline (all features)                                       30
  Correlation Filtering                                         21
  SelectKBest (ANOVA F-score)                                   25
  SelectKBest (Mutual Information)                              30
  Forward Selection                                             10
  Backward Elimination                                          10
  RFE                                                           10
  RFECV                                                         29

### Main Observations

**Baseline:** The baseline retains all 30 features and provides a
reference point for evaluating the effect of feature selection.

**Correlation Filtering:** It retained 21 features and removed several
measurements that were highly correlated with others. This reduces
redundancy while preserving a relatively large feature subset.

**ANOVA F-score:** It retained 25 features. In this experiment, it
excluded five features: `fractal_dimension1`, `texture2`, `smoothness2`,
`symmetry2`, and `fractal_dimension2`.

**Mutual Information:** It retained all 30 features with the selected
value of `k`. Therefore, it did not reduce dimensionality in this
configuration. This does not mean that all features are equally
important; it means that all were retained.

**Forward Selection:** It retained 10 features, building the subset
progressively according to cross-validation performance.

**Backward Elimination:** It also retained 10 features, but its selected
subset differed from Forward Selection because it starts with all
features and removes them progressively.

**RFE:** It retained 10 features using the importance values provided by
Logistic Regression.

**RFECV:** It retained 29 features and removed only
`fractal_dimension3`. Under the chosen cross-validation setup and
scoring metric, the method favored keeping almost all features.

### Features Selected by Multiple Methods

Some features appeared repeatedly across the reduced feature-selection
methods:

  Feature             Number of methods selecting it
  ----------------- --------------------------------
  texture3                                         7
  concavity3                                       5
  concave_points1                                  5
  radius3                                          5
  perimeter3                                       5
  smoothness3                                      5

*Counts exclude the baseline and include the seven feature-selection
methods.*

These counts show agreement between methods, not a definitive ranking of
feature importance. A feature selected frequently is not automatically
the most predictive one.

## 9. Important Notes and Limitations

-   **Avoiding data leakage:** Feature selection and scaling were placed
    inside Pipelines so that they are fitted only on the training
    portion of each cross-validation split.
-   **Test-set separation:** The test set was reserved for final
    evaluation and should not be used to choose thresholds, values of
    `k`, or feature subsets.
-   **Reproducibility:** `random_state=42` was used where applicable to
    make experiments repeatable.
-   **Target labels:** The target labels remain strings (`B` and `M`).
    The F1-score explicitly uses `M` as the positive class.
-   **Different selection strategies:** The methods do not necessarily
    agree because they use different criteria and search strategies.
-   **Feature count is not enough:** Selecting fewer features does not
    automatically produce a better model. Test performance and
    computational cost should also be considered.
-   **Execution time:** Timing results may vary depending on the
    hardware, runtime environment, and parallel processing settings.
-   **Interpretation:** Feature selection identifies useful subsets for
    a particular dataset, estimator, and evaluation setup. It does not
    establish causal relationships.

## 10. Conclusion

This lab helped us explore how feature selection can make machine
learning models simpler and potentially more efficient. We compared
statistical filter methods with model-based wrapper methods and observed
that they can produce very different feature subsets.

Forward Selection, Backward Elimination, and RFE achieved the greatest
dimensionality reduction in this experiment by retaining only 10
features. Correlation Filtering and ANOVA also reduced the feature set,
while Mutual Information and RFECV retained nearly all or all of the
original features.

The main takeaway is that **the best feature selection method is not
necessarily the one that selects the fewest features or achieves the
highest accuracy alone**. A good choice should balance predictive
performance, F1-score for the malignant class, model simplicity, and
computational cost.
