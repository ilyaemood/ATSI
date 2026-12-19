# ATSI
# ATSI v2 — Adaptive Target-Specific Imputation

**A target-wise model-selection framework for mixed-type tabular data with missing values**  
**Release:** 2.0.0  
**Implementation:** Python, pandas, NumPy, scikit-learn  
**Status:** Research-oriented software prototype; benchmarked on synthetic data

---

## Abstract

Missing-data handling is not a one-model-fits-all problem. A predictor that is useful for estimating one variable may be irrelevant, redundant, or harmful when estimating another. ATSI (Adaptive Target-Specific Imputation) addresses this problem by fitting an independent imputation model for each selected target column. Within cross-validation folds, it ranks candidate predictors using target-specific mutual information, compares a screened feature path with a broader tree-model path, evaluates a small set of linear and tree-based estimators, and selects a model using a one-standard-error complexity preference. The selected pipeline is then refitted on all observed values of that target and used only to fill its missing cells.

ATSI is a software framework and a particular combination of established statistical and machine-learning components; it is **not** presented as a new, universally optimal estimator or as a peer-reviewed method. Its purpose is to make target-specific imputation decisions measurable, reproducible, and auditable.

> **Scope of the KNN removal:** ATSI contains no KNN imputer and no nearest-neighbor prediction candidate. One implementation detail must nevertheless be disclosed: scikit-learn's `mutual_info_classif` and `mutual_info_regression` use nearest-neighbor entropy estimators internally for continuous-variable mutual information. This is used only for univariate feature screening; it does not find neighbors, predict a target value, or impute a cell. If “no nearest-neighbor computation anywhere” is a strict requirement, the MI estimator itself must also be replaced.

## 1. Problem definition

Let the incomplete data matrix be

$$
X \in \mathbb{R}^{n\times p},
$$

where the notation is extended to allow categorical columns. Let $X_{ij}$ denote the value of feature $j$ in row $i$. Define the missingness indicator

$$
M_{ij}=\begin{cases}
1, & X_{ij}\text{ is missing},\\
0, & X_{ij}\text{ is observed}.
\end{cases}
$$

For a target column $j$, the observed-target index set is

$$
\mathcal O_j=\{i:M_{ij}=0\}.
$$

ATSI learns a target-specific prediction function from rows for which the target is observed:

$$
\widehat f_j:\; X_{i,-j}, M_{i,-j}\longrightarrow X_{ij},
\qquad i\in\mathcal O_j,
$$

where $X_{i,-j}$ denotes all eligible columns other than target $j$. A separate function is learned for every target. Therefore, the predictor set and the selected estimator for target $j$ need not match those for target $k$.

The central design rule is:

**A feature is retained for a target because it improves out-of-fold prediction for that target, not because it is globally correlated with every other feature.**

### 1.1 What ATSI estimates

For each target, ATSI estimates a conditional predictive relationship from the observed-target rows. For a numerical target this produces a real-valued prediction. For a categorical target it produces a class prediction. The output is a **single completed dataset**; it is not a posterior distribution over missing values and is not multiple imputation.

### 1.2 What ATSI does not establish

Predictive association is not causation. A high feature score does not prove that a variable causes the target, and a good imputation score does not establish that the missingness mechanism is ignorable. Domain knowledge remains necessary to exclude post-outcome variables, identifiers, proxies, and structurally inapplicable fields.

## 2. Missingness mechanisms

The missingness mechanism matters because ATSI is trained on observed target values. For a target $Y$, let $R=1$ indicate that $Y$ is missing and let $X_{obs}$ and $Y_{mis}$ denote observed and unobserved information. The conventional mechanisms are:

- **MCAR (Missing Completely At Random):**

  $$
  P(R\mid X_{obs},Y_{mis})=P(R).
  $$

- **MAR (Missing At Random):**

  $$
  P(R\mid X_{obs},Y_{mis})=P(R\mid X_{obs}).
  $$

- **MNAR (Missing Not At Random):** the probability of missingness still depends on the unobserved value or on unobserved information after conditioning on observed data.

Under suitable assumptions and adequate covariate overlap, a model fitted to observed target rows can estimate the conditional relationship under MCAR or MAR. Under MNAR, the observed data alone generally do not identify the missing-value distribution without additional assumptions, external information, or sensitivity analysis. ATSI does not infer the mechanism with certainty and does not claim to solve MNAR.

A random hide-and-predict experiment is MCAR-like. It does not by itself validate performance when real missingness is MAR or MNAR. Evaluation should mimic plausible data-collection patterns and, when MNAR is possible, include explicit sensitivity scenarios.

## 3. Target-specific feature discovery

### 3.1 Missingness-aware feature representation

For each eligible predictor column $k$, ATSI can construct a missingness indicator alongside the original value:

$$
Z_{ik}=(X_{ik},M_{ik}).
$$

The raw feature and its missingness indicator are treated as one source-feature group. This allows the model to use both the observed value and information carried by the fact that the value is absent.

Missingness indicators are enabled by default. They can be disabled through the estimator configuration. The indicator is not evidence that missingness is informative; its utility is evaluated empirically.

### 3.2 Mutual information screening

For a random variable pair $(U,V)$, mutual information is

$$
I(U;V)=\int\!\int p(u,v)
\log\frac{p(u,v)}{p(u)p(v)}\,du\,dv,
$$

with summation replacing integration for discrete variables. Equivalently,

$$
I(U;V)=H(V)-H(V\mid U).
$$

In the population, mutual information is non-negative and equals zero if and only if the variables are independent (subject to the usual measure-theoretic conditions). In finite samples, ATSI uses scikit-learn's univariate mutual-information estimators.

For target $j$ and source feature $k$, the implementation assigns the source group the score

$$
s_{jk}=\max\left\{
\widehat I(X_k;Y_j),
\widehat I(M_k;Y_j)
\right\},
$$

when missingness indicators are enabled. If they are disabled, the score is based on $\widehat I(X_k;Y_j)$ alone. The maximum is used so that a feature group can rank highly through either its observed values or its missingness pattern.

Implementation details:

- The score is computed inside the training portion of each cross-validation fold.
- Numeric predictor values are median-filled using that fold's training data solely for MI estimation.
- Numeric predictors with at most 10 observed unique values are treated as discrete for MI estimation; other numeric predictors are treated as continuous.
- Non-numeric categorical predictors are converted to type-aware category tokens. Rare categories are grouped for screening (minimum count 3, with a maximum of 100 categories in the screening representation).
- **Numeric-coded categorical predictors require special care:** the downstream preprocessing honors `categorical_columns`, but the current MI screening routine inspects the pandas dtype and cardinality of the raw column. A numeric-coded column with at most 10 observed unique values is treated as discrete; one with more than 10 unique values can be treated as continuous by MI even when it is declared categorical for model fitting. To make such a predictor enter MI screening as a discrete category, represent it as a non-numeric categorical/string column before fitting, while retaining its categorical declaration for preprocessing.
- A feature group's score is the maximum score among its raw-value token and missingness-indicator token.

**Important estimator detail:** scikit-learn estimates MI for continuous variables using non-parametric entropy estimators based on k-nearest-neighbor distances. ATSI does not use these distances to impute or predict values; they are internal to the selected MI estimator. See the references for the official API description and the Kraskov estimator paper.

### 3.3 Screened and broad feature paths

Let the source features be ranked by decreasing $s_{jk}$. ATSI evaluates two feature-set sizes:

$$
S_j^{MI}=\operatorname{Top}_{q}(s_{j1},\ldots,s_{jp}),
$$

$$
S_j^{wide}=\operatorname{Top}_{q_w}(s_{j1},\ldots,s_{jp}),
$$

where $q=\texttt{max\_features}$ and $q_w=\texttt{max\_all\_features}$.

The broad path is deliberately larger. If the number of eligible source features is no greater than $q_w$, it retains all of them. If there are more than $q_w$, it retains the top $q_w$ according to the same univariate MI ranking. Thus, the broad path is not an unlimited, completely unranked all-feature path when the feature count exceeds its configured cap.

Linear models use the MI-screened path. Tree models are evaluated on both the MI-screened and broad paths. The broader tree path is intended to preserve interactions that can have weak univariate MI. For example, in an XOR relationship, each input can be individually uninformative while their joint pattern fully determines the target.

This design reduces computation for linear models while giving tree models a wider opportunity to discover nonlinear interactions. It does not guarantee discovery of every interaction: when the number of features exceeds `max_all_features`, low-ranked interaction variables can still be excluded.

## 4. Candidate estimators

For each target, the estimator family depends on whether the target is numerical or categorical.

| Target type | Candidate | Feature path | Main role |
|---|---|---|---|
| Numerical | Median baseline | No predictors | Robust reference model |
| Numerical | Ridge regression | MI | Regularized linear prediction |
| Numerical | Extra Trees regressor | MI and broad | Nonlinear effects and interactions |
| Numerical | Histogram gradient boosting regressor | MI and broad | Nonlinear boosted trees; native missing-value and categorical handling |
| Categorical | Most-frequent-class baseline | No predictors | Class-frequency reference model |
| Categorical | Logistic regression | MI | Regularized linear decision boundary |
| Categorical | Extra Trees classifier | MI and broad | Nonlinear decision boundaries and interactions |
| Categorical | Histogram gradient boosting classifier | MI and broad | Nonlinear boosted classification |

No KNN imputer, KNN regressor, KNN classifier, or neighbor-search prediction candidate is included.

### 4.1 Implemented model settings

The candidate settings in release 2.0.0 are fixed defaults rather than the result of a broad hyperparameter search:

- **Ridge:** `alpha = 10.0`.
- **Logistic regression:** `C = 1.0`, `max_iter = 1200`, `class_weight = "balanced"`.
- **Extra Trees:** 100 estimators, `min_samples_leaf = 2`, `max_features = 1.0`; classification also uses `class_weight = "balanced"`.
- **Histogram gradient boosting:** `max_iter = 100`, `learning_rate = 0.06`, `max_leaf_nodes = 15`, `min_samples_leaf = 15`, `l2_regularization = 1.0`, `categorical_features = "from_dtype"`, and early stopping enabled.

These are finite candidate settings, not an exhaustive search over every possible estimator or hyperparameter. ATSI selects among the implemented candidates; it does not prove that the selected candidate is globally optimal.

### 4.2 Preprocessing paths

All learned preprocessing is fitted within each training fold.

**Linear and Extra Trees pipelines:**

- Numeric predictors are median-imputed.
- Numeric predictors are standardized for linear models; Extra Trees receives unscaled numeric values.
- Categorical predictors receive an explicit missing category and are one-hot encoded.
- One-hot encoding ignores unseen categories at transform time, groups infrequent categories using a minimum frequency of 2, and caps categories at 30 per original categorical feature.

**Histogram gradient boosting pipeline:**

- Numeric missing values remain `NaN` for native handling by the estimator.
- Categorical features retain pandas categorical dtype.
- The category preprocessing retains up to 199 frequent observed levels plus an `__OTHER__` level; missing values remain missing.

The histogram-based estimator can learn how to route missing numerical values during tree construction and accepts categorical data through its categorical-feature interface. Its categorical support and missing-value behavior are documented by scikit-learn.

## 5. Mathematical model objectives

The following equations describe the estimator families used in the candidate set. They are standard model objectives; ATSI's contribution is the target-wise selection and evaluation procedure around them.

### 5.1 Ridge regression

For a transformed design matrix $Z\in\mathbb R^{n\times d}$, numerical target vector $y$, coefficient vector $\beta$, and intercept $b$, Ridge regression minimizes

$$
(\widehat b,\widehat\beta)=
\arg\min_{b,\beta}
\left\|y-b\mathbf 1-Z\beta\right\|_2^2
+\alpha\|\beta\|_2^2,
\qquad \alpha=10.
$$

The $L_2$ penalty shrinks coefficients and stabilizes estimation under collinearity. Numeric scaling is performed before fitting so that the penalty acts on comparable feature scales.

### 5.2 Logistic regression

For a categorical target with classes $c\in\{1,\ldots,C\}$, logistic regression estimates class probabilities

$$
P(Y_i=c\mid z_i)=
\frac{\exp(\beta_c^Tz_i+b_c)}
{\sum_{r=1}^{C}\exp(\beta_r^Tz_i+b_r)}.
$$

Its regularized objective is a weighted negative log-likelihood with an $L_2$ penalty:

$$
\min_{\beta,b}
-\sum_{i=1}^{n}w_{y_i}\log P(Y_i=y_i\mid z_i)
+\lambda\,\Omega(\beta),
$$

where class weights are balanced by inverse class frequency and the scikit-learn parameter `C = 1.0` controls inverse regularization strength. The exact numerical scaling of $\lambda$ follows the library solver's objective convention.

### 5.3 Extra Trees

Extra Trees constructs an ensemble of randomized decision trees. For regression, the ensemble prediction is the average of tree predictions:

$$
\widehat f(z)=\frac{1}{T}\sum_{t=1}^{T}h_t(z),
\qquad T=100.
$$

For classification, the ensemble aggregates tree class predictions/probabilities according to the estimator's voting rule. Randomized split thresholds and feature choices can model nonlinear partitions and interactions without specifying them manually. The implementation uses `min_samples_leaf = 2` and `max_features = 1.0`.

### 5.4 Histogram gradient boosting

Histogram gradient boosting builds an additive model of shallow decision trees:

$$
F_T(z)=F_0(z)+\sum_{t=1}^{T}\eta h_t(z),
$$

where $h_t$ is a tree fitted to the current loss-gradient information, $\eta=0.06$ is the learning rate, and the maximum number of boosting iterations is $T=100$. The implementation additionally limits the number of leaf nodes to 15 and uses L2 regularization of 1.0. For classification, the additive model is optimized for the classifier's loss and converted to class predictions.

## 6. Cross-validation and model selection

### 6.1 Fold-local learning

For each target, only rows with observed target values are used to form the supervised training dataset. Let the observed data for a target be divided into folds $F_1,\ldots,F_K$. For each fold $r$, all data-dependent operations are fitted on the training portion only:

1. MI screening and feature ranking;
2. feature selection;
3. numeric and categorical imputation;
4. scaling and categorical encoding;
5. model fitting.

The fitted fold pipeline is then evaluated on the held-out fold. This prevents a validation fold from influencing its own preprocessing or feature selection.

### 6.2 Validation strategies

| Strategy | Numerical target | Categorical target | Intended data structure |
|---|---|---|---|
| Random | Shuffled K-Fold | Stratified K-Fold | Independent, exchangeable rows |
| Group | Group K-Fold | Stratified Group K-Fold | Repeated measurements from subjects, sites, customers, etc. |
| Time | Expanding-window TimeSeriesSplit | Expanding-window TimeSeriesSplit | Chronologically ordered prediction |

The group identifier and time column are used for splitting and are excluded from predictors. In the current time-series implementation, `TimeSeriesSplit` uses its default zero gap; users must engineer leakage-safe time features and account for any required embargo or forecast horizon in their data design.

For random validation only, if the number of observed target rows exceeds `max_cv_rows`, a reproducible subset is used for candidate comparison. The selected estimator is still refitted on all observed target rows. This cap is not applied to group or time validation because naive subsampling could break their structure.

### 6.3 Validation loss

For numerical targets, ATSI minimizes fold-wise mean absolute error:

$$
L_{mr}^{num}=\frac{1}{|F_r|}\sum_{i\in F_r}
|y_i-\widehat y_{im}^{(-r)}|.
$$

For categorical targets, it minimizes one minus balanced accuracy:

$$
L_{mr}^{cat}=1-\operatorname{BA}_{mr},
$$

where

$$
\operatorname{BA}=\frac{1}{C}\sum_{c=1}^{C}
\frac{TP_c}{TP_c+FN_c}.
$$

For candidate model $m$, the mean cross-validation loss and estimated standard error are

$$
\overline L_m=\frac{1}{K_m}\sum_{r\in\mathcal V_m}L_{mr},
\qquad
SE_m=\frac{s(\{L_{mr}:r\in\mathcal V_m\})}{\sqrt{K_m}},
$$

where $s(\cdot)$ is the sample standard deviation of fold losses and $K_m$ is the number of valid folds for candidate $m$. If a fold fails, it is excluded from that candidate's mean and standard-error calculation; candidates with no valid folds are skipped.

### 6.4 One-standard-error selection rule

First identify the candidate with the smallest mean validation loss:

$$
m^*=\arg\min_m\overline L_m.
$$

Define the one-standard-error threshold using the standard error of that best candidate:

$$
\tau=\overline L_{m^*}+SE_{m^*}.
$$

The eligible set is

$$
\mathcal E=\{m:\overline L_m\leq\tau\}.
$$

When `use_one_se_rule=True`, ATSI selects the eligible candidate with the smallest implementation-defined complexity score, breaking ties by lower mean loss.

The current complexity scores are a transparent heuristic:

| Candidate family/path | Complexity score |
|---|---:|
| Median/mode baseline | 0.00 |
| Ridge/logistic, MI path | 1.00 |
| Extra Trees, MI path | 2.00 |
| Extra Trees, broad path | 2.15 |
| Histogram boosting, MI path | 3.00 |
| Histogram boosting, broad path | 3.15 |

These values encode a preference ordering, not measured runtime, parameter count, or a formal statistical complexity measure. The one-standard-error rule is a conservative selection heuristic, not a proof that the selected model is optimal.

### 6.5 Model-selection optimism

The same cross-validation results are used to compare and select candidates. Therefore, the selected candidate's reported CV loss is a model-selection estimate and can be optimistic after trying multiple candidates. It must not be presented as an unbiased final generalization estimate. A publication-quality evaluation should use an untouched external test set or nested cross-validation, with all tuning and selection confined to the inner loop.

## 7. Cross-validated permutation importance

Mutual information is a univariate screening score. After the candidate model is selected, ATSI estimates model reliance using grouped permutation importance on validation folds.

For source feature $k$, the raw predictor and its missingness indicator are permuted together using the same row permutation. This preserves the internal pairing between a value and its missingness flag. Let $\pi_b$ denote permutation repeat $b$, and let $L_r$ be the validation loss of the fold model. The importance estimate is

$$
\Delta_{jkrb}=
L_r\!\left(y_r,\widehat f_r(P_{k,\pi_b}(X_r))\right)
-L_r\!\left(y_r,\widehat f_r(X_r
