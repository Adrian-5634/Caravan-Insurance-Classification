# Random Forest

# Preparing the random forest training dataset by retaining
# all 67 predictors, as tree-based methods do not encounter
# the same coefficient estimation difficulties as GLMs.

rf_data <- train_classification

# Checking the dimensions of the dataset

dim(rf_data)

# Checking the distribution of the response variable

table(rf_data$CARAVAN)

# The training dataset contains 5822 observations and
# 67 predictors, with the original class imbalance retained
# to ensure consistency with the previous classification models.

# Loading the package required to fit the random forest

library(ranger)

# Defining a tuning grid for the random forest.
# Values of mtry are selected below, around and above
# the square root of the number of available predictors.

rf_grid <- expand.grid(
  mtry = c(4, 8, 16),
  splitrule = "gini",
  min.node.size = 1
)

# Displaying the combinations of tuning parameters

rf_grid

# The tuning grid contains three parameter combinations.
# Five-fold cross-validation requires 15 validation fits,
# with AUC used to identify the optimal value of mtry.
# The remaining tuning parameters are held constant.

# Fitting the random forest using five-fold cross-validation.
# The number of trees is fixed at 200 to balance predictive
# performance with computational efficiency.

set.seed(1000)

rf_cv <- train(
  CARAVAN ~ .,
  data = rf_data,
  method = "ranger",
  tuneGrid = rf_grid,
  num.trees = 200,
  importance = "impurity",
  metric = "ROC",
  trControl = cv_control
)

# Displaying the cross-validation results

rf_cv

# The highest cross-validation AUC of 0.6885 occurs at mtry = 16,
# suggesting improved discrimination within the investigated range.

# Approximately 98.59% of non-owners and 2.58% of owners
# are correctly classified under the default classification
# rule, indicating continued difficulty identifying owners.

# The random forest achieves a higher AUC than SVM but
# a lower AUC than the second refined GLM, whilst correctly
# identifying the highest proportion of owners so far.

# Calculating variable importance based on reductions
# in Gini impurity across the trees in the random forest

rf_importance <- varImp(rf_cv)

# Displaying the 10 most important predictors

print(rf_importance, top = 10)

# APERSAUT is the most important predictor, followed by
# PBRAND, PWAPART and MKOOPKLA, with importance scores
# scaled relative to the highest value of 100.

# These findings support the earlier exploratory analysis
# and logistic regression results, particularly regarding
# the importance of existing insurance policies.

# The 75 features arise from converting MOSHOOFD into
# nine indicator variables alongside 66 numeric predictors.

# Visualising the 10 most important features
# identified by the random forest

plot(rf_importance,
     top = 10,
     main = "Random Forest Variable Importance")

# The plot highlights the importance of APERSAUT and PBRAND, suggesting that
# existing insurance information helps predict caravan insurance ownership.

# However, impurity-based importance can favour predictors with more
# possible splits and does not establish direction or causality.