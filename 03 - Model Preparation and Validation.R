# Model Preparation and Validation

# Setting a random seed to improve the reproducibility
# of subsequent model development and validation procedures.

set.seed(1000)

# Creating a separate training dataset for classification
# and converting the binary response variable into a factor
# with clearly defined levels representing the two classes.

train_classification <- train_reduced

train_classification$CARAVAN <- factor(
  train_classification$CARAVAN,
  levels = c(0, 1),
  labels = c("Non_owner", "Owner")
)

# Checking the structure and distribution of the
# response variable following its conversion.

str(train_classification$CARAVAN)

table(train_classification$CARAVAN)

# The response variable has successfully been converted
# into a factor with two levels, Non_owner and Owner.
# The original class frequencies remain unchanged,
# with 5474 non-owners and 348 owners.

# Creating five stratified cross-validation folds to
# preserve approximately the original class proportions
# within each fold of the training dataset.

cv_folds <- createFolds(train_classification$CARAVAN,
                        k = 5,
                        returnTrain = FALSE)

# Checking the number of observations within each fold.

sapply(cv_folds, length)

# The training dataset has been divided into five
# cross-validation folds of approximately equal size.
# Each fold contains either 1164 or 1165 observations,
# with all 5822 training observations accounted for.

# Checking the class frequencies within each fold.

fold_frequencies <- sapply(cv_folds, function(x) {
  table(train_classification$CARAVAN[x])
})

fold_frequencies

# Calculating the corresponding class proportions
# within each cross-validation fold.

prop.table(fold_frequencies, margin = 2)

# Each fold contains approximately 94% non-owners
# and 6% owners, reflecting the original class distribution.
# This confirms that stratification has been successful
# and that both response classes are represented
# within each validation fold.

# Creating the corresponding training indices for each
# cross-validation iteration by excluding the observations
# assigned to the respective validation fold.

cv_train <- lapply(cv_folds, function(x) {
  setdiff(seq_len(nrow(train_classification)), x)
})

# Checking the number of observations available
# for model fitting within each cross-validation iteration.

sapply(cv_train, length)

# Each cross-validation iteration contains either 4657
# or 4658 observations available for model fitting.
# Approximately 80% of the training dataset is used
# for model fitting and 20% is used for validation.

# Checking for overlapping observation indices between
# the training and validation sets within each iteration.

sapply(seq_along(cv_folds), function(i) {
  length(intersect(cv_train[[i]], cv_folds[[i]]))
})

# No overlapping observation indices have been identified
# between the training and validation sets within any
# of the five cross-validation iterations.

# Establishing the cross-validation control settings
# using the previously defined training and validation
# indices to facilitate consistent model comparisons.

cv_control <- trainControl(
  method = "cv",
  number = 5,
  index = cv_train,
  indexOut = cv_folds,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# The same five stratified folds will be used for model
# comparison. The area under the ROC curve (AUC) will
# be used as the primary metric for model selection,
# as accuracy alone may be misleading due to class imbalance.
# Validation predictions and class probabilities will
# also be retained for subsequent performance evaluation.

# The twoClassSummary function treats Non_owner as the
# positive class due to the ordering of the factor levels.
# To ensure consistent evaluation of minority-class detection,
# Owner will be explicitly specified as the positive class
# when calculating the final classification performance measures.

# The model preparation and validation stage is now complete.
# A consistent stratified cross-validation framework has
# been established to facilitate fair model comparisons.
# The testing dataset will remain separate from model
# development and will be reserved for final evaluation.