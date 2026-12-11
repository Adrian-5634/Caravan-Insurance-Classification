# Importing the training dataset

train_data <- read.table(file.choose(), header = FALSE, sep = "\t")

# Importing the testing dataset

test_data <- read.table(file.choose(), header = FALSE, sep = "\t")

# Importing the testing response variable

test_response <- read.table(file.choose(), header = FALSE, sep = "\t")

# The dataset is provided with separate training and testing files.
# The response values for the testing dataset are stored separately.
# The original data split is retained to allow an independent
# evaluation of the classification models.

#Viewing the datasets

View(train_data)
View(test_data)
View(test_response)

#Checking the dimensions of the datasets

dim(train_data)
dim(test_data)
dim(test_response)

# The training dataset contains 5822 observations and 86 variables,
# consisting of 85 predictors and one binary response variable.
# The testing dataset contains 4000 observations and 85 predictors.
# The corresponding 4000 response values for the testing dataset
# are stored separately in an additional dataset.

# Defining the variable names using the accompanying data dictionary.
# The original datasets do not contain column headings.

variable_names <- c(
  "MOSTYPE", "MAANTHUI", "MGEMOMV", "MGEMLEEF", "MOSHOOFD",
  "MGODRK", "MGODPR", "MGODOV", "MGODGE", "MRELGE",
  "MRELSA", "MRELOV", "MFALLEEN", "MFGEKIND", "MFWEKIND",
  "MOPLHOOG", "MOPLMIDD", "MOPLLAAG", "MBERHOOG", "MBERZELF",
  "MBERBOER", "MBERMIDD", "MBERARBG", "MBERARBO", "MSKA",
  "MSKB1", "MSKB2", "MSKC", "MSKD", "MHHUUR",
  "MHKOOP", "MAUT1", "MAUT2", "MAUT0", "MZFONDS",
  "MZPART", "MINKM30", "MINK3045", "MINK4575", "MINK7512",
  "MINK123M", "MINKGEM", "MKOOPKLA", "PWAPART", "PWABEDR",
  "PWALAND", "PPERSAUT", "PBESAUT", "PMOTSCO", "PVRAAUT",
  "PAANHANG", "PTRACTOR", "PWERKT", "PBROM", "PLEVEN",
  "PPERSONG", "PGEZONG", "PWAOREG", "PBRAND", "PZEILPL",
  "PPLEZIER", "PFIETS", "PINBOED", "PBYSTAND", "AWAPART",
  "AWABEDR", "AWALAND", "APERSAUT", "ABESAUT", "AMOTSCO",
  "AVRAAUT", "AAANHANG", "ATRACTOR", "AWERKT", "ABROM",
  "ALEVEN", "APERSONG", "AGEZONG", "AWAOREG", "ABRAND",
  "AZEILPL", "APLEZIER", "AFIETS", "AINBOED", "ABYSTAND",
  "CARAVAN"
)

length(variable_names)

colnames(train_data) <- variable_names
colnames(test_data) <- variable_names[1:85]
colnames(test_response) <- "CARAVAN"

# Checking the variable names

colnames(train_data)
View(train_data)

# The original variable names have been assigned to improve
# the interpretability of the data and subsequent model outputs.
# CARAVAN is the binary response variable in this analysis.
# A value of 0 indicates no caravan insurance policy,
# whilst a value of 1 indicates caravan insurance ownership.

# Checking for missing values

sum(is.na(train_data))
sum(is.na(test_data))
sum(is.na(test_response))

# No missing values (NA) were identified in any of the three datasets.
# Therefore, no observations need to be removed due to missing values.
# Missing-value imputation is also not required.

# Investigating the distribution of the response variable

table(train_data$CARAVAN)
prop.table(table(train_data$CARAVAN))

# Of the 5822 training observations, 5474 (94.02%) do not
# own caravan insurance and 348 (5.98%) own caravan insurance.
# This indicates a severe class imbalance in the response variable.
# A classifier that predicts every observation as class 0
# would achieve a training accuracy of 94.02%.
# Therefore, accuracy alone may be misleading, and additional
# evaluation metrics will be considered when comparing the models.

# Checking for duplicated observations

sum(duplicated(train_data))
sum(duplicated(test_data))

# There are 602 duplicated rows in the training dataset
# and 307 duplicated predictor rows in the testing dataset.
# These observations are retained because different insurance
# customers may have identical recorded characteristics.
# Without a unique customer identifier, duplicate customers
# cannot be reliably identified. Removing these observations
# could result in data loss and alter the dataset distributions.

# Investigating the structure and variable types

str(train_data)

# All variables are initially stored as integers.
# However, not all variables represent quantitative measurements.
# Some numerical codes are used to represent categorical
# characteristics rather than actual numerical quantities.

# The distinction between nominal, ordinal and numerical variables
# will be considered when preparing the data for classification.

# Checking the possible values of the response variable

unique(train_data$CARAVAN)

# The response variable contains only the expected values of 0 and 1.
# Therefore, no unexpected response categories have been identified.

# Investigating the nominal categorical predictors

unique(train_data$MOSTYPE)
unique(train_data$MOSHOOFD)

unique(test_data$MOSTYPE)
unique(test_data$MOSHOOFD)

# Checking consistency of categorical levels

setequal(train_data$MOSTYPE, test_data$MOSTYPE)
setequal(train_data$MOSHOOFD, test_data$MOSHOOFD)

# Both nominal predictors contain the same categories
# in the training and testing datasets.
# MOSTYPE and MOSHOOFD represent customer categories
# rather than numerical measurements and are converted into factors.

# Converting nominal categorical predictors into factors

train_data$MOSTYPE <- factor(train_data$MOSTYPE)
train_data$MOSHOOFD <- factor(train_data$MOSHOOFD)

test_data$MOSTYPE <- factor(test_data$MOSTYPE,
                            levels = levels(train_data$MOSTYPE))

test_data$MOSHOOFD <- factor(test_data$MOSHOOFD,
                             levels = levels(train_data$MOSHOOFD))

# Checking the conversion of categorical predictors

str(train_data$MOSTYPE)
str(train_data$MOSHOOFD)

# MOSTYPE and MOSHOOFD have been successfully converted
# into factors containing 40 and 10 levels, respectively.
# Consistent factor levels have been used across the training
# and testing datasets to ensure consistent categorical encoding.

# Investigating the relationship between customer subtype
# and customer main type

table(train_data$MOSTYPE, train_data$MOSHOOFD)

# Checking whether each customer subtype belongs
# to exactly one main customer type

all(rowSums(table(train_data$MOSTYPE,
                  train_data$MOSHOOFD) > 0) == 1)

# Each customer subtype belongs to exactly one main
# customer type, so MOSHOOFD can be determined from MOSTYPE.
# Including both predictors would introduce redundant information
# and increase model complexity. Some subtypes also contain
# few observations. Therefore, MOSHOOFD is retained instead
# of MOSTYPE to reduce model complexity and the risk of overfitting.

# Removing the redundant predictor from both datasets

train_data$MOSTYPE <- NULL
test_data$MOSTYPE <- NULL

# Checking the dimensions after predictor removal

dim(train_data)
dim(test_data)

# Following the removal of MOSTYPE, both the training
# and testing datasets now contain 84 predictors.
# No observations have been removed during this process.
# Therefore, the original sample sizes remain unchanged.

# Checking for predictors with no variation

sapply(train_data, function(x) length(unique(x)))

# All predictors in the training dataset contain at least
# two distinct values. Therefore, no zero-variance
# predictors have been identified, and no predictors
# need to be removed on this basis.

# Investigating predictors with near-zero variance

library(caret)

nzv_results <- nearZeroVar(
  train_data[, names(train_data) != "CARAVAN"],
  saveMetrics = TRUE
)

# Counting the number of near-zero variance predictors

sum(nzv_results$nzv)

# Identifying the near-zero variance predictors

rownames(nzv_results)[nzv_results$nzv]

# Of the 84 predictors, 35 (41.67%) have been identified
# as having near-zero variance, whilst none have zero variance.
# Many of these predictors relate to insurance contributions
# or the number of insurance policies held by customers.
# Although these predictors may cause estimation difficulties,
# infrequently occurring values may still provide useful
# information for predicting caravan insurance ownership.
# Therefore, these predictors will not automatically be removed.

# Selecting numerical predictors for correlation analysis

numeric_predictors <- train_data[, sapply(train_data, is.numeric)]

# Excluding the response variable

numeric_predictors$CARAVAN <- NULL

# Constructing the correlation matrix

cor_matrix <- cor(numeric_predictors)

# Identifying highly correlated predictors

high_cor <- findCorrelation(cor_matrix,
                            cutoff = 0.9,
                            names = TRUE)

high_cor

# Using an absolute correlation threshold of 0.9,
# 17 predictors have been identified as candidates for removal.
# Highly correlated predictors may contain similar information,
# making individual regression coefficients difficult to interpret.
# The relationships between these predictors will be investigated
# further before deciding whether their removal is appropriate.

# Identifying pairs of highly correlated predictors

high_cor_pairs <- which(abs(cor_matrix) > 0.9 &
                          upper.tri(cor_matrix),
                        arr.ind = TRUE)

# Displaying the correlated predictor pairs

data.frame(
  Predictor1 = rownames(cor_matrix)[high_cor_pairs[, 1]],
  Predictor2 = colnames(cor_matrix)[high_cor_pairs[, 2]],
  Correlation = cor_matrix[high_cor_pairs]
)

# A total of 17 highly correlated predictor pairs have been
# identified, consisting of two negatively correlated pairs
# and 15 positively correlated pairs.
# MHHUUR and MHKOOP, and MZFONDS and MZPART, exhibit
# almost perfect negative correlations.
# The positively correlated pairs relate to insurance
# contributions and the corresponding number of policies held.
# These findings indicate that certain predictors contain
# similar information, supporting the removal of redundant predictors.

# Storing the names of the near-zero variance predictors

nzv_predictors <- rownames(nzv_results)[nzv_results$nzv]

# Investigating the overlap between near-zero variance
# and highly correlated predictors

overlap_predictors <- intersect(nzv_predictors, high_cor)

overlap_predictors

length(overlap_predictors)

# Of the 35 near-zero variance predictors and the 17
# candidates for removal due to high correlations,
# 12 predictors appear in both groups.
# Therefore, a total of 40 distinct predictors (47.62%)
# have been flagged by at least one of these methods.
# Automatically removing all 40 predictors could result
# in a substantial loss of potentially useful information.
# Predictor removal will therefore be considered carefully,
# taking into account redundancy and predictive ability.

# Removing highly correlated predictors to reduce redundancy
# whilst preserving the existing datasets

train_reduced <- train_data[, !names(train_data) %in% high_cor]

test_reduced <- test_data[, !names(test_data) %in% high_cor]

# Checking the dimensions of the reduced datasets

dim(train_reduced)
dim(test_reduced)

# Checking consistency of the remaining predictors

identical(
  names(train_reduced)[names(train_reduced) != "CARAVAN"],
  names(test_reduced)
)

# The 17 predictors identified due to high correlations
# have been excluded from both datasets.
# The reduced training dataset contains 5822 observations,
# 67 predictors and one response variable.
# The reduced testing dataset contains 4000 observations
# and the same 67 predictors in the same order.
# The remaining 23 near-zero variance predictors are retained
# initially as they may provide useful predictive information.
# The datasets prior to correlation-based removal are retained
# so that this decision can be reconsidered if necessary.

# Checking the variable types in the reduced training dataset

table(sapply(train_reduced, class))

# Checking the variable types in the reduced testing dataset

table(sapply(test_reduced, class))

# Both reduced datasets contain one nominal categorical
# predictor, MOSHOOFD, which is stored as a factor.
# The remaining predictors are retained in their original
# numerical encoding, including ordinal categorical variables
# and discrete numerical variables.
# Treating ordinal predictors numerically assumes that
# a one-unit increase has a constant effect on the log-odds
# in a standard logistic regression model.
# This represents a potential limitation of the analysis.
# Additional preprocessing, including standardisation,
# will be performed where required by individual models.

# Performing final data quality checks

sum(is.na(train_reduced))
sum(is.na(test_reduced))

# Checking the possible values of the testing response

unique(test_response$CARAVAN)

# Checking the number of testing response observations

nrow(test_response) == nrow(test_reduced)

# The final data quality checks confirm that no missing
# values have been introduced during preprocessing.
# The testing response variable contains only the expected
# binary values of 0 and 1, and the number of response
# values matches the number of testing observations.
# The initial preprocessing stage is now complete.
# The reduced datasets contain 67 predictors, compared
# with the original 85 predictors.
# All original observations have been retained.
# Additional model-specific preprocessing will be
# undertaken where necessary.

# Exploratory Data Analysis (EDA)

# Visualising the distribution of the response variable
# to investigate the extent of class imbalance within
# the training dataset.

barplot(table(train_reduced$CARAVAN),
        names.arg = c("Non-owners", "Owners"),
        main = "Distribution of Caravan Insurance Ownership",
        xlab = "Caravan Insurance Ownership",
        ylab = "Number of Observations",
        col = c("red", "blue"),
        ylim = c(0, 6000))

# The bar chart confirms the substantial class imbalance,
# with non-owners accounting for 94.02% of observations.
# Therefore, accuracy alone may be misleading when
# evaluating and comparing the classification models.

# Investigating the relationship between average age category
# and caravan insurance ownership within the training dataset.

table(train_reduced$MGEMLEEF, train_reduced$CARAVAN)

age_proportions <- prop.table(table(train_reduced$MGEMLEEF,
                                    train_reduced$CARAVAN),
                              margin = 1)

age_proportions

# Visualising the proportion of caravan insurance owners
# within each average age category.

barplot(age_proportions[, "1"],
        main = "Caravan Insurance Ownership by Age Category",
        xlab = "Average Age Category",
        ylab = "Proportion of Owners",
        col = "orange",
        ylim = c(0, 0.08))

# Age categories 2 to 5 have relatively similar caravan
# insurance ownership rates of approximately 6%.
# Categories 1 and 6 have noticeably lower ownership rates.
# However, these categories contain fewer observations,
# meaning their estimated ownership rates may be less reliable.

# Investigating the relationship between purchasing power
# class and caravan insurance ownership within the
# training dataset.

table(train_reduced$MKOOPKLA, train_reduced$CARAVAN)

power_proportions <- prop.table(table(train_reduced$MKOOPKLA,
                                      train_reduced$CARAVAN),
                                margin = 1)

power_proportions

# Visualising the proportion of caravan insurance owners
# within each purchasing power class.

barplot(power_proportions[, "1"],
        main = "Caravan Insurance Ownership by Purchasing Power",
        xlab = "Purchasing Power Class",
        ylab = "Proportion of Owners",
        col = "green",
        ylim = c(0, 0.16))

# Caravan insurance ownership rates generally increase
# as purchasing power class increases.
# Class 7 has the highest ownership rate of 14.14%,
# although this decreases to 8.22% for class 8.
# These findings suggest a generally positive relationship,
# although the ownership rates do not increase consistently.
# Purchasing power may therefore be a useful predictor
# of caravan insurance ownership.

# Investigating the relationship between the number of
# car insurance policies and caravan insurance ownership
# within the training dataset.

table(train_reduced$APERSAUT, train_reduced$CARAVAN)

car_proportions <- prop.table(table(train_reduced$APERSAUT,
                                    train_reduced$CARAVAN),
                              margin = 1)

car_proportions

# Visualising the proportion of caravan insurance owners
# according to the number of car insurance policies.

barplot(car_proportions[, "1"],
        main = "Caravan Insurance Ownership by Car Insurance Policies",
        xlab = "Number of Car Insurance Policies",
        ylab = "Proportion of Owners",
        col = "red",
        ylim = c(0, 0.20))

# Caravan insurance ownership rates increase substantially
# from 2.53% to 15.45% between customers with zero and two
# car insurance policies, respectively.
# This suggests that existing car insurance holdings may
# be a useful predictor of caravan insurance ownership.
# However, customers with three or more car insurance policies
# account for relatively few observations, meaning their
# estimated ownership rates should be interpreted with caution.

# Investigating the relationship between the proportion
# of rented houses within a customer's neighbourhood
# and caravan insurance ownership.

table(train_reduced$MHHUUR, train_reduced$CARAVAN)

housing_proportions <- prop.table(table(train_reduced$MHHUUR,
                                        train_reduced$CARAVAN),
                                  margin = 1)

housing_proportions

# Visualising the proportion of caravan insurance owners
# within each rented housing category.

barplot(housing_proportions[, "1"],
        main = "Caravan Insurance Ownership by Rented Housing",
        xlab = "Rented Housing Category",
        ylab = "Proportion of Owners",
        col = "blue",
        ylim = c(0, 0.12))

# Caravan insurance ownership rates generally decrease
# as the proportion of rented houses increases.
# Category 0 has the highest ownership rate of 9.91%,
# whilst category 8 has the lowest rate of 3.01%.
# Despite some fluctuations, these findings suggest a
# negative association between the two variables.

# Investigating the relationship between customer main type
# and caravan insurance ownership within the training dataset.

table(train_reduced$MOSHOOFD, train_reduced$CARAVAN)

type_proportions <- prop.table(table(train_reduced$MOSHOOFD,
                                     train_reduced$CARAVAN),
                               margin = 1)

type_proportions

# Visualising the proportion of caravan insurance owners
# within each customer main type.

barplot(type_proportions[, "1"],
        main = "Caravan Insurance Ownership by Customer Main Type",
        xlab = "Customer Main Type",
        ylab = "Proportion of Owners",
        col = "orange",
        ylim = c(0, 0.15))

# Caravan insurance ownership rates vary substantially
# across the ten customer main types.
# Customer main type 2 has the highest ownership rate
# of 13.15%, whilst type 4 contains no caravan insurance owners.
# However, type 4 contains relatively few observations,
# meaning this finding should be interpreted with caution.
# Customer main type may therefore be a useful predictor
# of caravan insurance ownership.

# The exploratory data analysis stage is now complete.
# Several predictors exhibit potential relationships with
# caravan insurance ownership, particularly purchasing power,
# existing car insurance holdings and customer main type.
# These relationships will be investigated further through
# the development and evaluation of the classification models.
# The substantial class imbalance will also be considered
# when selecting appropriate model evaluation metrics.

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

# Logistic Regression (GLM)

# Fitting an initial logistic regression model using all
# remaining predictors within the reduced training dataset.
# A binomial distribution and logit link function are used
# to model the probability of caravan insurance ownership.

glm_full <- glm(CARAVAN ~ .,
                data = train_reduced,
                family = binomial(link = "logit"))

summary(glm_full)

# The initial logistic regression model produces a null
# deviance of 2635.5 and a residual deviance of 2288.2,
# indicating an improvement in model fit following the
# inclusion of the explanatory variables.
# The initial AIC of 2440.2 provides a reference point
# for model comparison, although the estimation difficulties
# mean that this value should be interpreted with caution..

# Six explanatory variables have p-values below 0.05,
# with APERSAUT producing the smallest p-value and a
# positive coefficient estimate.
# This is consistent with the positive association identified
# during the exploratory analysis of car insurance ownership.

# A warning indicates that some fitted probabilities
# are numerically equal to 0 or 1.
# Several coefficient estimates also have unusually large
# standard errors, suggesting difficulties in estimation.
# Therefore, the initial model results should be
# interpreted with caution.

# Checking whether the initial logistic regression model
# has converged and investigating the number of iterations
# required during parameter estimation.

glm_full$converged

glm_full$iter

# The initial model converged after 16 Fisher scoring iterations.
# However, convergence does not guarantee reliable
# estimation of all regression coefficients.

# Extracting the coefficient estimates and associated
# statistics from the initial logistic regression model.

glm_coefficients <- summary(glm_full)$coefficients

# Arranging the coefficients in descending order of
# standard error to identify potentially unreliable estimates.

head(glm_coefficients[
  order(glm_coefficients[, "Std. Error"],
        decreasing = TRUE), ], 10)

# Five coefficient estimates have substantially larger
# standard errors than the remaining model coefficients.
# In particular, AZEILPL and PZEILPL both have standard
# errors exceeding 1978, indicating considerable uncertainty
# surrounding their coefficient estimates.
# These predictors will therefore be investigated further.

# Investigating the distribution of caravan insurance
# ownership across the observed values of AZEILPL and PZEILPL.

table(train_reduced$AZEILPL, train_reduced$CARAVAN)

table(train_reduced$PZEILPL, train_reduced$CARAVAN)

# Both AZEILPL and PZEILPL contain only three observations
# with non-zero values, representing approximately 0.052%
# of the training dataset.
# The limited number of non-zero observations may explain
# the difficulties in estimating their regression coefficients.
# Their similar distributions also suggest potential redundancy.

# Investigating the relationship between AZEILPL and
# PZEILPL to identify potentially redundant information.

table(train_reduced$AZEILPL, train_reduced$PZEILPL)

cor(train_reduced$AZEILPL, train_reduced$PZEILPL)

# The Pearson correlation coefficient between AZEILPL
# and PZEILPL is approximately 0.8703, below the initial
# threshold of 0.9. However, both predictors contain
# non-zero values for exactly the same three observations.
# Their similar information and limited non-zero values
# support considering their removal during model refinement.

# Investigating the relationship between the remaining
# predictors associated with unusually large standard errors
# and the binary response variable.

table(train_reduced$MOSHOOFD, train_reduced$CARAVAN)

table(train_reduced$PWERKT, train_reduced$CARAVAN)

table(train_reduced$PVRAAUT, train_reduced$CARAVAN)

# Customer category 4 of MOSHOOFD contains 52 non-owners
# and no owners. Similarly, all 21 non-zero observations
# of PWERKT and all nine of PVRAAUT belong to non-owners.
# The absence of owners within these observations helps
# explain the unusually large standard errors and
# difficulties in estimating their regression coefficients.

# Refining the initial logistic regression model by removing
# four predictors associated with unusually large standard
# errors and infrequently occurring non-zero values.
# MOSHOOFD is retained initially because it contains
# potentially useful information about customer characteristics.

glm_refined <- glm(CARAVAN ~ . - AZEILPL - PZEILPL -
                     PWERKT - PVRAAUT,
                   data = train_reduced,
                   family = binomial(link = "logit"))

summary(glm_refined)

# Following the removal of four predictors, the residual
# deviance has increased slightly from 2288.2 to 2291.4.
# However, the AIC has decreased from 2440.2 to 2435.4,
# suggesting a better balance between model fit and complexity.
# The warning concerning fitted probabilities no longer
# appears following the removal of these predictors.

# Arranging the coefficients of the refined model in
# descending order of standard error to investigate
# whether any estimation difficulties remain.

glm_refined_coefficients <- summary(glm_refined)$coefficients

head(glm_refined_coefficients[
  order(glm_refined_coefficients[, "Std. Error"],
        decreasing = TRUE), ], 10)

# MOSHOOFD4 continues to have the largest standard error
# of approximately 319.40, compared with 3.81 for APERSONG.
# The remaining standard errors are considerably smaller.
# Therefore, further refinement will focus on MOSHOOFD
# before proceeding with model selection using AIC.

# Fitting a second refined logistic regression model
# by additionally excluding MOSHOOFD to investigate
# whether the remaining estimation difficulties are resolved.

glm_refined2 <- glm(CARAVAN ~ . - AZEILPL - PZEILPL -
                      PWERKT - PVRAAUT - MOSHOOFD,
                    data = train_reduced,
                    family = binomial(link = "logit"))

summary(glm_refined2)

# Following the removal of MOSHOOFD, the residual deviance
# has increased from 2291.4 to 2307.8, whilst the AIC has
# decreased slightly from 2435.4 to 2433.8.
# The second refined model therefore achieves the lowest
# AIC of the three logistic regression models considered.

# The largest standard error has decreased from approximately
# 319.40 to 3.71, suggesting an improvement in the estimation
# of the regression coefficients.
# The number of Fisher scoring iterations has also decreased
# from 15 to 7.
# The second refined model will therefore be used as the
# starting point for model selection using AIC.

# Performing backward variable selection using AIC
# to identify a simpler logistic regression model.
# Predictors are progressively removed where their removal
# improves the balance between model fit and complexity.

glm_selected <- step(glm_refined2,
                     direction = "backward",
                     trace = 1)

summary(glm_selected)

# Backward variable selection has reduced the number
# of explanatory variables from 62 to 26.
# Although the residual deviance has increased from
# 2307.8 to 2329.4, the AIC has decreased substantially
# from 2433.8 to 2383.4.
# This suggests a better balance between model fit
# and complexity whilst retaining fewer predictors.

# Several retained predictors have p-values above 0.05.
# However, variable selection is based on AIC rather
# than individual tests at the 5% significance level.
# No exceptionally large standard errors are observed
# within the selected logistic regression model.

# Comparing the AIC values of the four logistic
# regression models considered during model development.

AIC(glm_full, glm_refined, glm_refined2, glm_selected)

# Backward variable selection produces the lowest AIC
# of approximately 2383.42, suggesting a better balance
# between model fit and complexity.
# Cross-validation will use the second refined model to
# avoid repeating computationally expensive variable selection.

# Preparing the training dataset for cross-validation
# using the predictors retained in the second refined model.

glm_cv_data <- train_classification[
  , !names(train_classification) %in%
    c("AZEILPL", "PZEILPL", "PWERKT", "PVRAAUT", "MOSHOOFD")
]

# Checking the dimensions of the dataset

dim(glm_cv_data)

# Checking the distribution of the response variable

table(glm_cv_data$CARAVAN)

# The dataset contains 5822 observations, 62 predictors
# and one binary response variable.
# The original class frequencies remain unchanged.
# The dataset will now be used to evaluate logistic
# regression through five-fold cross-validation.

# Performing five-fold cross-validation to evaluate
# the predictive performance of the second refined
# logistic regression model.

set.seed(1000)

glm_cv <- train(CARAVAN ~ .,
                data = glm_cv_data,
                method = "glm",
                family = binomial(link = "logit"),
                metric = "ROC",
                trControl = cv_control)

glm_cv

# Five-fold cross-validation produces an AUC of 0.7221,
# suggesting reasonable discrimination between the classes.
# However, 99.74% of non-owners and only 1.14% of owners
# are correctly classified, indicating difficulty identifying
# owners using the default classification threshold of 0.5.

# These results highlight the importance of considering
# additional performance measures rather than accuracy alone.
# Non_owner is treated as the first response class by caret,
# meaning that sensitivity relates to non-owners and
# specificity relates to owners in this output.

# Predictor removal was performed before cross-validation,
# meaning that validation performance may be optimistic.
# Cross-validation evaluates the second refined model,
# whilst the AIC-selected model will be evaluated separately
# using the independent testing dataset.

# Support Vector Machine (SVM)

# Preparing the SVM training dataset by retaining all 67
# predictors, as the estimation difficulties encountered
# during logistic regression do not necessarily apply to SVM.

svm_data <- train_classification

# Checking the dimensions of the dataset

dim(svm_data)

# Checking the distribution of the response variable

table(svm_data$CARAVAN)

# The training dataset contains 5822 observations and
# 67 predictors, with 5474 non-owners and 348 owners.
# The original class imbalance is therefore retained.

# Selecting a radial kernel to accommodate potentially
# nonlinear relationships between the predictors and
# caravan insurance ownership.

# Loading the package required to fit the radial SVM

library(kernlab)

# Defining a restricted tuning grid based on an initial
# search favouring smaller sigma and larger C values.
# This improves efficiency whilst varying both parameters.

svm_grid <- expand.grid(
  sigma = c(0.001, 0.01),
  C = c(1, 10)
)

# Displaying the combinations of tuning parameters

svm_grid

# The tuning grid contains four combinations of C and sigma.
# Each combination is evaluated using five-fold
# cross-validation, requiring a total of 20 validation fits.
# AUC is used to identify the best parameter combination.

# Fitting the radial SVM using five-fold cross-validation.
# Predictors are centred and scaled within cross-validation,
# with AUC used to select the optimal tuning parameters.

# Displaying the progress of cross-validation during model fitting

cv_control$verboseIter <- TRUE

set.seed(1000)

svm_cv <- train(
  CARAVAN ~ .,
  data = svm_data,
  method = "svmRadial",
  preProcess = c("center", "scale"),
  tuneGrid = svm_grid,
  metric = "ROC",
  trControl = cv_control
)

# Displaying the cross-validation results

svm_cv

# The highest cross-validation AUC of approximately 0.6372
# is achieved using sigma = 0.001 and C = 10, suggesting
# relatively limited discrimination between the classes.

# Under the default classification rule, 99.96% of non-owners
# and no owners are correctly classified, highlighting the
# difficulty of minority-class detection and limitations of accuracy.

# The radial SVM achieves a lower cross-validation AUC
# than the second refined logistic regression model.
# This suggests that logistic regression is more effective
# at distinguishing between owners and non-owners.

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

# Deep Neural Network (DNN)

# Preparing the neural network training dataset by retaining
# all 67 predictors to allow the model to learn potentially
# complex nonlinear relationships and interactions.

dnn_data <- train_classification

# Checking the dimensions of the dataset

dim(dnn_data)

# Checking the distribution of the response variable

table(dnn_data$CARAVAN)

# The training dataset contains 5822 observations and
# 67 predictors, comprising 5474 non-owners and 348 owners.
# Class imbalance is retained for consistency across models.

# Loading the package required to fit the deep neural network

library(h2o)

# Initialising the H2O environment for model fitting

h2o.init()

# Converting the training dataset into an H2O data frame
# to enable fitting of the deep neural network

dnn_h2o <- as.h2o(dnn_data)

# Checking the dimensions of the converted dataset

dim(dnn_h2o)

# Checking the structure of the response variable

h2o.isfactor(dnn_h2o$CARAVAN)

# The dataset has been successfully converted into an H2O
# data frame, retaining all 5822 observations and 67 predictors.
# The response variable remains categorical.

# Creating a vector to store the original fold assignments

dnn_folds <- integer(nrow(dnn_data))

# Assigning observations to their original validation folds

for (i in seq_along(cv_folds)) {
  dnn_folds[cv_folds[[i]]] <- i
}

# Checking the number of observations assigned to each fold

table(dnn_folds)

# The five folds retain their original sizes and assignments,
# preserving stratified cross-validation and ensuring a
# fairer comparison with the previous classification models.

# Adding the original cross-validation fold assignments
# to the H2O training dataset

dnn_h2o$fold <- as.h2o(data.frame(fold = dnn_folds))

# Checking the dimensions of the updated H2O dataset

dim(dnn_h2o)

# Checking the distribution of the assigned folds

h2o.table(dnn_h2o$fold)

# The updated dataset contains 67 predictors, the response
# variable and the fold assignment variable, with the
# original cross-validation structure preserved.

# Defining the predictors by excluding the response
# variable and the cross-validation fold variable

dnn_predictors <- setdiff(
  names(dnn_h2o),
  c("CARAVAN", "fold")
)

# Checking the number of predictors

length(dnn_predictors)

# All 67 predictors are retained, with the response and
# fold assignment variables excluded from the input features.

# Defining a tuning grid containing three neural network
# architectures with increasing numbers of hidden neurons

dnn_grid <- list(
  c(16, 8),
  c(32, 16),
  c(64, 32)
)

# Displaying the proposed neural network architectures

dnn_grid

# Three two-hidden-layer architectures with varying neuron
# counts are compared to balance complexity and efficiency.

# Creating a list to store the fitted neural networks

dnn_models <- vector("list", length(dnn_grid))

# Fitting each neural network using the original five folds
# and consistent training parameters, including Rectifier
# activation, cross-entropy loss and standardisation.
# Training is restricted to 20 epochs for computational efficiency.

for (i in seq_along(dnn_grid)) {
  
  print(paste("Fitting architecture", i))
  
  dnn_models[[i]] <- h2o.deeplearning(
    x = dnn_predictors,
    y = "CARAVAN",
    training_frame = dnn_h2o,
    fold_column = "fold",
    hidden = dnn_grid[[i]],
    activation = "Rectifier",
    loss = "CrossEntropy",
    epochs = 20,
    standardize = TRUE,
    stopping_rounds = 0,
    keep_cross_validation_predictions = TRUE,
    seed = 1000
  )
}

# All three architectures have been successfully fitted
# using the original five cross-validation folds.

# Extracting the cross-validation AUC for each architecture

dnn_auc <- sapply(dnn_models, function(model) {
  h2o.auc(model, xval = TRUE)
})

# Constructing a table to compare the three architectures

dnn_results <- data.frame(
  Architecture = c("16-8", "32-16", "64-32"),
  AUC = dnn_auc
)

# Displaying the cross-validation results

dnn_results

# The 32-16 architecture achieves the highest AUC of 0.6560.
# However, the small differences between architectures suggest
# that increasing network complexity offers limited improvement.

# Identifying the architecture with the highest
# cross-validation AUC

dnn_best_index <- which.max(dnn_auc)

# Displaying the selected neural network architecture

dnn_grid[[dnn_best_index]]

# Storing the selected deep neural network

dnn_best <- dnn_models[[dnn_best_index]]

# The architecture containing 32 and 16 hidden neurons
# is selected based on its highest cross-validation AUC.

# Extracting the cross-validation performance
# of the selected deep neural network

dnn_performance <- h2o.performance(dnn_best, xval = TRUE)

# Displaying the confusion matrix using a threshold of
# approximately 0.5

h2o.confusionMatrix(dnn_performance, thresholds = 0.5)

# H2O uses the closest available threshold of approximately
# 0.4998, as an exact threshold of 0.5 is unavailable
# within the stored performance metrics.

# Approximately 98.12% of non-owners and 7.18% of owners
# are correctly classified, indicating continued difficulty
# identifying owners despite improved minority-class detection.

# The neural network outperforms SVM in AUC but trails RF and
# the second refined GLM, whilst identifying the most owners.

# H2O calculates performance using pooled validation predictions,
# whereas caret averages performance across the five folds.
# This difference should be considered when comparing models.

# Independent Test Dataset Evaluation

# Evaluating the four classification models using unseen
# testing observations to assess their ability to generalise
# beyond the original training dataset.

# Preparing the actual response values for model evaluation

test_actual <- factor(
  test_response$CARAVAN,
  levels = c(0, 1),
  labels = c("Non_owner", "Owner")
)

# Checking the distribution of the testing response variable

table(test_actual)
prop.table(table(test_actual))

# The testing dataset contains 3,762 non-owners and 238
# owners, representing 94.05% and 5.95% respectively.
# These proportions are very similar to those observed
# in the training dataset, indicating that the substantial
# class imbalance remains present in the testing dataset.

# Generating predicted ownership probabilities using
# the second refined logistic regression model

glm_test_prob <- predict(
  glm_cv,
  newdata = test_reduced,
  type = "prob"
)[, "Owner"]

# Generating predicted ownership probabilities using SVM

svm_test_prob <- predict(
  svm_cv,
  newdata = test_reduced,
  type = "prob"
)[, "Owner"]

# Generating predicted ownership probabilities using
# the random forest model

rf_test_prob <- predict(
  rf_cv,
  newdata = test_reduced,
  type = "prob"
)[, "Owner"]

# Converting the testing dataset into an H2O data frame

test_h2o <- as.h2o(test_reduced)

# Generating predicted ownership probabilities using
# the selected deep neural network

dnn_test_predictions <- as.data.frame(
  h2o.predict(dnn_best, test_h2o)
)

dnn_test_prob <- dnn_test_predictions$Owner

# Checking the number of predicted probabilities
# generated by each classification model

length(glm_test_prob)
length(svm_test_prob)
length(rf_test_prob)
length(dnn_test_prob)

# Checking for missing predicted probabilities

sum(is.na(glm_test_prob))
sum(is.na(svm_test_prob))
sum(is.na(rf_test_prob))
sum(is.na(dnn_test_prob))

# All four classification models successfully generate
# predicted probabilities for the 4,000 testing observations.
# No missing predicted probabilities are identified, allowing
# all models to be evaluated using the same observations.

# Converting predicted probabilities into classifications
# using a consistent classification threshold of 0.5

glm_test_class <- factor(
  ifelse(glm_test_prob >= 0.5, "Owner", "Non_owner"),
  levels = c("Non_owner", "Owner")
)

svm_test_class <- factor(
  ifelse(svm_test_prob >= 0.5, "Owner", "Non_owner"),
  levels = c("Non_owner", "Owner")
)

rf_test_class <- factor(
  ifelse(rf_test_prob >= 0.5, "Owner", "Non_owner"),
  levels = c("Non_owner", "Owner")
)

dnn_test_class <- factor(
  ifelse(dnn_test_prob >= 0.5, "Owner", "Non_owner"),
  levels = c("Non_owner", "Owner")
)

# Constructing confusion matrices to evaluate the
# classification performance of each model

glm_test_cm <- confusionMatrix(
  glm_test_class, test_actual, positive = "Owner"
)

svm_test_cm <- confusionMatrix(
  svm_test_class, test_actual, positive = "Owner"
)

rf_test_cm <- confusionMatrix(
  rf_test_class, test_actual, positive = "Owner"
)

dnn_test_cm <- confusionMatrix(
  dnn_test_class, test_actual, positive = "Owner"
)

# Displaying the confusion matrices for all four models

glm_test_cm
svm_test_cm
rf_test_cm
dnn_test_cm

# All four models achieve relatively high overall accuracy,
# ranging from 91.70% to 94.05%. However, none of the models
# exceeds the baseline accuracy of 94.05% obtained by
# classifying every testing observation as a non-owner.

# Logistic regression and SVM achieve high specificity,
# but correctly identify only 4 and 2 owners respectively.
# This demonstrates the limitations of using overall
# accuracy to evaluate performance on imbalanced datasets.

# The random forest correctly identifies 14 owners,
# achieving a higher sensitivity and balanced accuracy
# than both logistic regression and SVM.

# The deep neural network correctly identifies 34 owners,
# achieving the highest sensitivity of 14.29% and the
# highest balanced accuracy of 55.44%, despite achieving
# the lowest overall accuracy of the four models.

# All four models struggle to identify caravan insurance
# owners using the conventional classification threshold
# of 0.5, highlighting the challenges associated with
# the substantial class imbalance within the dataset.

# Receiver Operating Characteristic (ROC) Analysis

# Loading the package required to construct ROC curves
# and calculate the area under each curve

library(pROC)

# Constructing ROC curves using the predicted ownership
# probabilities and actual testing response values

glm_roc <- roc(
  test_actual, glm_test_prob,
  levels = c("Non_owner", "Owner"),
  direction = "<"
)

svm_roc <- roc(
  test_actual, svm_test_prob,
  levels = c("Non_owner", "Owner"),
  direction = "<"
)

rf_roc <- roc(
  test_actual, rf_test_prob,
  levels = c("Non_owner", "Owner"),
  direction = "<"
)

dnn_roc <- roc(
  test_actual, dnn_test_prob,
  levels = c("Non_owner", "Owner"),
  direction = "<"
)

# Calculating the area under the ROC curve for each model

glm_test_auc <- as.numeric(auc(glm_roc))
svm_test_auc <- as.numeric(auc(svm_roc))
rf_test_auc <- as.numeric(auc(rf_roc))
dnn_test_auc <- as.numeric(auc(dnn_roc))

glm_test_auc
svm_test_auc
rf_test_auc
dnn_test_auc

# Plotting the ROC curves on the same graph to compare
# the discriminatory ability of the four models

plot(glm_roc,
     col = "blue",
     lwd = 2,
     legacy.axes = TRUE,
     main = "ROC Curves for Classification Models")

lines(svm_roc, col = "red", lwd = 2)
lines(rf_roc, col = "green", lwd = 2)
lines(dnn_roc, col = "orange", lwd = 2)

legend("bottomright",
       legend = c("GLM", "SVM", "Random Forest", "DNN"),
       col = c("blue", "red", "green", "orange"),
       lwd = 2,
       cex = 0.8)

# Logistic regression achieves the highest testing AUC
# of 0.7245, followed by the random forest at 0.6910,
# the deep neural network at 0.6606 and SVM at 0.6243.

# All four models achieve AUC values above 0.5,
# indicating performance above random discrimination
# and demonstrating some ability to distinguish between
# caravan insurance owners and non-owners.

# Despite achieving the highest balanced accuracy at
# the 0.5 threshold, the deep neural network demonstrates
# weaker overall discriminatory ability than logistic
# regression and the random forest.

# The testing AUC values remain relatively close to those
# obtained during cross-validation, suggesting that the
# discriminatory performance of the models generalises
# reasonably consistently to unseen observations.

# Final Model Comparison

# Combining the cross-validation and independent testing
# AUC values into a single model comparison table

auc_comparison <- data.frame(
  Model = c("GLM", "SVM", "Random Forest", "DNN"),
  CV_AUC = c(
    max(glm_cv$results$ROC),
    max(svm_cv$results$ROC),
    max(rf_cv$results$ROC),
    max(dnn_auc)
  ),
  Test_AUC = c(
    glm_test_auc,
    svm_test_auc,
    rf_test_auc,
    dnn_test_auc
  )
)

auc_comparison

# Combining the independent testing performance measures
# obtained from the confusion matrices for all four models

model_comparison <- data.frame(
  Model = c("GLM", "SVM", "Random Forest", "DNN"),
  
  Accuracy = c(
    glm_test_cm$overall["Accuracy"],
    svm_test_cm$overall["Accuracy"],
    rf_test_cm$overall["Accuracy"],
    dnn_test_cm$overall["Accuracy"]
  ),
  
  Sensitivity = c(
    glm_test_cm$byClass["Sensitivity"],
    svm_test_cm$byClass["Sensitivity"],
    rf_test_cm$byClass["Sensitivity"],
    dnn_test_cm$byClass["Sensitivity"]
  ),
  
  Specificity = c(
    glm_test_cm$byClass["Specificity"],
    svm_test_cm$byClass["Specificity"],
    rf_test_cm$byClass["Specificity"],
    dnn_test_cm$byClass["Specificity"]
  ),
  
  Precision = c(
    glm_test_cm$byClass["Pos Pred Value"],
    svm_test_cm$byClass["Pos Pred Value"],
    rf_test_cm$byClass["Pos Pred Value"],
    dnn_test_cm$byClass["Pos Pred Value"]
  ),
  
  Balanced_Accuracy = c(
    glm_test_cm$byClass["Balanced Accuracy"],
    svm_test_cm$byClass["Balanced Accuracy"],
    rf_test_cm$byClass["Balanced Accuracy"],
    dnn_test_cm$byClass["Balanced Accuracy"]
  ),
  
  AUC = c(
    glm_test_auc,
    svm_test_auc,
    rf_test_auc,
    dnn_test_auc
  )
)

# Rounding the performance measures to four decimal places
# to improve the presentation of the comparison table

model_comparison[, -1] <- round(model_comparison[, -1], 4)

model_comparison

# Calculating the baseline accuracy obtained by classifying
# every testing observation as a non-owner

baseline_accuracy <- mean(test_actual == "Non_owner")

baseline_accuracy

# Logistic regression achieves the highest AUC during both
# cross-validation and independent testing, demonstrating
# the strongest overall discriminatory ability among the
# four classification models investigated

# The random forest achieves the second-highest testing AUC,
# suggesting that the more complex tree-based model does not
# improve upon logistic regression's discriminatory ability.

# The deep neural network achieves the highest sensitivity
# and balanced accuracy at a threshold of 0.5, but at the
# expense of lower specificity and overall accuracy.

# SVM achieves the highest accuracy and precision but identifies only
# two caravan insurance owners. Its accuracy matches the 94.05% baseline,
# highlighting the limitations of these measures for minority-class detection.

# Overall, logistic regression demonstrates the strongest
# discriminatory ability, although the deep neural network
# better identifies owners at the conventional threshold of 0.5. 

# The substantial class imbalance remains an important
# limitation across all four classification models.
# Alternative thresholds and class balancing techniques
# could improve the identification of caravan insurance owners.