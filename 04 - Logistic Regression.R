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