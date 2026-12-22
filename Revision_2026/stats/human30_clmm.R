# Cumulative link mixed model for the human 30-paper evaluation. Called by stats/human30.py.
#
#   preference (ordered: human better < tie < Copilot better) ~ 1 + (1 | paper) + (1 | field)
#   fitted with ordinal::clmm, Laplace approximation (nAGQ = 1).
#
# Input : CSV with the columns paper, field, pref (-1 human better, 0 tie, 1 Copilot better); 630 rows.
# Output: JSON with the two thresholds and their standard errors, the two variance components, the implied
#         probabilities (random effects at zero, and averaged over them by Monte Carlo) and the log-likelihoods of the
#         full model, the paper-only model, the field-only model and the model without random effects.
# Backs : the mixed-model paragraph of the statistics appendix.
# Usage : Rscript stats/human30_clmm.R <long_csv> <out_json>
#         Run from Revision_2026/ so that raw/Rlib (the ordinal package) is found.
.libPaths(c("raw/Rlib", .libPaths()))
suppressMessages({library(ordinal); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d$y <- factor(d$pref, levels = c(-1, 0, 1), labels = c("human", "tie", "copilot"), ordered = TRUE)
d$paper <- factor(d$paper); d$field <- factor(d$field)
m <- clmm(y ~ 1 + (1 | paper) + (1 | field), data = d, Hess = TRUE, nAGQ = 1)
th <- m$alpha                       # thresholds: human|tie, tie|copilot
se <- sqrt(diag(vcov(m)))[names(th)]
vc <- sapply(m$ST, function(s) as.numeric(s)^2)
names(vc) <- names(m$ST)
# marginal probabilities with the random effects at zero
p_h <- plogis(th[1]); p_ht <- plogis(th[2])
probs <- c(human = unname(p_h), tie = unname(p_ht - p_h), copilot = unname(1 - p_ht))
# probabilities integrated over the random effects (Monte Carlo, total variance)
set.seed(20261221)
tot <- sqrt(sum(vc)); z <- rnorm(200000, 0, tot)
pm <- c(human = mean(plogis(th[1] - z)), tie = mean(plogis(th[2] - z) - plogis(th[1] - z)),
        copilot = mean(1 - plogis(th[2] - z)))
# reduced models, for the likelihood comparison of each variance component
m_p <- clmm(y ~ 1 + (1 | paper), data = d); m_f <- clmm(y ~ 1 + (1 | field), data = d)
m0 <- clm(y ~ 1, data = d)
out <- list(model = "ordinal::clmm", formula = "y ~ 1 + (1|paper) + (1|field)", n = nrow(d),
  thresholds = as.list(th), thresholds_se = as.list(se),
  var_components = as.list(vc),
  prob_at_zero_random_effects = as.list(probs),
  prob_marginal_over_random_effects = as.list(pm),
  logLik = as.numeric(logLik(m)), AIC = AIC(m), converged = isTRUE(m$optRes$convergence == 0),
  loglik_paper_only = as.numeric(logLik(m_p)), loglik_field_only = as.numeric(logLik(m_f)),
  loglik_no_random = as.numeric(logLik(m0)),
  ordinal_version = as.character(packageVersion("ordinal")))
writeLines(toJSON(out, auto_unbox = TRUE, digits = 8, pretty = TRUE), args[2])
