# Empirical Bayes comparators of Section 3.5, applied to the data sets written by 01_simulate.py.
#
#   Rscript 04_comparators.R sim_922 922 0.05,0.10,0.15
#   Rscript 04_comparators.R sim_100 100 0.15
#
# For each data set, a mixed-effects logistic model with a random intercept and a random
# post-exposure change for each drug is fitted with glmmTMB. The standard error of each drug's
# change is taken from a parametric bootstrap (1,000 data sets drawn from the fitted model and
# refitted), the change divided by its standard error gives a two-sided normal p-value, and the
# p-values are adjusted with Bonferroni or Benjamini-Hochberg at each level given. The FDP of a
# replicate with no selections is 0. Results are written to comparators_<setting>.csv in the data
# folder, and the median, MAD, mean and Monte Carlo standard error are printed.
#
# Packages: glmmTMB, foreach, doParallel.

suppressPackageStartupMessages({
  library(foreach)
  library(doParallel)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("usage: Rscript 04_comparators.R <data folder> <922|100> <levels, e.g. 0.05,0.10,0.15>")
}
data_dir <- args[1]
setting <- args[2]
levels <- as.numeric(strsplit(args[3], ",")[[1]])
n_boot <- 1000
n_cores <- max(1, parallel::detectCores() - 1)

signals_922 <- c(4, 9, 11, 38, 48, 67, 69, 75, 77, 90, 103, 140,
                 141, 142, 144, 171, 174, 178, 186, 191, 197, 198, 216, 218, 231,
                 235, 240, 261, 286, 294, 311, 315, 316, 327, 334, 355, 384, 388,
                 400, 418, 422, 423, 434, 446, 458, 471, 476, 483, 485, 506, 510,
                 511, 542, 561, 577, 589, 590, 595, 604, 621, 638, 647, 652, 666,
                 697, 712, 717, 719, 731, 751, 753, 760, 764, 773, 775, 780, 796,
                 800, 802, 813, 838, 852, 879, 886, 902, 903, 906, 908, 918, 920) + 1
signals <- if (setting == "922") signals_922 else 1:20

files <- sort(list.files(data_dir, pattern = "^data_.*\\.csv$", full.names = TRUE))
if (length(files) == 0) stop("no data_*.csv files in ", data_dir)

screen_one <- function(path) {
  dat <- read.csv(path)
  dat$drug <- factor(dat$drug, levels = sort(unique(dat$drug)))
  n_drugs <- nlevels(dat$drug)
  form <- cbind(y, n - y) ~ age + sex + age_sex + time + (1 + time | drug)
  fit0 <- glmmTMB::glmmTMB(form, family = binomial, data = dat)
  eta <- predict(fit0, dat)
  # The random-effect vector alternates intercept and change, drug by drug.
  change <- function(fit) as.numeric(glmmTMB::getME(fit, "b"))[seq(2, 2 * n_drugs, 2)]
  est <- change(fit0)
  boot <- replicate(n_boot, {
    sim <- dat
    sim$y <- rbinom(nrow(dat), size = dat$n, prob = plogis(eta))
    change(glmmTMB::glmmTMB(form, family = binomial, data = sim))
  })
  se <- sqrt(rowMeans((boot - est)^2))
  p <- 2 * (1 - pnorm(abs(est / se)))
  truth <- as.numeric(levels(dat$drug)) %in% signals

  out <- NULL
  for (lev in levels) {
    for (method in c("bonferroni", "BH")) {
      chosen <- p.adjust(p, method = method) < lev
      tp <- sum(chosen & truth)
      out <- rbind(out, data.frame(
        file = basename(path), method = method, level = lev,
        n_selected = sum(chosen), power = tp / sum(truth),
        fdp = if (sum(chosen) > 0) (sum(chosen) - tp) / sum(chosen) else 0))
    }
  }
  out
}

cl <- makeCluster(n_cores)
registerDoParallel(cl)
results <- foreach(f = files, .combine = rbind, .errorhandling = "remove",
                   .packages = "glmmTMB") %dopar% screen_one(f)
stopCluster(cl)

write.csv(results, file.path(data_dir, paste0("comparators_", setting, ".csv")), row.names = FALSE)

for (lev in levels) {
  for (method in c("bonferroni", "BH")) {
    v <- results[results$method == method & results$level == lev,
                 c("n_selected", "power", "fdp")]
    summ <- rbind(
      median = apply(v, 2, median),
      MAD = apply(v, 2, mad, constant = 1),
      mean = colMeans(v),
      MCSE = apply(v, 2, sd) / sqrt(nrow(v)))
    cat(sprintf("\n%s at %.2f (%d replicates)\n", method, lev, nrow(v)))
    print(round(summ, 4))
  }
}
