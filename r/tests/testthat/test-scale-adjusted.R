sa <- neuralplsi:::scale_adjusted_sandwich

test_that("the spline basis sums to one, reproduces cubics and has knots at the quantiles", {
  set.seed(4)
  u <- c(rnorm(3000, sd = 1.3), -4.2, 3.9)
  for (m in c(4, 6, 10)) {
    B <- neuralplsi:::index_basis(u, m)
    expect_identical(dim(B), c(length(u), as.integer(m)))
    expect_lt(max(abs(rowSums(B) - 1)), 1e-12)
    expect_equal(B[which.max(u), ], c(rep(0, m - 1), 1))
    for (power in 0:3) expect_lt(max(abs(stats::lm.fit(B, u^power)$residuals)), 1e-10)
    expect_lt(max(abs(B %*% neuralplsi:::greville(u, m) - u)), 1e-12)
    knots <- neuralplsi:::index_knots(u, m)
    expect_length(knots, m + 4)
    expect_identical(knots[c(1:4, m + 1:4)], rep(range(u), each = 4))
    expect_equal(knots[seq_len(m - 4) + 4],
                 unname(stats::quantile(u, seq_len(m - 4) / (m - 3), type = 7)), tolerance = 1e-14)
  }
  expect_error(neuralplsi:::index_knots(u, 3), "at least 4")
  expect_error(neuralplsi:::index_knots(rep(1, 10), 6), "no spread")
})

test_that("the link's slope and values follow numpy's gradient and interp", {
  grid <- neuralplsi:::link_grid(matrix(c(1, -2, 0.5, 3), 2), c(1, 1))
  expect_length(grid, 4001)
  expect_identical(grid[c(1, 4001)], c(-10, 10))
  expect_identical(.Call(neuralplsi:::C_as_float32, grid), grid)
  expect_false(all(diff(grid) == diff(grid)[1]))
  wide <- neuralplsi:::link_grid(matrix(c(20, -2, 0.5, 3), 2), c(1, 0))
  expect_identical(wide[4001], .Call(neuralplsi:::C_as_float32, 20.05))
  # Second-order differences are exact for quadratics inside, on any spacing.
  for (x in list(grid, seq(-10, 10, by = 1 / 256))) {
    slope <- neuralplsi:::numpy_gradient(x^2 - x, x)
    n <- length(x)
    expect_lt(max(abs(slope[-c(1, n)] - (2 * x[-c(1, n)] - 1))), 1e-9)
    expect_equal(slope[c(1, n)], c((x[2]^2 - x[2] - x[1]^2 + x[1]) / (x[2] - x[1]),
                                   (x[n]^2 - x[n] - x[n - 1]^2 + x[n - 1]) / (x[n] - x[n - 1])))
  }
  u <- c(-10, -3.3, 0, grid[17], 2.25, 10)
  values <- sin(grid)
  expect_equal(neuralplsi:::numpy_interp(u, grid, values), stats::approx(grid, values, u)$y,
               tolerance = 1e-14)
  expect_identical(neuralplsi:::numpy_interp(grid[c(17, 4001)], grid, values), values[c(17, 4001)])
  b <- c(0.6, -0.55, 0.52) / sqrt(sum(c(0.6, -0.55, 0.52)^2))
  T <- neuralplsi:::tangent_basis(b)
  expect_identical(dim(T), c(3L, 2L))
  expect_equal(crossprod(T), diag(2), tolerance = 1e-14)
  expect_lt(max(abs(drop(b %*% T))), 1e-14)
})

# Log-likelihoods for the derivative checks: Gaussian with unit variance,
# logistic, and the Breslow log partial likelihood by a direct loop.
loglik <- function(family, F, eta, y, theta) {
  lin <- eta + drop(F %*% theta)
  switch(family,
         continuous = -0.5 * sum((y - lin)^2),
         binary = sum(y * lin - pmax(lin, 0) - log1p(exp(-abs(lin)))),
         cox = sum(vapply(which(y[, 2] == 1), function(i)
           lin[i] - log(sum(exp(lin[y[, 1] >= y[i, 1]]))), 0)))
}

# The score of the case-weighted Breslow partial likelihood, by a direct loop.
cox_score_weighted <- function(F, eta, y, w) {
  r <- w * exp(eta)
  S <- numeric(ncol(F))
  for (i in which(y[, 2] == 1)) {
    risk <- y[, 1] >= y[i, 1]
    S <- S + w[i] * (F[i, ] - colSums(r[risk] * F[risk, , drop = FALSE]) / sum(r[risk]))
  }
  S
}

test_that("the family terms are the derivatives of the log-likelihood", {
  for (family in all_families) {
    data <- simulate(family, n = 60)
    if (family == "cox") data$y[, "time"] <- round(data$y[, "time"] * 4) / 4 + 0.25
    set.seed(1)
    F <- cbind(data$z, matrix(rnorm(180), 60, 3))
    eta <- 0.3 * rnorm(60)
    terms <- neuralplsi:::family_terms(family, F, eta, data$y)
    h <- 1e-6
    unit <- diag(5)
    gradient <- vapply(1:5, function(i)
      (loglik(family, F, eta, data$y, h * unit[i, ]) - loglik(family, F, eta, data$y, -h * unit[i, ])) /
        (2 * h), 0)
    expect_lt(max(abs(terms$S - gradient)), 1e-6 * max(1, abs(gradient)))
    score <- function(theta) neuralplsi:::family_terms(family, F, eta + drop(F %*% theta), data$y)$S
    hessian <- vapply(1:5, function(i) (score(h * unit[i, ]) - score(-h * unit[i, ])) / (2 * h),
                      numeric(5))
    expect_lt(max(abs(terms$A + hessian)), 1e-6 * max(abs(terms$A)))
    expect_equal(terms$A, t(terms$A), tolerance = 1e-12)
    expect_gt(min(eigen(terms$C, symmetric = TRUE, only.values = TRUE)$values), -1e-10)
    if (family != "cox") {
      e <- data$y - (if (family == "continuous") eta else stats::plogis(eta))
      G <- sweep(F * e, 2, colMeans(F * e))
      expect_equal(terms$C, crossprod(G), tolerance = 1e-12)
    } else {
      # Lin and Wei's residuals are the derivatives of the score in the case weights.
      expect_lt(length(unique(data$y[, 1])), 60)
      expect_equal(cox_score_weighted(F, eta, data$y, rep(1, 60)), terms$S, tolerance = 1e-10)
      Q <- t(vapply(1:60, function(i) {
        w <- rep(1, 60)
        w[i] <- 1 + h
        up <- cox_score_weighted(F, eta, data$y, w)
        w[i] <- 1 - h
        (up - cox_score_weighted(F, eta, data$y, w)) / (2 * h)
      }, numeric(5)))
      expect_equal(colSums(Q), terms$S, tolerance = 1e-6)
      expect_equal(crossprod(Q), terms$C, tolerance = 1e-6)
    }
  }
})

test_that("every adjustment scores every family, with the intercept only where identified", {
  z <- stats::qnorm(0.975)
  for (case in adjusted_cases()) {
    out <- adjusted_r(case)
    label <- case$id
    expect_equal(sum(out$beta_hat^2), 1, label = label)
    expect_length(out$beta_se, 3)
    expect_length(out$gamma_se, 2)
    reported <- !is.null(case$intercept) && case$adjust != "spline"
    expect_identical(!is.null(out$intercept_hat), reported, label = label)
    expect_identical(!is.null(out$intercept_se), reported, label = label)
    expect_identical(!is.null(out$intercept_pilot), !is.null(case$intercept), label = label)
    expect_identical(dim(out$cov), rep(5L + reported, 2), label = label)
    se <- c(out$beta_se, out$gamma_se, out$intercept_se)
    expect_true(all(is.finite(se) & se > 0), label = label)
    expect_equal(sqrt(diag(out$cov)), se, tolerance = 1e-12, label = label)
    # The covariance of the unit vector beta has no radial component.
    expect_lt(max(abs(out$cov[1:3, 1:3] %*% out$beta_hat)), 1e-12 * max(abs(out$cov)), label = label)
    if (case$link == "linear") {
      expect_identical(out$directions, "v")
      expect_identical(names(out$dropped), "j")
      expect_match(out$dropped[["j"]], "^redundant \\(relative residual information")
      expect_null(out$input_scale)
    } else if (case$adjust == "spline") {
      constant <- !is.null(case$intercept) || case$family == "cox"
      expect_identical(out$directions, c("v", "j", paste0("s", seq_len(case$m - constant)),
                                         paste0("ds", seq_len(case$m - 1))), label = label)
      expect_identical(names(out$removed_by_construction),
                       c(if (constant) paste0("s", case$m), paste0("ds", case$m)), label = label)
      expect_identical(out$m, as.integer(case$m))
    } else {
      expect_identical(out$directions, if (case$adjust == "scale") c("v", "j") else character(0),
                       label = label)
      expect_null(out$m)
    }
    if (case$adjust != "none" && case$link != "linear")
      expect_equal(out$output_scale, 1 + out$direction_coef[["v"]])
    expect_identical(out$large_step, out$step_se_max > 3)
    expect_false(out$sign_flag)
  }
})

test_that("the step handles two exposures and no covariates", {
  for (family in all_families) {
    data <- simulate(family, n = 300)
    x <- data$x[, 1:2]
    grid <- neuralplsi:::link_grid(x, c(0.6, -0.55))
    for (adjust in c("none", "scale", "spline")) {
      out <- sa(x, matrix(0, 300, 0), data$y, family, c(0.6, -0.55), numeric(0), grid,
                1.1 * sin(1.5 * grid) + 0.05, adjust)
      expect_equal(sum(out$beta_hat^2), 1)
      expect_length(out$gamma_hat, 0)
      expect_identical(dim(out$cov), c(2L, 2L))
      expect_true(all(out$beta_se > 0))
    }
  }
})

test_that("the step does not depend on the basis of the tangent plane", {
  # Rotating the exposures by Q and beta by Q keeps the index and changes the
  # tangent basis: beta and its covariance rotate, gamma stays.
  set.seed(5)
  Q <- qr.Q(qr(matrix(rnorm(9), 3)))
  for (case in adjusted_cases()[1:9]) {
    inputs <- adjusted_inputs(case)
    base <- adjusted_r(case, inputs)
    inputs$x <- inputs$x %*% t(Q)
    inputs$beta <- drop(Q %*% inputs$beta)
    rotated <- adjusted_r(case, inputs)
    tol <- if (case$adjust == "spline") 1e-6 else 1e-10
    expect_equal(rotated$beta_hat, drop(Q %*% base$beta_hat), tolerance = tol)
    expect_equal(rotated$gamma_hat, base$gamma_hat, tolerance = tol)
    expect_equal(rotated$gamma_se, base$gamma_se, tolerance = tol)
    expect_equal(rotated$cov[1:3, 1:3], Q %*% base$cov[1:3, 1:3] %*% t(Q), tolerance = tol)
    expect_identical(rotated$directions, base$directions)
  }
})

test_that("the unadjusted step from the maximizer stays put", {
  case <- adjusted_case("continuous", "none")
  inputs <- adjusted_inputs(case)
  for (i in 1:25) {
    out <- adjusted_r(case, inputs)
    inputs$beta <- out$beta_hat
    inputs$gamma <- out$gamma_hat
  }
  again <- adjusted_r(case, inputs)
  expect_lt(max(abs(again$beta_hat - inputs$beta)), 1e-9)
  expect_lt(max(abs(again$gamma_hat - inputs$gamma)), 1e-9)
})

test_that("the scale-adjusted step refuses invalid inputs", {
  i <- adjusted_inputs(adjusted_case("binary", "scale"))
  run <- function(x = i$x, z = i$z, y = i$y, family = "binary", beta = i$beta, grid = i$grid,
                  values = i$values, ...)
    sa(x, z, y, family, beta, i$gamma, grid, values, ...)
  expect_error(run(grid = rev(i$grid)), "strictly increasing")
  expect_error(run(x = 10 * i$x, grid = i$grid[1500:2500], values = i$values[1500:2500]),
               "outside the link grid")
  expect_error(run(values = i$values[-1]), "matching vectors")
  expect_error(run(y = rep(0, 300)), "both classes")
  expect_error(run(z = cbind(i$z[, 1], i$z[, 1])), "singular")
  expect_error(run(beta = i$beta[1:2]), "match the columns")
  expect_error(run(x = i$x[, 1, drop = FALSE], beta = 1), "at least two exposures")
  expect_error(run(adjust = "bootstrap"), "should be one of")
  expect_error(run(adjust = "spline", m = 3), "m must be an integer >= 4")
  expect_error(run(adjust = "spline", m = 6.5), "m must be an integer >= 4")
  cox <- adjusted_inputs(adjusted_case("cox", "scale"))
  expect_error(run(y = cbind(cox$y[, 1], 0), family = "cox"), "at least one event")
  expect_error(run(y = cox$y, family = "cox", intercept = 0), "no intercept")
})

test_that("the step agrees with the stored results of Python's scale_adjusted_sandwich", {
  # Python's results on these inputs, stored so that the comparison runs without
  # Python; test-python.R compares with the checkout's Python itself.
  stored <- read_adjusted(test_path("scale-adjusted-python.txt"))
  cases <- adjusted_cases()
  expect_setequal(names(stored), vapply(cases, `[[`, "", "id"))
  for (case in cases) {
    inputs <- adjusted_inputs(case)
    expect_equal(c(sum(inputs$x), sum(inputs$z), sum(inputs$y), sum(inputs$grid), sum(inputs$values)),
                 stored[[case$id]]$inputs, tolerance = 1e-12, label = paste(case$id, "inputs"))
    expect_adjusted_match(adjusted_r(case, inputs), stored[[case$id]], case$adjust, case$id)
  }
})

test_that("plsi_sandwich gives the scale-adjusted sandwich of the fitted link", {
  for (family in all_families) {
    data <- simulate(family)
    fit <- small_fit(data, family)
    grid <- neuralplsi:::link_grid(data$x, unname(fit$beta))
    for (adjust in c("spline", "scale")) {
      s <- plsi_sandwich(fit, adjust = adjust)$sandwich
      direct <- sa(data$x, data$z, data$y, family, unname(fit$beta), unname(fit$gamma), grid,
                   g_function(fit, grid), adjust)
      expect_identical(s$adjust, adjust)
      expect_identical(s$m, if (adjust == "spline") 6L)
      expect_identical(unname(s$summary[, "mean"]), c(direct$beta_hat, direct$gamma_hat))
      expect_identical(unname(s$summary[, "se"]), c(direct$beta_se, direct$gamma_se))
      expect_identical(unname(s$cov), direct$cov)
      expect_identical(rownames(s$summary), names(coef(fit)))
      expect_identical(dimnames(s$cov), list(names(coef(fit)), names(coef(fit))))
      for (key in c("directions", "dropped", "removed_by_construction", "cond_scaled",
                    "step_se_max", "large_step", "output_scale", "input_scale"))
        expect_identical(s[[key]], direct[[key]], label = paste(family, adjust, key))
    }
  }
  # The default is the spline adjustment with m = 6; x, z and y can be passed.
  data <- simulate("binary")
  fit <- small_fit(data, "binary")
  default <- plsi_sandwich(fit)$sandwich
  expect_identical(default, plsi_sandwich(fit, adjust = "spline", m = 6)$sandwich)
  expect_identical(default, plsi_sandwich(fit, data$x[, 3:1], data$z, data$y)$sandwich)
  expect_false(identical(plsi_sandwich(fit, m = 5)$sandwich$summary, default$summary))
  expect_identical(plsi_sandwich(fit, level = 0.9)$sandwich$summary[, "se"], default$summary[, "se"])
})

test_that("the intercept is reported with the scale terms and not with the spline terms", {
  data <- simulate("continuous")
  fit <- small_fit(data, "continuous", add_intercept = TRUE)
  spline <- plsi_sandwich(fit)
  scale <- plsi_sandwich(fit, adjust = "scale")
  kept <- setdiff(names(coef(fit)), "(Intercept)")
  expect_identical(rownames(spline$sandwich$summary), kept)
  expect_identical(rownames(spline$sandwich$cov), kept)
  expect_identical(rownames(scale$sandwich$summary), names(coef(fit)))
  expect_identical(names(spline$sandwich$removed_by_construction), c("s6", "ds6"))
  table <- summary(spline)$coefficients
  expect_identical(rownames(table), kept)
  expect_identical(summary(spline)$blocks, c(rep("beta", 3), rep("gamma", 2)))
  expect_output(print(summary(spline)), "intercept is not identified with the spline terms")
  expect_identical(rownames(confint(spline, level = 0.8)), kept)
  expect_identical(rownames(summary(scale)$coefficients), names(coef(fit)))
  expect_output(print(summary(scale)), "Intercept:")
})

test_that("summary() and confint() are centered on the updated estimates", {
  data <- simulate("cox")
  fit <- small_fit(data, "cox")
  adjusted <- plsi_sandwich(fit, level = 0.9)
  s <- adjusted$sandwich
  expect_identical(coef(adjusted), coef(fit))
  expect_identical(predict(adjusted), predict(fit))
  expect_false(isTRUE(all.equal(unname(s$summary[, "mean"]), unname(coef(fit)), tolerance = 1e-8)))
  table <- summary(adjusted)$coefficients
  expect_identical(table[, "Estimate"], s$summary[, "mean"])
  expect_identical(colnames(table), c("Estimate", "Std. Error", "5 %", "95 %"))
  expect_identical(unname(table[, 3:4]), unname(s$summary[, c("lower", "upper")]))
  expect_identical(unname(confint(adjusted)), unname(s$summary[, c("lower", "upper")]))
  wider <- confint(adjusted, level = 0.99)
  z <- stats::qnorm(0.995)
  expect_equal(unname(wider[, 1]), unname(s$summary[, "mean"] - z * s$summary[, "se"]))
  expect_equal(unname(rowMeans(wider)), unname(s$summary[, "mean"]))
  expect_output(print(adjusted), "Scale-adjusted sandwich \\(spline terms, m = 6\\)")
  expect_output(print(summary(adjusted)),
                "Scale-adjusted sandwich \\(spline terms, m = 6\\): 90% Wald intervals at the updated estimates")
  expect_output(print(summary(plsi_sandwich(fit, adjust = "scale"))),
                "Scale-adjusted sandwich \\(scale terms\\): 95% Wald intervals at the updated estimates; output scale")
  # With a bootstrap attached, "auto" uses it, centered on the fit.
  both <- plsi_bootstrap(adjusted, B = 5, n_jobs = 1)
  expect_identical(summary(both)$coefficients[, "Estimate"], coef(fit))
  expect_identical(summary(both, inference = "sandwich")$coefficients, table)
  expect_identical(confint(both, inference = "sandwich", level = 0.99), wider)
})

test_that("method applies only to adjust = \"none\", which is the sandwich at the fit", {
  data <- simulate("binary")
  fit <- small_fit(data, "binary", add_intercept = TRUE)
  for (method in c("full", "frozen")) {
    expect_error(plsi_sandwich(fit, method = method), "use adjust = \"none\"")
    expect_error(plsi_sandwich(fit, adjust = "scale", method = method), "use adjust = \"none\"")
  }
  expect_error(plsi_sandwich(fit, adjust = "fixed"), "should be one of")
  expect_error(plsi_sandwich(fit, m = 3), "m must be an integer >= 4")
  expect_identical(plsi_sandwich(fit, adjust = "scale", m = 3)$sandwich$adjust, "scale")
  for (method in c("auto", "full", "frozen")) {
    s <- plsi_sandwich(fit, adjust = "none", method = method, level = 0.9, n_jobs = 1)$sandwich
    engine <- .Call(neuralplsi:::C_sandwich, neuralplsi:::engine(fit), fit$data$x, fit$data$z,
                    fit$data$y, as.integer(method == "frozen"), 1L)
    expect_identical(names(s), c("adjust", "method", "level", "summary", "newton_beta",
                                 "newton_gamma", "min_eigenvalue", "gradient_norm"))
    expect_identical(s$adjust, "none")
    expect_identical(s$method, if (method == "auto") "full" else method)
    expect_identical(s$summary, neuralplsi:::wald_summary(
      coef(fit), stats::setNames(engine$se, names(coef(fit))), 0.9))
    expect_identical(c(s$newton_beta, s$newton_gamma, s$min_eigenvalue, s$gradient_norm),
                     engine$diagnostics[1:4])
  }
  none <- plsi_sandwich(fit, adjust = "none")
  expect_identical(summary(none)$coefficients[, "Estimate"], coef(fit))
  expect_output(print(none), "Sandwich \\(full\\); see summary")
})
