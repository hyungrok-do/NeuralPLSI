# Cases of the scale-adjusted sandwich compared with Python's
# scale_adjusted_sandwich, live in test-python.R and through the stored results
# in scale-adjusted-python.txt in test-scale-adjusted.R. Each scores the helper
# data (n = 300) from a pilot fit near the truth, with a pilot link given on a
# grid, so the comparison does not depend on fitting.
adjusted_case <- function(family, adjust, m = 6, intercept = NULL, ties = FALSE,
                          link = "sine", grid = "float32") {
  id <- paste(c(family, adjust, if (adjust == "spline") paste0("m", m),
                if (!is.null(intercept)) "intercept", if (ties) "ties",
                if (link != "sine") link, if (grid != "float32") grid), collapse = "_")
  list(id = id, family = family, adjust = adjust, m = m, intercept = intercept, ties = ties,
       link = link, grid = grid)
}

adjusted_cases <- function() {
  cases <- list()
  for (family in all_families)
    for (adjust in c("none", "scale", "spline")) cases <- c(cases, list(adjusted_case(family, adjust)))
  for (adjust in c("none", "scale", "spline")) {
    cases <- c(cases, list(adjusted_case("continuous", adjust, intercept = 0.1),
                           adjusted_case("binary", adjust, intercept = -0.2)))
  }
  c(cases, list(adjusted_case("cox", "scale", ties = TRUE),
                adjusted_case("cox", "spline", ties = TRUE),
                adjusted_case("continuous", "spline", m = 10),
                adjusted_case("cox", "spline", m = 4),
                adjusted_case("binary", "scale", link = "linear"),
                adjusted_case("continuous", "spline", grid = "uniform")))
}

# The inputs of a case: the pilot link 1.1 sin(1.5 u) + 0.05 (the truth is
# sin(1.5 u)) or u on the float32 grid of link_grid(), or on a uniform grid of
# step 1/256; Cox times rounded to 1/16 for ties.
adjusted_inputs <- function(case) {
  data <- simulate(case$family, n = 300)
  if (case$ties) data$y[, "time"] <- round(data$y[, "time"] * 16) / 16 + 1 / 16
  beta <- c(0.6, -0.55, 0.52)
  grid <- if (case$grid == "uniform") seq(-10, 10, by = 1 / 256) else
    neuralplsi:::link_grid(data$x, beta)
  values <- if (case$link == "linear") grid else 1.1 * sin(1.5 * grid) + 0.05
  c(data, list(beta = beta, gamma = c(0.45, -0.25), grid = grid, values = values))
}

adjusted_r <- function(case, inputs = adjusted_inputs(case)) {
  neuralplsi:::scale_adjusted_sandwich(inputs$x, inputs$z, inputs$y, case$family, inputs$beta,
                                       inputs$gamma, inputs$grid, inputs$values, case$adjust,
                                       case$m, case$intercept)
}

# Writes each case for crosscheck.py <folder> adjusted: <id>.case (family,
# adjust, m, intercept or "none", n) and little-endian float64 arrays, row-major.
write_adjusted_inputs <- function(folder) {
  for (case in adjusted_cases()) {
    inputs <- adjusted_inputs(case)
    file <- function(name) file.path(folder, paste0(case$id, ".", name))
    writeLines(paste(case$family, case$adjust, case$m,
                     if (is.null(case$intercept)) "none" else sprintf("%.17g", case$intercept),
                     nrow(inputs$x)), file("case"))
    arrays <- list(x = t(inputs$x), z = t(inputs$z), y = if (is.matrix(inputs$y)) t(inputs$y) else inputs$y,
                   beta = inputs$beta, gamma = inputs$gamma, grid = inputs$grid, values = inputs$values)
    for (name in names(arrays))
      writeBin(as.double(arrays[[name]]), file(name), endian = "little")
  }
}

# Lines "<id> <key> <values>" of crosscheck.py adjusted, as a list of cases.
read_adjusted <- function(path) {
  lines <- grep("^#", readLines(path), value = TRUE, invert = TRUE)
  fields <- strsplit(lines, " ", fixed = TRUE)
  result <- list()
  for (f in fields) {
    value <- f[-(1:2)]
    if (!f[2] %in% c("directions", "dropped", "removed")) value <- as.numeric(value)
    if (is.null(result[[f[1]]])) result[[f[1]]] <- list()
    result[[f[1]]][[f[2]]] <- value
  }
  result
}

# Largest difference of a from e beyond rtol |e| + atol (at most 0 when close).
excess <- function(a, e, rtol, atol = 0) max(abs(a - e) - rtol * abs(e) - atol)

# Checks an R result against Python's: estimates and SEs within rtol (1e-8, or
# 1e-4 for the ill-conditioned spline step), the same directions and dropped
# columns. Returns the largest absolute and relative differences of the
# estimates and SEs.
expect_adjusted_match <- function(r, py, adjust, label) {
  rtol <- if (adjust == "spline") 1e-4 else 1e-8
  estimate <- c(r$beta_hat, r$gamma_hat, r$intercept_hat)
  se <- c(r$beta_se, r$gamma_se, r$intercept_se)
  py_estimate <- c(py$beta_hat, py$gamma_hat, py$intercept_hat)
  py_se <- c(py$beta_se, py$gamma_se, py$intercept_se)
  expect_identical(length(estimate), length(py_estimate), label = label)
  expect_lte(excess(estimate, py_estimate, rtol, 1e-12), 0, label = paste(label, "estimates"))
  expect_lte(excess(se, py_se, rtol), 0, label = paste(label, "SEs"))
  expect_lte(excess(c(r$cov), py$cov, rtol, rtol * 1e-3 * max(abs(py$cov))), 0,
             label = paste(label, "covariance"))
  expect_identical(r$directions, py$directions, label = paste(label, "directions"))
  expect_identical(as.character(names(r$dropped)), py$dropped, label = paste(label, "dropped"))
  expect_identical(as.character(names(r$removed_by_construction)), py$removed,
                   label = paste(label, "removed"))
  expect_equal(r$cond_scaled, py$cond_scaled, tolerance = 1e-2, label = paste(label, "condition"))
  both <- c(estimate, se)
  py_both <- c(py_estimate, py_se)
  c(abs = max(abs(both - py_both)), rel = max(abs(both - py_both) / abs(py_both)))
}
