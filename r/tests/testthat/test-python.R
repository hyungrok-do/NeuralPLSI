# Runs from a checkout, with PYTHON or python3 able to import the checkout's
# python/neuralplsi; skipped otherwise, or fails if NEURALPLSI_REQUIRE_PYTHON=true.
# SplinePLSI predictions multiply the engine's basis in R and in numpy, which sum
# in different orders, so they are compared to rounding error, not exactly. So
# are the scale-adjusted sandwiches, computed in R and in numpy.

# A function running the checkout's Python with the given arguments.
checkout_python <- function() {
  unavailable <- function(message) {
    if (identical(Sys.getenv("NEURALPLSI_REQUIRE_PYTHON"), "true")) stop(message)
    skip(message)
  }
  root <- checkout()
  if (is.null(root)) unavailable("not run from a NeuralPLSI checkout")
  python <- Sys.getenv("PYTHON", Sys.which("python3"))
  if (!nzchar(python)) unavailable("no Python found")
  env <- paste0("PYTHONPATH=", shQuote(file.path(root, "python")))
  run <- function(...) suppressWarnings(system2(python, c(...), env = env, stdout = FALSE,
                                                stderr = FALSE))
  if (run("-c", shQuote("import neuralplsi")) != 0)
    unavailable(paste(python, "cannot import the checkout's neuralplsi package"))
  run
}

# The scale-adjusted sandwich of a fit: the same link grid and engine values as
# Python's NeuralPLSI.inference_sandwich(), and the same estimates and SEs.
expect_adjusted_fit <- function(fit, name, read) {
  grid <- neuralplsi:::link_grid(fit$data$x, unname(fit$beta))
  expect_identical(grid, read(name, "adjusted_grid"))
  expect_identical(g_function(fit, grid), read(name, "adjusted_values"))
  for (adjust in c("spline", "scale")) {
    summary <- plsi_sandwich(fit, adjust = adjust)$sandwich$summary
    expected <- read(name, paste0("adjusted_", adjust))
    expect_identical(length(expected), 2L * nrow(summary))
    expect_lte(excess(c(summary[, "mean"], summary[, "se"]), expected,
                      if (adjust == "spline") 1e-4 else 1e-8, 1e-12), 0,
               label = paste(name, adjust))
  }
}

test_that("R and Python agree on fits, bootstrap draws, predictions and model files", {
  run <- checkout_python()
  folder <- tempfile("crosscheck")
  dir.create(folder)
  on.exit(unlink(folder, recursive = TRUE))
  path <- function(family, name) file.path(folder, paste0(family, ".", name))
  write <- function(values, family, name) writeBin(as.double(values), path(family, name),
                                                   endian = "little")
  read <- function(family, name, columns = 1) {
    values <- readBin(path(family, name), "double", file.size(path(family, name)) / 8,
                      endian = "little")
    if (columns == 1) values else matrix(values, ncol = columns, byrow = TRUE)
  }
  data <- lapply(stats::setNames(all_families, all_families), simulate)
  for (family in all_families) {
    d <- data[[family]]
    writeLines(paste(nrow(d$x), ncol(d$x), ncol(d$z)), path(family, "dims"))
    write(t(d$x), family, "x")
    write(t(d$z), family, "z")
    write(if (family == "cox") t(d$y) else d$y, family, "y")
  }
  script <- test_path("crosscheck.py")
  expect_identical(run(shQuote(script), shQuote(folder), "fit"), 0L)
  d <- data$continuous
  expect_identical(unname(coef(neuralplsi(d$x, d$z, d$y, seed = 7))), read("default", "coef"))
  for (family in all_families) {
    d <- data[[family]]
    fit <- small_fit(d, family, seed = 7)
    expect_identical(unname(coef(fit)), read(family, "coef"))
    expect_identical(predict(fit), read(family, "link"))
    expect_identical(predict(load_model(path(family, "py.nplsi")), d$x, d$z), read(family, "link"))
    boot <- plsi_bootstrap(fit, B = 4, seed = 3, n_jobs = 2)$bootstrap
    expect_identical(unname(boot$draws), read(family, "draws", 5))
    expect_adjusted_fit(fit, family, read)
    if (family == "continuous") {
      intercept <- small_fit(d, family, add_intercept = TRUE, seed = 7)
      expect_identical(unname(coef(intercept)), read("intercept", "coef"))
      expect_adjusted_fit(intercept, "intercept", read)
    }
    save_model(fit, path(family, "r.nplsi"))
    spline <- splineplsi(d$x, d$z, d$y, family = family, seed = 7)
    expect_identical(unname(c(coef(spline), spline$spline)), read(family, "spline"))
    for (values in list(list(predict(spline), read(family, "spline_link")),
                        list(g_function(spline, (-30:30) / 10), read(family, "spline_g")))) {
      expect_true(all(is.finite(values[[2]])))
      expect_equal(values[[1]], values[[2]], tolerance = 1e-12)
    }
    boot <- plsi_bootstrap(spline, B = 4, seed = 3, n_jobs = 2)$bootstrap
    expect_identical(unname(boot$draws), read(family, "spline_draws", 5))
  }
  expect_identical(run(shQuote(script), shQuote(folder), "load"), 0L)
  for (family in all_families)
    expect_identical(read(family, "r_link"), predict(small_fit(data[[family]], family, seed = 7)))
})

test_that("R and Python agree on the scale-adjusted sandwich for given links", {
  run <- checkout_python()
  folder <- tempfile("adjusted")
  dir.create(folder)
  on.exit(unlink(folder, recursive = TRUE))
  write_adjusted_inputs(folder)
  expect_identical(run(shQuote(test_path("crosscheck.py")), shQuote(folder), "adjusted"), 0L)
  python <- read_adjusted(file.path(folder, "adjusted.txt"))
  cases <- adjusted_cases()
  expect_setequal(names(python), vapply(cases, `[[`, "", "id"))
  for (case in cases) expect_adjusted_match(adjusted_r(case), python[[case$id]], case$adjust, case$id)
  # The stored results are those of this Python, up to the spline step's conditioning.
  stored <- read_adjusted(test_path("scale-adjusted-python.txt"))
  for (case in cases) {
    for (key in c("beta_hat", "gamma_hat", "beta_se", "gamma_se"))
      expect_lte(excess(stored[[case$id]][[key]], python[[case$id]][[key]],
                        if (case$adjust == "spline") 1e-4 else 1e-8, 1e-12), 0,
                 label = paste(case$id, key))
  }
})
