# The scale-adjusted sandwich, a port of python/neuralplsi/scale_adjusted.py.
#
# After a fit, hold the fitted link g fixed and take one Fisher-scoring step in
# gamma (with the intercept, if the model has one) and in the tangent
# coordinates of beta on the unit sphere, together with directions that let the
# link adjust, so that the uncertainty of the fitted link enters the standard
# errors of beta and gamma:
#
#   "none"    no extra direction: the link is held fixed
#   "scale"   v = g(u), the link's output scale, and j = u g'(u), its input scale
#   "spline"  v, j, the m cubic B-splines S_1..S_m of the index and r S_1..r S_m,
#             with r = g'(u), which let the scale adjustment vary along the index
#
# with u = x beta the fitted index. S_m has m - 4 interior knots at the empirical
# quantiles k/(m-3), k = 1..m-4, of u, and boundary knots at its minimum and
# maximum, each repeated four times.
#
# With F the step's design (gamma, the p - 1 tangent coordinates of beta, then
# the extra directions), s the score of the log-likelihood in the linear
# predictor and W its negative derivative (least squares, logistic, or the
# Breslow partial likelihood),
#
#   S = F's,  A = F'WF,  C = sum_i q_i q_i',  Delta = A^-1 S,  V = A^-1 C A^-1,
#
# at the fitted predictor g(u) + z gamma, with q_i row i's centered score
# contribution (for Cox outcomes, Lin and Wei's score residual). The updated beta
# is (beta + T Delta_d) / |beta + T Delta_d|, with T an orthonormal basis of the
# tangent plane, and the covariance of (beta, gamma) is J V J', with J the
# Jacobian of that map.
#
# Two exact redundancies are removed by construction: the last r S_m column
# (j = sum_k greville_k r S_k), and, for Cox outcomes or a model with an
# intercept, the last S_m column (sum_k S_k = 1). Any other extra direction whose
# relative residual information after the earlier columns is at most 1e-12 is
# dropped and reported; the step fails if the information is singular or its
# unit-diagonal condition number exceeds 1e12. With "spline" and an intercept,
# the intercept is not identified (it takes the place of the removed S_m column)
# and is not reported.
#
# The arithmetic follows numpy's where it can change the result beyond rounding:
# np.linspace and the float32 rounding of the link grid, np.gradient for the
# slope of the link, np.interp, and np.quantile for the knots.

adjust_policy <- list(redundant_relative_information = 1e-12, condition_limit = 1e12,
                      large_step_se = 3)
# The link is evaluated on 4001 points over [-a, a], a = max(10, max|u| + 0.05), at
# float32-representable abscissae (the engine evaluates the link in float32).
adjust_grid <- list(points = 4001L, half_width_min = 10, margin = 0.05)
spline_degree <- 3L

# ----------------------------------------------------------------- the spline basis

# np.quantile(x, probs) with the default linear method (R's type 7), computed in
# numpy's order of operations.
numpy_quantile <- function(x, probs) {
  x <- sort(x)
  n <- length(x)
  index <- (n - 1) * probs
  below <- floor(index)
  t <- index - below
  top <- index >= n - 1
  a <- x[ifelse(top, n, below + 1)]
  b <- x[ifelse(top, n, below + 2)]
  diff <- b - a
  ifelse(t >= 0.5, b - diff * (1 - t), a + diff * t)
}

# Knots of index_basis(): the minimum and maximum of u, each four times, and m - 4
# interior knots at the empirical quantiles k/(m-3), k = 1..m-4.
index_knots <- function(u, m) {
  if (m < spline_degree + 1L)
    stop(sprintf("A cubic B-spline basis needs at least %d functions", spline_degree + 1L),
         call. = FALSE)
  low <- min(u)
  high <- max(u)
  if (!(high > low)) stop("The index has no spread", call. = FALSE)
  inner <- if (m > spline_degree + 1L)
    numpy_quantile(u, seq_len(m - spline_degree - 1L) / (m - spline_degree)) else numeric(0)
  c(rep(low, spline_degree + 1L), inner, rep(high, spline_degree + 1L))
}

# n x m cubic B-spline design of u (rows sum to one, also at max(u)).
index_basis <- function(u, m) {
  splines::splineDesign(index_knots(u, m), u, ord = spline_degree + 1L, outer.ok = TRUE)
}

# Greville abscissae of index_basis(): u = index_basis(u, m) %*% greville(u, m).
greville <- function(u, m) {
  t <- index_knots(u, m)
  vapply(seq_len(length(t) - spline_degree - 1L),
         function(k) mean(t[k + seq_len(spline_degree)]), 0)
}

# ----------------------------------------------------------------- the fitted link

# Orthonormal columns spanning the complement of the unit vector b (p x (p - 1)),
# from the full SVD of b' as in Python. The step does not depend on the basis.
tangent_basis <- function(b) {
  t(La.svd(matrix(b, 1L), nu = 1L, nv = length(b))$vt[-1L, , drop = FALSE])
}

# np.linspace(-a, a, 4001) rounded to float32, a = max(10, max|u| + 0.05).
link_grid <- function(x, beta) {
  u <- drop(x %*% (beta / sqrt(sum(beta^2))))
  a <- max(adjust_grid$half_width_min, max(abs(u)) + adjust_grid$margin)
  points <- adjust_grid$points
  grid <- (0:(points - 1L)) * ((a - (-a)) / (points - 1L)) + (-a)
  grid[points] <- a
  .Call(C_as_float32, grid)
}

# np.gradient(f, x) with edge_order = 1: second-order differences inside
# (numpy's formula for unequal spacing, unless every spacing is equal), and
# one-sided differences at the ends.
numpy_gradient <- function(f, x) {
  n <- length(f)
  dx <- diff(x)
  inside <- 2:(n - 1L)
  out <- numeric(n)
  if (all(dx == dx[1L])) {
    out[inside] <- (f[inside + 1L] - f[inside - 1L]) / (2 * dx[1L])
    out[1L] <- (f[2L] - f[1L]) / dx[1L]
    out[n] <- (f[n] - f[n - 1L]) / dx[1L]
  } else {
    dx1 <- dx[-(n - 1L)]
    dx2 <- dx[-1L]
    a <- -(dx2) / (dx1 * (dx1 + dx2))
    b <- (dx2 - dx1) / (dx1 * dx2)
    c <- dx1 / (dx2 * (dx1 + dx2))
    out[inside] <- a * f[inside - 1L] + b * f[inside] + c * f[inside + 1L]
    out[1L] <- (f[2L] - f[1L]) / dx[1L]
    out[n] <- (f[n] - f[n - 1L]) / dx[n - 1L]
  }
  out
}

# np.interp(u, x, f) for u within [x[1], x[n]].
numpy_interp <- function(u, x, f) {
  n <- length(x)
  j <- findInterval(u, x)
  out <- numeric(length(u))
  last <- j >= n
  out[last] <- f[n]
  i <- which(!last)
  k <- j[i]
  slope <- (f[k + 1L] - f[k]) / (x[k + 1L] - x[k])
  value <- slope * (u[i] - x[k]) + f[k]
  exact <- u[i] == x[k]
  value[exact] <- f[k][exact]
  out[i] <- value
  out
}

# The fitted link and its slope at u, by linear interpolation of the values and
# of their numerical gradient on the grid. Evaluation outside the grid is refused.
link_at <- function(u, grid, values) {
  if (!is.numeric(grid) || !is.numeric(values) || is.matrix(grid) || is.matrix(values) ||
      length(grid) != length(values) || length(grid) < 3L)
    stop("The link grid and its values must be matching vectors of length >= 3", call. = FALSE)
  grid <- as.double(grid)
  values <- as.double(values)
  if (!all(is.finite(grid)) || !all(is.finite(values)))
    stop("The link grid and its values must be finite", call. = FALSE)
  if (!all(diff(grid) > 0)) stop("The link grid must be strictly increasing", call. = FALSE)
  n <- length(grid)
  if (min(u) < grid[1L] || max(u) > grid[n])
    stop(sprintf("Index values [%.4g, %.4g] fall outside the link grid [%.4g, %.4g]",
                 min(u), max(u), grid[1L], grid[n]), call. = FALSE)
  slope <- numpy_gradient(values, grid)
  list(value = numpy_interp(u, grid, values), slope = numpy_interp(u, grid, slope))
}

# ----------------------------------------------------------------- family terms

check_rows <- function(x, z, y, family) {
  if (!is.matrix(x) || !is.matrix(z) || nrow(z) != nrow(x) || NROW(y) != nrow(x))
    stop("x, z and y must have matching row counts", call. = FALSE)
  if (!all(is.finite(x)) || !all(is.finite(z)) || !all(is.finite(y)))
    stop("x, z and y must be finite", call. = FALSE)
  if (family == "continuous") {
    if (is.matrix(y)) stop("Continuous outcomes are a vector", call. = FALSE)
  } else if (family == "binary") {
    if (is.matrix(y) || !all(y %in% c(0, 1)))
      stop("Binary outcomes must be coded 0/1", call. = FALSE)
    if (min(y) == max(y)) stop("Binary outcomes need both classes", call. = FALSE)
  } else if (family == "cox") {
    if (!is.matrix(y) || ncol(y) != 2L)
      stop("Cox outcomes are (time, event) rows", call. = FALSE)
    if (!all(y[, 2L] %in% c(0, 1))) stop("Cox events must be coded 0/1", call. = FALSE)
    if (!any(y[, 2L] == 1)) stop("Cox outcomes need at least one event", call. = FALSE)
  } else {
    stop(sprintf("Unsupported family \"%s\"", family), call. = FALSE)
  }
}

centered <- function(M) sweep(M, 2L, colMeans(M))

# Least-squares score, information and centered row contributions. A is F'F
# without the error variance, which cancels in A^-1 C A^-1.
continuous_terms <- function(F, eta, y) {
  e <- y - eta
  G <- centered(F * e)
  list(S = drop(crossprod(F, e)), A = crossprod(F), C = crossprod(G))
}

# Logistic score, information and centered row contributions.
binary_terms <- function(F, eta, y) {
  p <- stats::plogis(eta)
  e <- y - p
  G <- centered(F * e)
  list(S = drop(crossprod(F, e)), A = crossprod(F * (p * (1 - p)), F), C = crossprod(G))
}

column_cumsum <- function(M) {
  for (k in seq_len(ncol(M))) M[, k] <- cumsum(M[, k])
  M
}

# Breslow partial-likelihood score, information and the outer products of Lin
# and Wei's score residuals. The risk set at a distinct time t is every row with
# time >= t (ties included). Columns are centered first, which changes nothing
# and keeps the information's two terms from cancelling.
cox_terms <- function(F, eta, y) {
  n <- nrow(F)
  order <- order(-y[, 1L])
  t <- y[order, 1L]
  d <- y[order, 2L]
  Fs <- sweep(F[order, , drop = FALSE], 2L, colMeans(F))
  r <- exp(eta[order] - max(eta))
  start <- c(TRUE, t[-1L] != t[-n])
  group <- cumsum(start)
  ends <- c(which(start)[-1L] - 1L, n)
  S0 <- cumsum(r)[ends]
  S1 <- column_cumsum(r * Fs)[ends, , drop = FALSE]
  dg <- vapply(split(d, group), sum, 0, USE.NAMES = FALSE)
  events <- dg > 0
  if (!all(is.finite(S0)) || !all(S0[events] > 0))
    stop("Zero or non-finite risk-set denominator", call. = FALSE)
  mu <- S1 / S0
  S <- drop(crossprod(Fs, d)) - drop(crossprod(mu, dg))
  c <- ifelse(events, dg / S0, 0)
  reverse <- rev(seq_along(c))
  cc <- rev(cumsum(c[reverse]))
  cm <- column_cumsum((c * mu)[reverse, , drop = FALSE])[reverse, , drop = FALSE]
  a <- r * cc[group]
  A <- crossprod(Fs * a, Fs) - crossprod(mu * dg, mu)
  q <- d * (Fs - mu[group, , drop = FALSE]) -
    r * (Fs * cc[group] - cm[group, , drop = FALSE])
  list(S = S, A = A, C = crossprod(q))
}

family_terms <- function(family, F, eta, y) {
  switch(family, continuous = continuous_terms(F, eta, y), binary = binary_terms(F, eta, y),
         cox = cox_terms(F, eta, y))
}

# ----------------------------------------------------------------- the step

# Names of the extra directions, in order, and the reasons for those removed by
# construction (a named character vector).
extra_directions <- function(adjust, family, m = 6L, intercept = FALSE) {
  if (adjust == "none") return(list(names = character(0), removed = character(0)))
  if (adjust == "scale") return(list(names = c("v", "j"), removed = character(0)))
  s <- paste0("s", seq_len(m))
  ds <- paste0("ds", seq_len(m))
  removed <- stats::setNames("redundant by construction (j = sum_k greville_k r S_k)", ds[m])
  constant <- if (family == "cox")
    "constant by construction (sum_k S_k = 1, zero after the risk-set centering)"
  else if (intercept) "redundant by construction (sum_k S_k = 1, the intercept column)"
  if (!is.null(constant)) {
    removed <- c(stats::setNames(constant, s[m]), removed)
    s <- s[-m]
  }
  list(names = c("v", "j", s, ds[-m]), removed = removed)
}

# Unit-diagonal scaling of a symmetric matrix: s, s M s and its eigenvalues, or
# NULL when a diagonal entry is not positive.
scaled_information <- function(M) {
  d <- diag(M)
  if (!all(d > 0)) return(NULL)
  s <- 1 / sqrt(d)
  Ms <- sweep(M * s, 2L, s, "*")
  list(s = s, Ms = Ms,
       values = eigen((Ms + t(Ms)) / 2, symmetric = TRUE, only.values = TRUE)$values)
}

# Keep the base columns and each extra column whose information, after
# projecting off the columns kept before it, is not negligible.
select_columns <- function(A, n_base, n_extra, policy = adjust_policy) {
  tol <- policy$redundant_relative_information
  keep <- seq_len(n_base)
  checked <- scaled_information(A[keep, keep, drop = FALSE])
  if (is.null(checked) || min(checked$values) <= max(checked$values) / policy$condition_limit)
    stop("The information of beta and gamma is singular or ill-conditioned", call. = FALSE)
  dropped <- character(0)
  for (column in n_base + seq_len(n_extra)) {
    a <- A[column, column]
    if (!is.finite(a) || a < 0) stop("Indefinite information in an extra direction", call. = FALSE)
    if (a == 0) {
      dropped[as.character(column)] <- "zero column"
      next
    }
    cross <- A[keep, column]
    rel <- (a - sum(cross * solve(A[keep, keep, drop = FALSE], cross, tol = 0))) / a
    if (rel <= tol) {
      dropped[as.character(column)] <-
        sprintf("redundant (relative residual information %.3g <= %g)", rel, tol)
      next
    }
    keep <- c(keep, column)
  }
  list(keep = keep, dropped = dropped)
}

chol_solve <- function(R, b) backsolve(R, backsolve(R, b, transpose = TRUE))

# The scale-adjusted sandwich from any fitted PLSI. x, z, y: the rows the model
# was fitted on (y a (time, status) matrix for Cox). beta, gamma: the fitted
# index weights (re-normalized here) and linear coefficients. grid, values: the
# fitted link on a strictly increasing grid covering every index value, without
# the intercept. intercept: the fitted intercept, for a model with one.
# Returns the updated estimates (beta_hat, gamma_hat, and intercept_hat when
# reported), their standard errors, the covariance `cov` of (beta, gamma[,
# intercept]), the starting values (beta_pilot, gamma_pilot, intercept_pilot) and
# diagnostics, named as in Python.
scale_adjusted_sandwich <- function(x, z, y, family, beta, gamma, grid, values,
                                    adjust = c("spline", "scale", "none"), m = 6,
                                    intercept = NULL) {
  adjust <- match.arg(adjust)
  policy <- adjust_policy
  if (adjust == "spline") m <- as_count(m, "m", spline_degree + 1L)
  if (!is.null(intercept) && family == "cox")
    stop("A Cox partial likelihood has no intercept", call. = FALSE)
  extra <- extra_directions(adjust, family, m, !is.null(intercept))
  names <- extra$names
  check_rows(x, z, y, family)
  storage.mode(x) <- storage.mode(z) <- "double"
  beta <- as.double(beta)
  gamma <- as.double(gamma)
  n <- nrow(x)
  p <- ncol(x)
  q0 <- ncol(z)
  if (length(beta) != p || length(gamma) != q0)
    stop("beta and gamma must match the columns of x and z", call. = FALSE)
  if (p < 2L) stop("The index needs at least two exposures", call. = FALSE)
  if (!is.null(intercept)) {
    z <- cbind(z, 1)
    gamma <- c(gamma, as.double(intercept)[1L])
  }
  q <- ncol(z)
  norm <- sqrt(sum(beta^2))
  if (!(norm > 0)) stop("The fitted beta is zero", call. = FALSE)
  b <- beta / norm
  T <- tangent_basis(b)
  u <- drop(x %*% b)
  link <- link_at(u, grid, values)
  v <- link$value
  r <- link$slope
  eta <- v + drop(z %*% gamma)
  F <- cbind(z, r * (x %*% T))
  if (length(names)) {
    columns <- list(v = v, j = u * r)
    if (adjust == "spline") {
      B <- index_basis(u, m)
      for (k in seq_len(m)) {
        columns[[paste0("s", k)]] <- B[, k]
        columns[[paste0("ds", k)]] <- r * B[, k]
      }
    }
    F <- cbind(F, do.call(cbind, unname(columns[names])))
  }
  dimnames(F) <- NULL
  terms <- family_terms(family, F, eta, y)
  n_base <- q + p - 1L
  selected <- select_columns(terms$A, n_base, length(names), policy)
  keep <- selected$keep

  Ak <- terms$A[keep, keep, drop = FALSE]
  Sk <- terms$S[keep]
  Ck <- terms$C[keep, keep, drop = FALSE]
  scaled <- scaled_information(Ak)
  s <- scaled$s
  if (min(scaled$values) <= 0) stop("Indefinite information", call. = FALSE)
  cond <- max(scaled$values) / min(scaled$values)
  if (cond > policy$condition_limit)
    stop(sprintf(paste("Ill-conditioned information (scaled condition number %.3g);",
                       "try adjust = \"scale\" or a smaller m"), cond), call. = FALSE)
  R <- chol((scaled$Ms + t(scaled$Ms)) / 2)
  delta <- s * chol_solve(R, s * Sk)
  Ainv <- s * chol_solve(R, diag(s, length(s)))
  Ainv <- (Ainv + t(Ainv)) / 2
  V <- Ainv %*% Ck %*% t(Ainv)
  V <- (V + t(V)) / 2
  gamma_new <- gamma + delta[seq_len(q)]
  a <- b + drop(T %*% delta[q + seq_len(p - 1L)])
  a_norm <- sqrt(sum(a^2))
  beta_new <- a / a_norm
  J <- matrix(0, p + q, length(keep))
  J[seq_len(p), q + seq_len(p - 1L)] <- (diag(p) - tcrossprod(beta_new)) %*% T / a_norm
  if (q) J[p + seq_len(q), seq_len(q)] <- diag(q)
  cov <- J %*% V %*% t(J)
  cov <- (cov + t(cov)) / 2
  se <- sqrt(pmax(diag(cov), 0))
  estimate <- c(beta_new, gamma_new)
  step_se <- abs(estimate - c(b, gamma)) / se
  finite <- is.finite(step_se)
  step_max <- if (any(finite)) max(step_se[finite])

  extra_kept <- keep[keep > n_base]
  retained <- names[extra_kept - n_base]
  report_intercept <- !is.null(intercept) && adjust != "spline"
  shown <- p + q0 + report_intercept
  coef <- stats::setNames(delta[match(extra_kept, keep)], retained)
  coef_se <- stats::setNames(sqrt(pmax(diag(V)[match(extra_kept, keep)], 0)), retained)
  dropped <- selected$dropped
  names(dropped) <- names[as.integer(names(dropped)) - n_base]
  list(adjust = adjust, family = family, n = n,
       beta_pilot = b, gamma_pilot = gamma[seq_len(q0)],
       intercept_pilot = if (!is.null(intercept)) gamma[q],
       beta_hat = beta_new, gamma_hat = gamma_new[seq_len(q0)],
       intercept_hat = if (report_intercept) gamma_new[q],
       beta_se = se[seq_len(p)], gamma_se = se[p + seq_len(q0)],
       intercept_se = if (report_intercept) se[p + q],
       cov = cov[seq_len(shown), seq_len(shown), drop = FALSE],
       m = if (adjust == "spline") m,
       directions = retained, direction_coef = coef, direction_se = coef_se,
       output_scale = if ("v" %in% retained) 1 + coef[["v"]],
       input_scale = if ("j" %in% retained) coef[["j"]],
       dropped = dropped, removed_by_construction = extra$removed,
       cond_scaled = cond, step_se_max = step_max,
       large_step = !is.null(step_max) && step_max > policy$large_step_se,
       sign_flag = beta_new[1L] <= 0 || b[1L] <= 0)
}
