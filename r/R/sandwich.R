#' Sandwich standard errors
#'
#' Standard errors and Wald intervals for \eqn{\beta}, \eqn{\gamma} and the
#' intercept of a NeuralPLSI fit, with no refitting. By default this is the
#' scale-adjusted sandwich, which accounts for the estimation of the link;
#' \code{adjust = "none"} gives the sandwich with the network's weights as
#' parameters (\code{method = "full"}) or held fixed (\code{method = "frozen"}).
#'
#' \strong{Scale-adjusted sandwich} (\code{adjust = "spline"} or
#' \code{"scale"}). Holding the fitted link \eqn{g} fixed, one Fisher-scoring
#' step on the rows given (the rows the model was fitted on) updates
#' \eqn{\gamma}, the intercept and \eqn{\beta} (in the tangent plane of the unit
#' sphere), together with directions that let the link adjust. \code{"scale"}
#' adds the link's output and input scales, \eqn{g(u)} and \eqn{u g'(u)}, with
#' \eqn{u = x'\beta}; \code{"spline"} adds those and the terms \eqn{S_k(u)} and
#' \eqn{g'(u) S_k(u)} of \code{m} cubic B-splines of the index (interior knots
#' at quantiles of \eqn{u}), which let the scale adjustment vary along the
#' index. With \eqn{F} the step's design, \eqn{S = F's} the score, \eqn{A} the
#' information and \eqn{C} the sum of the rows' centered score outer products,
#' the step is \eqn{A^{-1} S} and its covariance \eqn{A^{-1} C A^{-1}}; the
#' updated \eqn{\beta} is renormalized to unit length and its covariance
#' projected accordingly. The scores are those of least squares, the logistic
#' likelihood, or the Breslow partial likelihood (ties share the risk set) with
#' Lin and Wei's score residuals. The link is evaluated by the engine on 4001
#' points covering the index and interpolated linearly, with its slope from
#' finite differences, as in Python.
#'
#' Two exact redundancies are removed by construction: the last
#' \eqn{g'(u) S_m(u)} term, and, for Cox outcomes or a model with an intercept,
#' the last \eqn{S_m(u)} term. Any other extra direction whose information is
#' negligible given the earlier columns (relative residual information at most
#' \eqn{10^{-12}}) is dropped and reported; the call fails if the information
#' is singular or its condition number after scaling to unit diagonal exceeds
#' \eqn{10^{12}} (then try \code{adjust = "scale"} or a smaller \code{m}). With
#' \code{adjust = "spline"} and an intercept, the intercept is not identified
#' separately from the spline terms and is not reported.
#'
#' The fitted network is not changed: \code{coef()} and \code{predict()} still
#' give the fit, while \code{summary()} and \code{confint()} show the updated
#' estimates with their intervals. The result agrees with Python's
#' \code{NeuralPLSI.inference_sandwich()} to rounding error.
#'
#' \strong{Unadjusted sandwich} (\code{adjust = "none"}). The variance of the
#' minimizer of the fitted objective, \eqn{H^{-1} C H^{-1} / n^2}, with \eqn{H}
#' the Hessian of the objective and \eqn{C} the sum of the rows' centered score
#' outer products, computed in C++ in double precision at the fitted estimates.
#' \eqn{\beta} enters in the tangent plane of the unit sphere. For Cox outcomes
#' the rows' scores are Lin and Wei's score residuals of the Breslow partial
#' likelihood. \code{method = "full"} takes \eqn{H} and \eqn{C} over every
#' weight of the network, so the network's estimation enters the variance of
#' \eqn{\beta} and \eqn{\gamma}; the Hessian is dense, for networks of at most
#' 8000 weights, and its columns use \code{n_jobs} threads. \code{method =
#' "frozen"} takes them over \eqn{\beta}, \eqn{\gamma} and the intercept with
#' the network held fixed: any network size, slightly narrower (in simulation
#' 1--7\% at converged L-BFGS fits). \code{"auto"} is \code{"frozen"} for
#' \code{optimizer = "adam_frozen"} and \code{"full"} otherwise.
#'
#' This formula describes a minimizer. The result reports how far the fit is
#' from one: the largest component of the remaining Newton step
#' \eqn{H^{-1}\nabla Q} for \eqn{\beta} and for \eqn{\gamma}, in SE units (well
#' below 1 at a converged fit), and the Hessian's eigenvalue nearest zero.
#'
#' @inheritParams plsi_bootstrap
#' @param object A \code{neuralplsi} fit.
#' @param x,z,y Data, by default the training data kept in the fit. A model
#'   read with \code{\link{load_model}} keeps no data, so pass them. Columns of
#'   \code{x} and \code{z} are matched to the fit as in \code{\link{predict.plsi}}.
#' @param adjust \code{"spline"} (the scale and spline terms), \code{"scale"}
#'   (the scale terms only) or \code{"none"} (the sandwich at the fit).
#' @param m Number of cubic B-splines of the index for \code{adjust = "spline"}
#'   (an integer, at least 4).
#' @param method \code{"auto"}, \code{"full"} or \code{"frozen"}, for
#'   \code{adjust = "none"} only.
#' @param level Confidence level of the Wald intervals.
#' @param n_jobs Native threads for the full method's Hessian, as in
#'   \code{\link{plsi_bootstrap}}.
#' @return The fit, with a \code{sandwich} element: a list with \code{adjust},
#'   \code{level} and \code{summary} (estimate \code{mean}, \code{se},
#'   \code{lower}, \code{upper} per coefficient). For \code{adjust = "none"} it
#'   also has \code{method}, \code{newton_beta}, \code{newton_gamma},
#'   \code{min_eigenvalue} and \code{gradient_norm}, and the estimates are the
#'   fitted ones. For the scale-adjusted sandwich the estimates are the updated
#'   ones, and it also has \code{m} (\code{NULL} for \code{"scale"}),
#'   \code{cov} (their covariance), \code{directions} (the extra directions
#'   kept), \code{direction_coef} and \code{direction_se} (their step and
#'   standard error), \code{output_scale} (1 plus the step in \eqn{g(u)}) and
#'   \code{input_scale} (the step in \eqn{u g'(u)}), \code{dropped} and
#'   \code{removed_by_construction} (named by direction, with the reason),
#'   \code{cond_scaled} (the condition number of the scaled information),
#'   \code{step_se_max} (the largest change of an estimate, in SE units),
#'   \code{large_step} (\code{step_se_max} above 3) and \code{sign_flag}
#'   (\eqn{\beta_1 \le 0} before or after the step).
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(600), 200, 3)
#' z <- matrix(rnorm(200), 200, 1)
#' g <- function(u) 5 * (plogis(2 * u) - 0.5)
#' y <- g(drop(x %*% c(2, 2, -1) / 3)) + 0.5 * z[, 1] + rnorm(200, sd = 0.5)
#' fit <- neuralplsi(x, z, y, hidden_units = 8)
#' summary(plsi_sandwich(fit))
#' summary(plsi_sandwich(fit, adjust = "none", n_jobs = 2))
#' @export
plsi_sandwich <- function(object, ...) UseMethod("plsi_sandwich")

#' @rdname plsi_sandwich
#' @export
plsi_sandwich.neuralplsi <- function(object, x = object$data$x, z = object$data$z,
                                     y = object$data$y, adjust = c("spline", "scale", "none"),
                                     m = 6, method = c("auto", "full", "frozen"), level = 0.95,
                                     n_jobs = -1, ...) {
  if (is.null(x)) stored_data(object)
  adjust <- match.arg(adjust)
  method <- match.arg(method)
  if (adjust != "none" && method != "auto")
    stop(sprintf("method = \"%s\" selects the unadjusted sandwich: use adjust = \"none\" with it",
                 method), call. = FALSE)
  if (adjust == "spline") m <- as_count(m, "m", 4)
  if (method == "auto") method <- if (object$settings$optimizer == "adam_frozen") "frozen" else "full"
  n_jobs <- as_jobs(n_jobs)
  level <- as_level(level)
  data <- model_data(x, z, y, object$family)
  if (ncol(data$x) != length(object$beta) || ncol(data$z) != length(object$gamma))
    stop("Sandwich dimensions differ from the fitted model", call. = FALSE)
  data$x <- fitted_columns(data$x, names(object$beta), "x", colnames(x))
  data$z <- fitted_columns(data$z, names(object$gamma), "z", colnames(z))
  if (adjust != "none") {
    object$sandwich <- adjusted_sandwich(object, data, adjust, m, level)
    return(object)
  }
  result <- .Call(C_sandwich, engine(object), data$x, data$z, data$y,
                  as.integer(method == "frozen"), n_jobs)
  estimate <- coef(object)
  se <- stats::setNames(result$se, names(estimate))
  object$sandwich <- list(adjust = adjust, method = method, level = level,
                          summary = wald_summary(estimate, se, level),
                          newton_beta = result$diagnostics[1L], newton_gamma = result$diagnostics[2L],
                          min_eigenvalue = result$diagnostics[3L], gradient_norm = result$diagnostics[4L])
  object
}

# The scale-adjusted sandwich of a fit: the link evaluated by the engine on the
# grid of link_grid(), as Python's NeuralPLSI.inference_sandwich() does.
adjusted_sandwich <- function(object, data, adjust, m, level) {
  beta <- unname(object$beta)
  grid <- link_grid(data$x, beta)
  values <- .Call(C_link, engine(object), grid)
  step <- scale_adjusted_sandwich(data$x, data$z, data$y, object$family, beta,
                                  unname(object$gamma), grid, values, adjust, m, object$intercept)
  names <- names(coef(object))
  if (!is.null(object$intercept) && is.null(step$intercept_hat)) names <- names[-length(names)]
  estimate <- stats::setNames(c(step$beta_hat, step$gamma_hat, step$intercept_hat), names)
  se <- stats::setNames(c(step$beta_se, step$gamma_se, step$intercept_se), names)
  cov <- step$cov
  dimnames(cov) <- list(names, names)
  c(list(adjust = adjust, m = step$m, level = level, summary = wald_summary(estimate, se, level),
         cov = cov),
    step[c("directions", "direction_coef", "direction_se", "output_scale", "input_scale",
           "dropped", "removed_by_construction", "cond_scaled", "step_se_max", "large_step",
           "sign_flag")])
}

#' @rdname plsi_sandwich
#' @export
plsi_sandwich.splineplsi <- function(object, ...) {
  stop("plsi_sandwich() is available for NeuralPLSI fits; use plsi_bootstrap() for SplinePLSI",
       call. = FALSE)
}

# Estimate, SE and Wald interval per coefficient.
wald_summary <- function(estimate, se, level) {
  z <- stats::qnorm((1 + level) / 2)
  summary <- cbind(mean = estimate, se = se, lower = estimate - z * se, upper = estimate + z * se)
  rownames(summary) <- names(estimate)
  summary
}
