# ==============================================================================
# Shared path configuration. Run every script from the `scripts/` directory.
# Paths can be overridden with environment variables, e.g.
#   PM_RESULTS_DIR=/path/to/results Rscript 03_generate_bivariate_heatmaps_gam.R
# ==============================================================================
PROJECT_DIR  <- Sys.getenv("PM_PROJECT_DIR",  normalizePath(".."))
RESULTS_DIR  <- Sys.getenv("PM_RESULTS_DIR",  file.path(PROJECT_DIR, "data", "results"))   # raw benchmark outputs
DATASETS_DIR <- Sys.getenv("PM_DATASETS_DIR", file.path(PROJECT_DIR, "data", "datasets"))  # OpenML datasets (.rds)
LATEX_DIR    <- Sys.getenv("PM_OUTPUT_DIR",                                              # tables / CSV outputs
                  if (dir.exists(file.path(PROJECT_DIR, "latex"))) file.path(PROJECT_DIR, "latex") else file.path(PROJECT_DIR, "output"))
FIG_DIR      <- file.path(LATEX_DIR, "figures")
INTER_DIR    <- file.path(PROJECT_DIR, "intermediate")                                   # intermediate CSV files
dir.create(INTER_DIR, showWarnings = FALSE, recursive = TRUE)
