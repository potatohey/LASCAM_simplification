library(readxl)
library(hydromad)

# ------------------------------------------------------------
# Read input data
# ------------------------------------------------------------
dat <- read_excel("inputs.xlsx")

# Your Excel file should have columns:
# Date, P, PET, Q_ML
DATA <- data.frame(
  P = dat$P,
  E = dat$PET
)

# ------------------------------------------------------------
# Use the same GR4J parameters in R and Python
# ------------------------------------------------------------
params <- c(
  x1 = 665,   # production store capacity, mm
  x2 = 1.18,  # groundwater exchange coefficient, mm
  x3 = 90,    # routing store capacity, mm
  x4 = 3.8    # unit hydrograph time base, days
)

state0 <- c(
  S_0 = 0.6,  # initial production store fraction
  R_0 = 0.7   # initial routing store fraction
)

etmult <- 1.0
split <- 0.9
epsilon <- 0.0

# ------------------------------------------------------------
# Run hydromad GR4J production store
# ------------------------------------------------------------
prod_R <- gr4j.sim(
  DATA,
  x1 = params["x1"],
  etmult = etmult,
  S_0 = state0["S_0"],
  return_state = TRUE,
  transformed = FALSE
)

U_R  <- as.numeric(prod_R[, "U"])
S_R  <- as.numeric(prod_R[, "S"])
ET_R <- as.numeric(prod_R[, "ET"])

# ------------------------------------------------------------
# Run hydromad GR4J routing
# ------------------------------------------------------------
route_R <- gr4jrouting.sim(
  U_R,
  x2 = params["x2"],
  x3 = params["x3"],
  x4 = params["x4"],
  R_0 = state0["R_0"],
  split = split,
  return_components = TRUE,
  epsilon = epsilon,
  transformed = FALSE
)

Xr_R <- as.numeric(route_R[, "Xr"])
Xd_R <- as.numeric(route_R[, "Xd"])
R_R  <- as.numeric(route_R[, "R"])

Q_R <- Xr_R + Xd_R

# ------------------------------------------------------------
# Save R output
# ------------------------------------------------------------
out_R <- data.frame(
  Date = dat$Date,
  Q_R_mm = Q_R
)

write.csv(out_R, "gr4j_R_output.csv", row.names = FALSE)