library(readxl)
library(hydromad)

# -----------------------------
# Read input data
# -----------------------------
dat <- read_excel("inputs.xlsx")

DATA <- data.frame(
  P = dat$P,
  E = dat$PET
)

# -----------------------------
# Use made-up parameters
# -----------------------------
params <- c(
  uztwm = 100,
  uzfwm = 80,
  uzk   = 0.3,
  pctim = 0.01,
  adimp = 0.1,
  zperc = 50,
  rexp  = 2.0,
  lztwm = 300,
  lzfsm = 600,
  lzfpm = 600,
  lzsk  = 0.05,
  lzpk  = 0.01,
  pfree = 0.2
)

state0 <- c(
  uztwc_0 = 0.5,
  uzfwc_0 = 0.5,
  lztwc_0 = 0.5,
  lzfsc_0 = 0.5,
  lzfpc_0 = 0.5,
  adimc_0 = 0.5
)

etmult <- 1.0
dt <- 1.0
min_ninc <- 20

# -----------------------------
# Run original hydromad Sacramento
# -----------------------------
Q_R <- sacramento.sim(
  DATA,
  uztwm = params["uztwm"],
  uzfwm = params["uzfwm"],
  uzk   = params["uzk"],
  pctim = params["pctim"],
  adimp = params["adimp"],
  zperc = params["zperc"],
  rexp  = params["rexp"],
  lztwm = params["lztwm"],
  lzfsm = params["lzfsm"],
  lzfpm = params["lzfpm"],
  lzsk  = params["lzsk"],
  lzpk  = params["lzpk"],
  pfree = params["pfree"],
  etmult = etmult,
  dt = dt,
  uztwc_0 = state0["uztwc_0"],
  uzfwc_0 = state0["uzfwc_0"],
  lztwc_0 = state0["lztwc_0"],
  lzfsc_0 = state0["lzfsc_0"],
  lzfpc_0 = state0["lzfpc_0"],
  adimc_0 = state0["adimc_0"],
  min_ninc = min_ninc,
  return_state = FALSE
)

# -----------------------------
# Save R output
# -----------------------------
out_R <- data.frame(
  Date = dat$Date,
  Q_R_mm = as.numeric(Q_R)
)

write.csv(out_R, "sacramento_R_output.csv", row.names = FALSE)