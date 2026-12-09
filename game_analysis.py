"""
ECE 627/527 HW4 -- Game-theoretic formulation of
"Mission-Aware Generative Semantic Communications for UAV/NTN Systems".

Game I  : non-cooperative, simultaneous, complete information
          (UAV semantic transmitter  vs.  jammer on the UAV-LEO link).
Game II : Bayesian game (private types: mission priority at the UAV,
          channel quality at the receiver; receiver chooses accept/verify).

Task-accuracy values come from a PARAMETRIC SURROGATE (see acc_* below).
To use measured accuracies from the trained models, replace acc_gen / acc_conv
with interpolators over your own (k, SNR) accuracy tables.

Run:  python3 game_analysis.py      (writes figs/*.pdf and results.txt)
"""
import itertools, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
OUT = open("results.txt", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


# ----------------------------------------------------------------------------
# 0. Surrogate task-accuracy model (CIFAR-10-like, 10 classes, chance = 0.1)
# ----------------------------------------------------------------------------
CHANCE = 0.10
sig = lambda x: 1.0 / (1.0 + np.exp(-x))


def acc_gen(k, snr_db):
    """Generative/task-oriented semantic link with k complex channel symbols.
    Graceful degradation (wide logistic), saturating accuracy in k."""
    a_inf = 0.92 - 0.30 * np.exp(-k / 90.0)          # k=64:.77 128:.85 256:.90 512:.92
    return CHANCE + (a_inf - CHANCE) * sig((snr_db - 0.0) / 4.0)


def acc_conv(snr_db, a_c=0.95, thr=7.0, width=0.7):
    """Conventional JPEG + LDPC + QAM pipeline: cliff effect around thr."""
    return CHANCE + (a_c - CHANCE) * sig((snr_db - thr) / width)


# ----------------------------------------------------------------------------
# helper: Nash equilibria of a bimatrix game by support enumeration
# ----------------------------------------------------------------------------
def nash_support_enum(A, B, tol=1e-9):
    """All Nash equilibria (x,y) of bimatrix game (A,B); A: row payoffs, B: col payoffs.
    Complete for non-degenerate games. Returns list of (x, y)."""
    m, n = A.shape
    eqs = []
    for r in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), r):
            for J in itertools.combinations(range(n), r):
                # y on J makes row-player indifferent over I
                M = np.zeros((r + 1, r + 1)); rhs = np.zeros(r + 1)
                M[:r, :r] = A[np.ix_(I, J)]; M[:r, r] = -1.0
                M[r, :r] = 1.0; rhs[r] = 1.0
                try:
                    sol = np.linalg.solve(M, rhs)
                except np.linalg.LinAlgError:
                    continue
                yJ, vA = sol[:r], sol[r]
                # x on I makes column-player indifferent over J
                M2 = np.zeros((r + 1, r + 1)); rhs2 = np.zeros(r + 1)
                M2[:r, :r] = B[np.ix_(I, J)].T; M2[:r, r] = -1.0
                M2[r, :r] = 1.0; rhs2[r] = 1.0
                try:
                    sol2 = np.linalg.solve(M2, rhs2)
                except np.linalg.LinAlgError:
                    continue
                xI, vB = sol2[:r], sol2[r]
                if (yJ < -tol).any() or (xI < -tol).any():
                    continue
                x = np.zeros(m); y = np.zeros(n)
                x[list(I)] = np.clip(xI, 0, None); y[list(J)] = np.clip(yJ, 0, None)
                x /= x.sum(); y /= y.sum()
                if (A @ y).max() > x @ A @ y + 1e-7:   # row player deviation?
                    continue
                if (x @ B).max() > x @ B @ y + 1e-7:   # column player deviation?
                    continue
                if not any(np.allclose(x, e[0], atol=1e-6) and np.allclose(y, e[1], atol=1e-6)
                           for e in eqs):
                    eqs.append((x, y))
    return eqs


# ============================================================================
# GAME I : transmitter vs jammer (non-cooperative, simultaneous, complete info)
# ============================================================================
T_ACTIONS = ["GEN-64", "GEN-128", "GEN-256", "CONV"]
T_K = np.array([64, 128, 256, 1024])                  # channel symbols per image
J_ACTIONS = ["off", "INR 0 dB", "INR 5 dB", "INR 10 dB"]
J_INR_DB = [-np.inf, 0.0, 5.0, 10.0]
J_COST = np.array([0.0, 0.05, 0.15, 0.35])            # jamming energy cost
LAMBDA_R = 0.08                                       # cost per normalised rate k/1024
K_REF = 1024.0


def acc_T(i, snr0_db, j):
    """Accuracy when transmitter plays i, jammer j, nominal SNR snr0_db."""
    inr = J_INR_DB[j]
    snr_eff = snr0_db - (0.0 if np.isinf(inr) else 10 * np.log10(1 + 10 ** (inr / 10)))
    return acc_conv(snr_eff) if T_ACTIONS[i] == "CONV" else acc_gen(T_K[i], snr_eff)


def game1_matrices(snr0_db, lam=LAMBDA_R, jam_cost=J_COST):
    nT, nJ = len(T_ACTIONS), len(J_ACTIONS)
    UT = np.zeros((nT, nJ)); UJ = np.zeros((nT, nJ)); AC = np.zeros((nT, nJ))
    for i in range(nT):
        for j in range(nJ):
            a = acc_T(i, snr0_db, j)
            AC[i, j] = a
            UT[i, j] = a - lam * T_K[i] / K_REF
            UJ[i, j] = (1.0 - a) - jam_cost[j]
    return UT, UJ, AC


def pure_nash(A, B):
    out = []
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] >= A[:, j].max() - 1e-12 and B[i, j] >= B[i, :].max() - 1e-12:
                out.append((i, j))
    return out


SNR0 = 14.0
UT, UJ, AC = game1_matrices(SNR0)
log("=" * 70); log("GAME I  (nominal SNR = %.1f dB)" % SNR0)
log("Accuracy matrix (rows T: %s ; cols J: %s)" % (T_ACTIONS, J_ACTIONS)); log(np.round(AC, 3))
log("U_T:"); log(np.round(UT, 3)); log("U_J:"); log(np.round(UJ, 3))
log("Pure NE:", [(T_ACTIONS[i], J_ACTIONS[j]) for i, j in pure_nash(UT, UJ)])
eqs1 = nash_support_enum(UT, UJ)
for x, y in eqs1:
    log("NE  x=", dict(zip(T_ACTIONS, np.round(x, 4))), " y=", dict(zip(J_ACTIONS, np.round(y, 4))),
        " U_T=%.4f U_J=%.4f" % (x @ UT @ y, x @ UJ @ y),
        " E[acc]=%.4f" % (x @ AC @ y))
# Security level of the transmitter (maximin in pure/mixed) via LP for comparison
from scipy.optimize import linprog


def maximin(Mx):
    m, n = Mx.shape
    c = np.zeros(m + 1); c[-1] = -1
    A_ub = np.hstack([-Mx.T, np.ones((n, 1))]); b_ub = np.zeros(n)
    A_eq = np.zeros((1, m + 1)); A_eq[0, :m] = 1
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=[(0, 1)] * m + [(None, None)])
    return r.x[:m], r.x[-1]


xm, vm = maximin(UT)
log("Transmitter maximin (security) strategy:", dict(zip(T_ACTIONS, np.round(xm, 4))), "value=%.4f" % vm)

# --- sweep over nominal SNR ---------------------------------------------------
snr_grid = np.arange(2, 24.01, 0.5)
sweep = []
for s in snr_grid:
    U1, U2, A_ = game1_matrices(s)
    es = nash_support_enum(U1, U2)
    # equilibrium selection: the NE maximizing U_T (reported; uniqueness noted below)
    best = max(es, key=lambda e: e[0] @ U1 @ e[1])
    sweep.append(dict(snr=s, n_eq=len(es), x=best[0], y=best[1],
                      uT=best[0] @ U1 @ best[1], uJ=best[0] @ U2 @ best[1],
                      acc=best[0] @ A_ @ best[1],
                      rate=best[0] @ (T_K / K_REF)))
log("Number of NE across SNR sweep (min,max):", min(d["n_eq"] for d in sweep), max(d["n_eq"] for d in sweep))

fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
X = np.array([d["x"] for d in sweep]); Y = np.array([d["y"] for d in sweep])
ax[0].stackplot(snr_grid, X.T, labels=T_ACTIONS, alpha=.85)
ax[0].set(xlabel="nominal SNR $\\gamma_0$ [dB]", ylabel="NE prob. of transmitter mode", ylim=(0, 1),
          title="(a) Transmitter NE mixture"); ax[0].legend(loc="lower left", fontsize=7)
ax[1].stackplot(snr_grid, Y.T, labels=J_ACTIONS, alpha=.85)
ax[1].set(xlabel="nominal SNR $\\gamma_0$ [dB]", ylabel="NE prob. of jammer level", ylim=(0, 1),
          title="(b) Jammer NE mixture"); ax[1].legend(loc="lower left", fontsize=7)
ax[2].plot(snr_grid, [d["acc"] for d in sweep], "o-", ms=3, label="expected task accuracy at NE")
ax[2].plot(snr_grid, [d["rate"] for d in sweep], "s-", ms=3, label="expected normalised rate $k/1024$")
ax[2].plot(snr_grid, [d["uT"] for d in sweep], "^-", ms=3, label="$U_T$ at NE")
ax[2].set(xlabel="nominal SNR $\\gamma_0$ [dB]", title="(c) NE outcomes"); ax[2].legend(fontsize=7)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/game1_sweep.pdf"); plt.close()

# --- surrogate curves figure --------------------------------------------------
s = np.linspace(-6, 24, 301)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for k in (64, 128, 256, 512):
    ax[0].plot(s, acc_gen(k, s), label="GEN, k=%d" % k)
ax[0].plot(s, acc_conv(s), "k--", label="CONV (JPEG+LDPC)")
ax[0].set(xlabel="effective SNR [dB]", ylabel="task accuracy", title="(a) surrogate accuracy vs SNR"); ax[0].legend(fontsize=7)
kk = np.arange(16, 1100, 8)
for g in (0, 5, 10, 20):
    ax[1].plot(kk, acc_gen(kk, g), label="GEN, %d dB" % g)
ax[1].set(xlabel="channel symbols $k$", ylabel="task accuracy", title="(b) surrogate accuracy vs $k$"); ax[1].legend(fontsize=7)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/surrogate.pdf"); plt.close()

# --- sensitivity: jammer cost scaling -----------------------------------------
scales = np.linspace(0.0, 3.0, 31)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
accs, jam_pw = [], []
for sc in scales:
    U1, U2, A_ = game1_matrices(SNR0, jam_cost=J_COST * sc)
    es = nash_support_enum(U1, U2)
    best = max(es, key=lambda e: e[0] @ U1 @ e[1])
    accs.append(best[0] @ A_ @ best[1])
    jam_pw.append(best[1] @ np.array([0, 1, 10 ** .5, 10]))
ax[0].plot(scales, accs, "o-", ms=3); ax[0].set(xlabel="jamming-cost scale", ylabel="E[accuracy] at NE", title="(a) accuracy vs jammer cost")
ax[1].plot(scales, jam_pw, "s-", ms=3, color="C3"); ax[1].set(xlabel="jamming-cost scale", ylabel="E[INR] (linear)", title="(b) expected jamming power at NE")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/game1_jamcost.pdf"); plt.close()
log("Jam-cost sensitivity E[acc]:", np.round(accs[::5], 3))

# ============================================================================
# GAME II : Bayesian game  (types: mission priority @T, channel quality @R)
# ============================================================================
RATE_K = {"L": 64, "H": 256}               # transmitter actions
SNR_TYPE = {"good": 12.0, "bad": 2.0}      # receiver types (effective SNR, dB)
W_TYPE = {"routine": 1.0, "critical": 4.0}  # mission weight on task utility
XI = {64: 0.6, 256: 0.25}                  # share of errors that are *confident* hallucinations
ETA_H = 1.0                                # extra hallucination penalty
LAM_T = 0.15                               # transmitter rate/energy cost per k/256
LAM_R = 0.08                                # receiver delay cost of verification
VER_GAIN_DB = 3.0                          # SNR gain from retransmission combining
VER_HALL = 0.1                             # residual hallucination factor after verification


def task_util(k, snr_db, verify):
    snr_eff = snr_db + (VER_GAIN_DB if verify else 0.0)
    a = float(acc_gen(k, snr_eff))
    xi = XI[k] * (VER_HALL if verify else 1.0)
    return a - ETA_H * xi * (1 - a), a


def stage_payoffs(aT, aR, theta, s):
    """aT in {L,H}; aR in {acc,ver}; theta in W_TYPE; s in SNR_TYPE"""
    k = RATE_K[aT]; v = 1 if aR == "ver" else 0
    U, a = task_util(k, SNR_TYPE[s], v)
    uT = W_TYPE[theta] * U - LAM_T * (k / 256.0) * (1 + v)
    uR = W_TYPE[theta] * U - LAM_R * v
    return uT, uR, a


def bayes_game(p_crit, q_good):
    pth = {"routine": 1 - p_crit, "critical": p_crit}
    ps = {"good": q_good, "bad": 1 - q_good}
    TS = list(itertools.product("LH", repeat=2))         # (a|routine, a|critical)
    RS = list(itertools.product(("acc", "ver"), repeat=2))  # (b|good, b|bad)
    A = np.zeros((4, 4)); B = np.zeros((4, 4)); ACC = np.zeros((4, 4))
    for i, (tr, tc) in enumerate(TS):
        for j, (rg, rb) in enumerate(RS):
            for th in pth:
                for st in ps:
                    aT = tr if th == "routine" else tc
                    aR = rg if st == "good" else rb
                    uT, uR, a = stage_payoffs(aT, aR, th, st)
                    w = pth[th] * ps[st]
                    A[i, j] += w * uT; B[i, j] += w * uR; ACC[i, j] += w * a
    return TS, RS, A, B, ACC


def fmtT(t): return "(%s|R,%s|C)" % t
def fmtR(r): return "(%s|G,%s|B)" % r


P_CRIT, Q_GOOD = 0.3, 0.6
TS, RS, A2, B2, ACC2 = bayes_game(P_CRIT, Q_GOOD)
log("=" * 70); log("GAME II (p_crit=%.2f, q_good=%.2f)" % (P_CRIT, Q_GOOD))
log("Ex-ante U_T:"); log(np.round(A2, 3)); log("Ex-ante U_R:"); log(np.round(B2, 3))
pn = pure_nash(A2, B2)
log("Pure BNE:", [(fmtT(TS[i]), fmtR(RS[j])) for i, j in pn])
for i, j in pn:
    log("   U_T=%.4f U_R=%.4f E[acc]=%.4f" % (A2[i, j], B2[i, j], ACC2[i, j]))
eqs2 = nash_support_enum(A2, B2)
for x, y in eqs2:
    log("BNE x=", {fmtT(TS[i]): round(float(x[i]), 4) for i in range(4) if x[i] > 1e-6},
        " y=", {fmtR(RS[j]): round(float(y[j]), 4) for j in range(4) if y[j] > 1e-6},
        " U_T=%.4f U_R=%.4f" % (x @ A2 @ y, x @ B2 @ y))
# interim check: no type benefits from deviating
for i, j in pn:
    tr, tc = TS[i]; rg, rb = RS[j]
    ok = True
    for th, a_eq in (("routine", tr), ("critical", tc)):
        for alt in "LH":
            ui = sum({"good": Q_GOOD, "bad": 1 - Q_GOOD}[s_] * stage_payoffs(alt, rg if s_ == "good" else rb, th, s_)[0] for s_ in SNR_TYPE)
            ue = sum({"good": Q_GOOD, "bad": 1 - Q_GOOD}[s_] * stage_payoffs(a_eq, rg if s_ == "good" else rb, th, s_)[0] for s_ in SNR_TYPE)
            ok &= ue >= ui - 1e-12
    for s_, b_eq in (("good", rg), ("bad", rb)):
        for alt in ("acc", "ver"):
            def ex(b):
                return sum({"routine": 1 - P_CRIT, "critical": P_CRIT}[t_] * stage_payoffs(tr if t_ == "routine" else tc, b, t_, s_)[1] for t_ in W_TYPE)
            ok &= ex(b_eq) >= ex(alt) - 1e-12
    log("   interim (type-wise) optimality check:", ok)

# cooperative benchmark: maximise U_T+U_R over strategy profiles
W = A2 + B2
ib, jb = np.unravel_index(W.argmax(), W.shape)
log("Team optimum: T=%s R=%s  sum=%.4f  (U_T=%.4f,U_R=%.4f, acc=%.4f)" % (fmtT(TS[ib]), fmtR(RS[jb]), W[ib, jb], A2[ib, jb], B2[ib, jb], ACC2[ib, jb]))
for i, j in pn:
    log("   price of anarchy (sum welfare ratio, pure BNE %s,%s) = %.4f" % (fmtT(TS[i]), fmtR(RS[j]), W[ib, jb] / W[i, j]) if W[i, j] > 0 else "   welfare<=0")

# ---- regime map over (p_crit, q_good) ---------------------------------------
pg = np.linspace(0.02, 0.98, 49); qg = np.linspace(0.02, 0.98, 49)
code = np.full((len(qg), len(pg)), np.nan); nbne = np.zeros_like(code)
label_of = {}
poa = np.full_like(code, np.nan)
for a_, q in enumerate(qg):
    for b_, p in enumerate(pg):
        TSx, RSx, Ax, Bx, ACx = bayes_game(p, q)
        pnx = pure_nash(Ax, Bx)
        nbne[a_, b_] = len(pnx)
        if pnx:
            # welfare-best pure BNE
            i, j = max(pnx, key=lambda ij: Ax[ij] + Bx[ij])
            lab = (TSx[i], RSx[j])
            if lab not in label_of: label_of[lab] = len(label_of)
            code[a_, b_] = label_of[lab]
            Wx = Ax + Bx
            poa[a_, b_] = Wx.max() - Wx[i, j]        # welfare loss (additive, robust to sign)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
cmap = plt.get_cmap("tab10")
im = ax[0].imshow(code, origin="lower", extent=[pg[0], pg[-1], qg[0], qg[-1]], aspect="auto",
                  cmap=matplotlib.colors.ListedColormap([cmap(i) for i in range(len(label_of))]),
                  vmin=-.5, vmax=len(label_of) - .5, interpolation="nearest")
handles = [matplotlib.patches.Patch(color=cmap(v), label="T%s, R%s" % (fmtT(k[0]), fmtR(k[1]))) for k, v in label_of.items()]
ax[0].legend(handles=handles, fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=1)
ax[0].set(xlabel="$P(\\theta=$critical$)$", ylabel="$P(s=$good$)$", title="(a) pure BNE regimes (welfare-best)")
im2 = ax[1].imshow(poa, origin="lower", extent=[pg[0], pg[-1], qg[0], qg[-1]], aspect="auto", cmap="viridis")
plt.colorbar(im2, ax=ax[1], label="welfare loss vs. team optimum")
ax[1].set(xlabel="$P(\\theta=$critical$)$", ylabel="$P(s=$good$)$", title="(b) cost of non-cooperation")
plt.tight_layout(); plt.savefig("figs/game2_regimes.pdf", bbox_inches="tight"); plt.close()
log("Regime labels:", {("T%s R%s" % (fmtT(k[0]), fmtR(k[1]))): v for k, v in label_of.items()})
log("Fraction of grid with no pure BNE: %.3f ; with >1: %.3f" % (np.mean(nbne == 0), np.mean(nbne > 1)))

# ---- accuracy / hallucination under the BNE vs naive baselines ---------------
def eval_profile(tp, rp):
    rows = {}
    for th in W_TYPE:
        for st in SNR_TYPE:
            aT = tp[0] if th == "routine" else tp[1]
            aR = rp[0] if st == "good" else rp[1]
            k = RATE_K[aT]; v = aR == "ver"
            U, a = task_util(k, SNR_TYPE[st], v)
            xi = XI[k] * (VER_HALL if v else 1)
            rows[(th, st)] = (a, xi * (1 - a))
    return rows
log("--- per-state accuracy / confident-hallucination rate under profiles ---")
profiles = {"BNE (welfare-best)": (TS[pn[0][0]], RS[pn[0][1]]) if pn else None,
            "always-L, always-accept": (("L", "L"), ("acc", "acc")),
            "always-H, always-accept": (("H", "H"), ("acc", "acc")),
            "always-L, verify-when-bad": (("L", "L"), ("acc", "ver"))}
for name, pr in profiles.items():
    if pr is None: continue
    r = eval_profile(*pr)
    log(name, {"%s/%s" % k: (round(v[0], 3), round(v[1], 3)) for k, v in r.items()})

# ---- BNE as function of critical weight --------------------------------------
wgrid = np.linspace(1, 12, 23)
res = []
for w in wgrid:
    W_TYPE["critical"] = w
    _, _, Ax, Bx, ACx = bayes_game(P_CRIT, Q_GOOD)
    pnx = pure_nash(Ax, Bx)
    if pnx:
        i, j = max(pnx, key=lambda ij: Ax[ij] + Bx[ij])
        res.append((w, ACx[i, j], i, j, len(pnx)))
W_TYPE["critical"] = 4.0
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot([r[0] for r in res], [r[1] for r in res], "o-", ms=3)
ax.set(xlabel="mission weight of critical type $w_C$", ylabel="E[accuracy] at BNE", title="BNE accuracy vs mission priority")
ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("figs/game2_weight.pdf"); plt.close()
log("Weight sweep (w, acc, T-idx, R-idx, #pureBNE):", [(round(a, 1), round(b, 3), TS[c], RS[d], e) for a, b, c, d, e in res[::4]])

OUT.close()
