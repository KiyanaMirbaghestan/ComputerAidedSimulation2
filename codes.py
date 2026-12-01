#LAB 5 - Generating and testing random variables

# 1) Generators (built only from U(0,1) samples):
#   - Log-Normal(mu, sigma)            -> Box-Muller + exp
#   - Compound Poisson (Exp jumps)     -> Poisson via exponential inter-arrivals
#   - Beta(2, 2)                       -> acceptance-rejection
# 2) Validation, for each variable, in this order:
#   Step A (goodness of fit): first the PLOT (histogram vs PDF, empirical vs theoretical CDF),
#                             then the TESTS (Kolmogorov-Smirnov, Chi-square)
#   Step B (independence):    first the PLOT (lag plot, autocorrelation),
#                             then the TESTS (Ljung-Box, runs test)

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats  # used only for p-values of the tests

rng = np.random.default_rng(123)


def uniform(n):
    #Base generator: n i.i.d. U(0,1) samples (never exactly 0).
    return 1.0 - rng.random(n)


# generators
def gen_normal(n):
    # Box-Muller: standard normal samples.
    m = (n + 1) // 2
    u1, u2 = uniform(m), uniform(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
    return z[:n]


def gen_lognormal(n, mu, sigma):
    #X = exp(mu + sigma * Z), Z ~ N(0,1).
    return np.exp(mu + sigma * gen_normal(n))


def gen_exponential(n, rate):
    #Inverse transform: -ln(U)/rate.
    return -np.log(uniform(n)) / rate


def gen_poisson(lam):
    #One Poisson(lam) sample: count Exp(1) arrivals falling before time lam.
    t, k = 0.0, 0
    while True:
        t += -math.log(1.0 - rng.random())
        if t > lam:
            return k
        k += 1


def gen_compound_poisson(n, lam, T, jump_rate):
    #S(T) = sum_{i=1}^{N(T)} Y_i,  N(T)~Poisson(lam*T),  Y_i~Exp(jump_rate).
    out = np.empty(n)
    for i in range(n):
        k = gen_poisson(lam * T)
        out[i] = gen_exponential(k, jump_rate).sum() if k > 0 else 0.0
    return out


def gen_beta22(n):
    #Acceptance-rejection, f(x)=6x(1-x), proposal U(0,1), M=1.5 -> accept if U2 <= 4x(1-x).
    out = np.empty(0)
    while out.size < n:
        m = int((n - out.size) * 1.6) + 10
        x, u = uniform(m), uniform(m)
        out = np.concatenate([out, x[u <= 4 * x * (1 - x)]])
    return out[:n]


# theoretical CDFs
def cdf_lognormal(x, mu, sigma):
    return 0.5 * (1 + np.vectorize(math.erf)((np.log(x) - mu) / (sigma * math.sqrt(2))))


def cdf_beta22(x):
    return 3 * x**2 - 2 * x**3


# Step A: goodness of fit
def plot_gof(name, sample, cdf, pdf, xlim=None):
    #A1: visual check -- does the sample look like the target distribution?
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.linspace(*(xlim or (sample.min(), sample.max())), 400)
    ax[0].hist(sample, bins=60, density=True, alpha=.6, range=xlim)
    ax[0].plot(xs, pdf(xs), "r", lw=2)
    ax[0].set_title(f"{name}: histogram vs theoretical PDF")
    s = np.sort(sample)
    ax[1].step(s, np.arange(1, len(s) + 1) / len(s), label="empirical")
    ax[1].plot(xs, cdf(xs), "r--", label="theoretical")
    ax[1].set_xlim(xlim); ax[1].legend(); ax[1].set_title("empirical vs theoretical CDF")
    fig.tight_layout()
    fig.savefig(f"gof_{name}.png", dpi=120)
    plt.show()


def ks_test(sample, cdf):
    x = np.sort(sample)
    n = len(x)
    F = cdf(x)
    d = max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(0, n) / n))
    return d, stats.kstwo.sf(d, n)


def chi2_test(sample, cdf, bins=20):
    #Equiprobable bins using the CDF (probability integral transform).
    u = cdf(sample)
    obs, _ = np.histogram(u, bins=bins, range=(0, 1))
    exp = len(sample) / bins
    chi2 = ((obs - exp) ** 2 / exp).sum()
    return chi2, stats.chi2.sf(chi2, bins - 1)


def gof_tests(name, sample, cdf):
    #A2: formal tests, run after looking at the plot.
    d, p_ks = ks_test(sample, cdf)
    c, p_c = chi2_test(sample, cdf)
    print(f"  [A2 tests] KS D={d:.4f} (p={p_ks:.3f}) | Chi2={c:.2f} (p={p_c:.3f})  "
          f"-> {'PASS' if min(p_ks, p_c) > 0.05 else 'FAIL'} at 5%")


# Step B: independence
def autocorr(x, k):
    x = x - x.mean()
    return np.dot(x[:-k], x[k:]) / np.dot(x, x)


def plot_independence(name, sample):
    #B1: visual check -- any pattern between consecutive samples?
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(sample[:-1], sample[1:], s=3, alpha=.4)
    ax[0].set_title(f"{name}: lag plot (X_i, X_i+1)")
    ax[1].bar(range(1, 31), [autocorr(sample, k) for k in range(1, 31)])
    b = 1.96 / math.sqrt(len(sample))
    ax[1].axhline(b, color="r", ls="--"); ax[1].axhline(-b, color="r", ls="--")
    ax[1].set_title("autocorrelation (95% bands)")
    fig.tight_layout()
    fig.savefig(f"independence_{name}.png", dpi=120)
    plt.show()


def ljung_box(x, h=20):
    n = len(x)
    r = np.array([autocorr(x, k) for k in range(1, h + 1)])
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, h + 1)))
    return q, stats.chi2.sf(q, h)


def runs_test(x):
    #Wald-Wolfowitz runs test above/below the median.
    s = x > np.median(x)
    n1, n2 = s.sum(), (~s).sum()
    runs = 1 + np.sum(s[1:] != s[:-1])
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = (mu - 1) * (mu - 2) / (n1 + n2 - 1)
    z = (runs - mu) / math.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))


def independence_tests(name, sample):
    #B2: formal tests, run after looking at the plot.
    q, p_lb = ljung_box(sample)
    z, p_r = runs_test(sample)
    print(f"  [B2 tests] lag-1 autocorr={autocorr(sample, 1):+.4f} | "
          f"Ljung-Box Q={q:.2f} (p={p_lb:.3f}) | runs z={z:+.2f} (p={p_r:.3f})  "
          f"-> {'PASS' if min(p_lb, p_r) > 0.05 else 'FAIL'} at 5%")


# main
def validate(name, sample, cdf=None, pdf=None, xlim=None):
    print(f"\n===== {name} =====")
    print("Step A: goodness of fit")
    if cdf is not None:
        print("  [A1 plot] histogram/CDF shown on screen -> check it looks similar")
        plot_gof(name, sample, cdf, pdf, xlim)
        gof_tests(name, sample, cdf)
    else:  # Compound Poisson: no closed-form CDF -> histogram + moments
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(sample, bins=60, density=True, alpha=.6)
        ax.set_title(f"{name}: histogram (atom at 0 + continuous part)")
        fig.savefig(f"hist_{name}.png", dpi=120)
        plt.show()
        lam, T, jr = COMPOUND_PARAMS
        print(f"  [A2 moments] mean={sample.mean():.4f} (theory {lam * T / jr:.4f}), "
              f"var={sample.var():.4f} (theory {2 * lam * T / jr**2:.4f}), "
              f"P(S=0)={np.mean(sample == 0):.4f} (theory {math.exp(-lam * T):.4f})")
    print("Step B: independence")
    print("  [B1 plot] lag plot / autocorrelation shown on screen -> check no pattern")
    plot_independence(name, sample)
    independence_tests(name, sample)


COMPOUND_PARAMS = (2.0, 1.0, 1.5)  # lambda, T, jump rate

if __name__ == "__main__":
    N = 10_000

    # Log-Normal(mu, sigma)
    mu, sigma = 0.0, 0.5
    ln = gen_lognormal(N, mu, sigma)
    pdf_ln = lambda x: np.exp(-(np.log(x) - mu) ** 2 / (2 * sigma**2)) / (x * sigma * math.sqrt(2 * math.pi))
    validate("LogNormal", ln, lambda x: cdf_lognormal(x, mu, sigma), pdf_ln, xlim=(0.01, 5))

    # Beta(2,2)
    be = gen_beta22(N)
    validate("Beta22", be, cdf_beta22, lambda x: 6 * x * (1 - x), xlim=(0, 1))

    # Compound Poisson with exponential jumps
    lam, T, jr = COMPOUND_PARAMS
    cp = gen_compound_poisson(N, lam, T, jr)
    validate("CompoundPoisson", cp)






    #LAB 6 - Mall model: logical schema + discrete-event simulator + KPIs + Markovianity check
#Dynamics in a Commercial and Entertainment Complex  --  discrete-event simulator

#Time unit: minutes.  Clock 0 = 10:00 (mall opens), observation window = 12 h (till 22:00).

#LOGICAL SCHEMA (open network, one entity = one visiting party arriving with one car)

# arrivals (non-homogeneous Poisson, hourly rate)
#    |
#    v
# [PARKING  capacity P] --full--> exterior queue (finite, impatient) --> lost (balk / renege / queue full)
#    |
#    v
# [CONCOURSE  (delay, no capacity limit)] <-------------------------------+
#    |  routing by profile (shopper / explorer / diner; diner prob. higher at meal times)
#   +--> [SUPERMARKET: shopping (delay) -> CHECKOUT (c servers, FIFO queue)] --+
#   +--> [GALLERY SHOPS: k sequential visits (delay)] -------------------------+
#  +--> [FOOD COURT: counters (c servers) -> TABLE (finite!) -> eating] ------+
# |        blocking-after-service: no free table => customer keeps the counter busy
#  v
# [EXIT PAYMENT GATES (g servers, FIFO)] --> parking stall released --> next car in exterior queue enters

#Non-Markovian ingredients (on purpose): non-stationary arrivals, lognormal durations,
#duration/choices depend on customer history, physical blocking of counters by full tables.
#Setting params["markov"]=True makes every duration exponential (idealised case).

import heapq
import math
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# parameters
BASE = dict(
    t_arr_end=660.0,          # arrivals stop at 21:00
    t_obs=720.0,              # statistics collected on [10:00, 22:00]; system then drains
    # arrival rate [vehicles/min] for each hour starting at 10:00 (Saturday profile)
    rate=[1.0, 1.8, 2.5, 2.8, 3.5, 4.2, 4.5, 4.0, 3.0, 2.0, 1.2, 0.5],
    parking_cap=330, ext_queue_max=40, p_balk=0.30, patience_mean=10.0,
    # profile probabilities: (shopper, explorer, diner)
    p_profile_normal=(0.35, 0.35, 0.30), p_profile_meal=(0.25, 0.25, 0.50),
    meal_windows=[(120, 270), (540, 660)],            # 12:00-14:30 and 19:00-21:00
    concourse_mean=6.0, concourse_cv=0.5,
    super_shop_mean=55.0, super_shop_cv=0.6,
    checkout_servers=5, checkout_mean=3.0, checkout_cv=0.5,
    shops_mean_visits=2.0, shop_visit_mean=20.0, shop_visit_cv=0.6,
    food_servers=6, food_service_mean=2.5, food_service_cv=0.7,
    tables=58, eat_mean_short=26.0, eat_mean_long=34.0, eat_cv=0.5, long_stay_threshold=60.0,
    gates=4, gate_mean=0.85, gate_cv=0.5,
    sample_every=5.0,
    markov=False,
)

TRACKED = ["parking", "parking_full", "ext_q", "concourse", "super_shop", "checkout_busy",
           "checkout_q", "gallery", "food_q", "food_busy", "food_blocked", "tables",
           "tables_full", "gate_busy", "gate_q", "foodq_x_full", "blocked_any"]


class Customer:
    __slots__ = ("id", "t_arr", "t_park", "profile", "plan", "tq", "t_blk", "did_food", "blk_time")

    def __init__(self, i, t):
        self.id, self.t_arr = i, t
        self.t_park = None
        self.profile = None
        self.plan = []
        self.tq = 0.0
        self.t_blk = None
        self.did_food = False
        self.blk_time = 0.0


# simulator
class Mall:
    def __init__(self, params, seed):
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.T_OBS = params["t_obs"]
        self.t, self.heap, self.seq, self.nid = 0.0, [], 0, 0
        # --- state
        self.parked = 0
        self.ext_q, self.ext_set = deque(), set()
        self.concourse = self.super_shop = self.gallery = 0
        self.checkout_busy, self.checkout_q = 0, deque()
        self.food_busy, self.food_q, self.food_blocked, self.tables = 0, deque(), deque(), 0
        self.gate_busy, self.gate_q = 0, deque()
        # --- statistics
        nh = int(math.ceil(params["t_arr_end"] / 60)) + 1
        self.arr_h, self.full_h = [0] * nh, [0] * nh
        self.n_arr = self.n_found_full = self.n_balk = self.n_renege = self.n_ext_full = 0
        self.done = []                      # (profile, sojourn_in, sojourn_total, did_food)
        self.w_ext, self.w_food, self.w_check, self.w_gate, self.block_times = [], [], [], [], []
        self.n_food = self.n_food_blocked = 0
        self.ta = {k: [0.0, 0.0, 0.0] for k in TRACKED}   # [value, last_time, area]
        self.samples = []

    # helpers
    def schedule(self, t, kind, data=None):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, data))

    def draw(self, mean, cv):
        #Duration with given mean; lognormal(cv) or exponential if markov=True.
        if self.p["markov"]:
            return self.rng.exponential(mean)
        s2 = math.log(1 + cv * cv)
        return self.rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2))

    def lam(self, t):
        r = self.p["rate"]
        return r[min(int(t // 60), len(r) - 1)]

    def next_arrival(self, t):
        # Non-homogeneous Poisson process by thinning.
        lmax = max(self.p["rate"])
        while True:
            t += self.rng.exponential(1.0 / lmax)
            if t >= self.p["t_arr_end"]:
                return None
            if self.rng.random() < self.lam(t) / lmax:
                return t

    def choose_profile(self, t):
        meal = any(a <= t < b for a, b in self.p["meal_windows"])
        probs = self.p["p_profile_meal" if meal else "p_profile_normal"]
        return self.rng.choice(["shopper", "explorer", "diner"], p=probs)

    # time-weighted statistics
    def refresh(self):
        t = min(self.t, self.T_OBS)
        food_q = len(self.food_q)
        full = int(self.tables >= self.p["tables"])
        cur = dict(parking=self.parked, parking_full=int(self.parked >= self.p["parking_cap"]),
                   ext_q=len(self.ext_q), concourse=self.concourse, super_shop=self.super_shop,
                   checkout_busy=self.checkout_busy, checkout_q=len(self.checkout_q),
                   gallery=self.gallery, food_q=food_q, food_busy=self.food_busy,
                   food_blocked=len(self.food_blocked), tables=self.tables, tables_full=full,
                   gate_busy=self.gate_busy, gate_q=len(self.gate_q),
                   foodq_x_full=food_q * full, blocked_any=int(len(self.food_blocked) > 0))
        for k, v in cur.items():
            a = self.ta[k]
            a[2] += a[0] * (t - a[1])
            a[1], a[0] = t, v

    # main loop
    def run(self):
        t0 = self.next_arrival(0.0)
        if t0 is not None:
            self.schedule(t0, "ARR")
        self.schedule(0.0, "SAMPLE")
        while self.heap:
            t, _, kind, data = heapq.heappop(self.heap)
            self.t = t
            getattr(self, "ev_" + kind)(data)
            self.refresh()
        return self.results()

    # events: arrival / parking
    def ev_ARR(self, _):
        t = self.t
        nxt = self.next_arrival(t)
        if nxt is not None:
            self.schedule(nxt, "ARR")
        self.nid += 1
        c = Customer(self.nid, t)
        h = int(t // 60)
        self.n_arr += 1
        self.arr_h[h] += 1
        if self.parked < self.p["parking_cap"]:
            self.park(c)
            return
        self.n_found_full += 1
        self.full_h[h] += 1
        if self.rng.random() < self.p["p_balk"]:
            self.n_balk += 1
        elif len(self.ext_q) >= self.p["ext_queue_max"]:
            self.n_ext_full += 1
        else:
            self.ext_q.append(c)
            self.ext_set.add(c)
            self.schedule(t + self.rng.exponential(self.p["patience_mean"]), "RENEGE", c)

    def ev_RENEGE(self, c):
        if c in self.ext_set:
            self.ext_q.remove(c)
            self.ext_set.discard(c)
            self.n_renege += 1

    def park(self, c):
        self.parked += 1
        c.t_park = self.t
        c.profile = self.choose_profile(self.t)
        c.plan = {"shopper": ["SUPER"], "explorer": ["SHOPS"], "diner": ["FOOD"]}[c.profile]
        self.go_concourse(c)

    # concourse
    def go_concourse(self, c):
        self.concourse += 1
        self.schedule(self.t + self.draw(self.p["concourse_mean"], self.p["concourse_cv"]), "CONC_END", c)

    def ev_CONC_END(self, c):
        self.concourse -= 1
        if c.plan:
            {"SUPER": self.start_super, "SHOPS": self.start_shops, "FOOD": self.start_food}[c.plan.pop(0)](c)
        else:
            self.gate_arrive(c)

    def after_activity(self, c, stage):
        #Choice of the next activity depends on the customer's history (elapsed time).
        elapsed = self.t - c.t_park
        if stage == "FOOD":
            c.did_food = True
            if c.profile == "diner" and not c.plan and self.rng.random() < 0.25:
                c.plan.append("SHOPS")
        elif not c.did_food and "FOOD" not in c.plan:
            if self.rng.random() < (0.15 if elapsed < 45 else 0.45):
                c.plan.append("FOOD")
        self.go_concourse(c)

    # supermarket
    def start_super(self, c):
        self.super_shop += 1
        self.schedule(self.t + self.draw(self.p["super_shop_mean"], self.p["super_shop_cv"]), "SHOP_END", c)

    def ev_SHOP_END(self, c):
        self.super_shop -= 1
        c.tq = self.t
        if self.checkout_busy < self.p["checkout_servers"]:
            self.start_checkout(c)
        else:
            self.checkout_q.append(c)

    def start_checkout(self, c):
        self.checkout_busy += 1
        self.w_check.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["checkout_mean"], self.p["checkout_cv"]), "CHECKOUT_END", c)

    def ev_CHECKOUT_END(self, c):
        self.checkout_busy -= 1
        if self.checkout_q:
            self.start_checkout(self.checkout_q.popleft())
        self.after_activity(c, "SUPER")

    # gallery shops
    def start_shops(self, c):
        k = 1 + self.rng.poisson(self.p["shops_mean_visits"])
        dur = sum(self.draw(self.p["shop_visit_mean"], self.p["shop_visit_cv"]) for _ in range(k))
        self.gallery += 1
        self.schedule(self.t + dur, "SHOPS_END", c)

    def ev_SHOPS_END(self, c):
        self.gallery -= 1
        self.after_activity(c, "SHOPS")

    # food court (counters + finite tables + blocking after service)
    def start_food(self, c):
        self.n_food += 1
        c.tq = self.t
        if self.food_busy < self.p["food_servers"]:
            self.start_food_service(c)
        else:
            self.food_q.append(c)

    def start_food_service(self, c):
        self.food_busy += 1
        self.w_food.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["food_service_mean"], self.p["food_service_cv"]), "FOOD_SERVED", c)

    def release_counter(self):
        self.food_busy -= 1
        if self.food_q:
            self.start_food_service(self.food_q.popleft())

    def start_eating(self, c):
        # eating time depends on how long the customer has already been in the mall
        long_stay = (self.t - c.t_park) > self.p["long_stay_threshold"]
        mean = self.p["eat_mean_long"] if long_stay else self.p["eat_mean_short"]
        self.schedule(self.t + self.draw(mean, self.p["eat_cv"]), "EAT_END", c)

    def ev_FOOD_SERVED(self, c):
        if self.tables < self.p["tables"]:
            self.tables += 1
            self.release_counter()
            self.start_eating(c)
        else:                                   # no table: customer keeps the counter busy
            c.t_blk = self.t
            self.food_blocked.append(c)
            self.n_food_blocked += 1

    def ev_EAT_END(self, c):
        self.tables -= 1
        if self.food_blocked:                   # propagate: the table goes to the oldest blocked one
            b = self.food_blocked.popleft()
            b.blk_time = self.t - b.t_blk
            self.block_times.append(b.blk_time)
            self.tables += 1
            self.release_counter()
            self.start_eating(b)
        self.after_activity(c, "FOOD")

    # exit gates
    def gate_arrive(self, c):
        c.tq = self.t
        if self.gate_busy < self.p["gates"]:
            self.start_gate(c)
        else:
            self.gate_q.append(c)

    def start_gate(self, c):
        self.gate_busy += 1
        self.w_gate.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["gate_mean"], self.p["gate_cv"]), "GATE_END", c)

    def ev_GATE_END(self, c):
        self.gate_busy -= 1
        if self.gate_q:
            self.start_gate(self.gate_q.popleft())
        self.parked -= 1
        self.done.append((c.profile, self.t - c.t_park, self.t - c.t_arr, c.did_food))
        while self.ext_q and self.parked < self.p["parking_cap"]:
            n = self.ext_q.popleft()
            self.ext_set.discard(n)
            self.w_ext.append(self.t - n.t_arr)
            self.park(n)

    # sampling of the state for time-series plots
    def ev_SAMPLE(self, _):
        self.samples.append((self.t, self.parked, len(self.ext_q), self.concourse, self.tables,
                             len(self.food_blocked), len(self.food_q), len(self.checkout_q), len(self.gate_q)))
        if self.t + self.p["sample_every"] <= self.T_OBS:
            self.schedule(self.t + self.p["sample_every"], "SAMPLE")

    # KPIs of one replication
    def results(self):
        T, p = self.T_OBS, self.p
        avg = {k: self.ta[k][2] / T for k in TRACKED}
        soj_in = np.array([d[1] for d in self.done])
        soj_tot = np.array([d[2] for d in self.done])
        prof = np.array([d[0] for d in self.done])
        full_t = avg["tables_full"]
        r = dict(
            n_arrivals=self.n_arr,
            P_arrival_finds_parking_full=self.n_found_full / self.n_arr,
            frac_lost=(self.n_balk + self.n_renege + self.n_ext_full) / self.n_arr,
            P_parking_full_time=avg["parking_full"],
            parking_utilization=avg["parking"] / p["parking_cap"],
            mean_wait_exterior=np.mean(self.w_ext) if self.w_ext else 0.0,
            mean_sojourn_in=soj_in.mean(),
            p95_sojourn_in=np.percentile(soj_in, 95),
            mean_sojourn_total=soj_tot.mean(),
            mean_sojourn_shopper=soj_in[prof == "shopper"].mean(),
            mean_sojourn_explorer=soj_in[prof == "explorer"].mean(),
            mean_sojourn_diner=soj_in[prof == "diner"].mean(),
            util_checkout=avg["checkout_busy"] / p["checkout_servers"],
            mean_wait_checkout=np.mean(self.w_check),
            util_food_counters_incl_blocked=avg["food_busy"] / p["food_servers"],
            util_food_counters_real_service=(avg["food_busy"] - avg["food_blocked"]) / p["food_servers"],
            util_tables=avg["tables"] / p["tables"],
            P_tables_full_time=full_t,
            P_some_counter_blocked_time=avg["blocked_any"],
            frac_food_customers_blocked=self.n_food_blocked / max(self.n_food, 1),
            mean_block_time=np.mean(self.block_times) if self.block_times else 0.0,
            mean_wait_food=np.mean(self.w_food),
            mean_food_queue=avg["food_q"],
            food_queue_given_tables_full=avg["foodq_x_full"] / full_t if full_t > 0 else float("nan"),
            food_queue_given_tables_not_full=(avg["food_q"] - avg["foodq_x_full"]) / (1 - full_t),
            util_gates=avg["gate_busy"] / p["gates"],
            mean_wait_gate=np.mean(self.w_gate),
            mean_concourse_occupancy=avg["concourse"],
        )
        return r


# experiments
def replicate(params, R=20, seed0=1000):
    sims, res = [], []
    for i in range(R):
        m = Mall(params, seed0 + i)
        res.append(m.run())
        sims.append(m)
    return sims, res


def ci(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return v.mean(), h


def erlang_b(a, c):
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def print_kpis(res):
    print("\n" + "=" * 78)
    print(f"KPIs  (mean +- 95% CI over {len(res)} replications; times in minutes)")
    print("=" * 78)
    for k in res[0]:
        m, h = ci([r[k] for r in res])
        print(f"  {k:<42s} {m:10.3f} +- {h:.3f}")


def validate_markov_parking(R=5):
    #Idealised case: stationary Poisson arrivals, no waiting room, nothing else ever blocks.
    #Then the parking lot is an M/G/c/c loss system -> blocking = Erlang-B (insensitive to the stay distribution).
    cap, big = 100, 10_000
    free = dict(BASE, t_arr_end=20000.0, t_obs=20000.0, ext_queue_max=0, p_balk=0.0, tables=big,
                food_servers=big, checkout_servers=big, gates=big, markov=True, sample_every=1e9)
    # pilot run (huge parking) to measure the mean stay, then choose lambda so that offered load ~ 0.95*cap
    pilot = Mall(dict(free, rate=[0.5] * 400, parking_cap=big, t_arr_end=3000.0, t_obs=3000.0), 1).run()
    lam = 0.95 * cap / pilot["mean_sojourn_in"]
    prm = dict(free, rate=[lam] * 400, parking_cap=cap)
    sims, res = replicate(prm, R=R, seed0=7)
    pb = np.mean([sum(s.full_h[5:]) / sum(s.arr_h[5:]) for s in sims])   # skip first 5 h (warm-up)
    ES = np.mean([r["mean_sojourn_in"] for r in res])
    print("\n" + "=" * 78)
    print("VALIDATION in the Markovian idealisation (stationary, exponential, no waiting room)")
    print("=" * 78)
    print(f"  lambda={lam:.3f}/min, mean time in parking E[S]={ES:.1f} min, offered load a={lam * ES:.1f} Erl, {cap} stalls")
    print(f"  simulated blocking probability : {pb:.4f}")
    print(f"  Erlang-B formula               : {erlang_b(lam * ES, cap):.4f}")


def compare_with_erlang_at_peak(sims, res, hour=6, cap=None):
    #What a naive Markov (Erlang-B) formula would predict at the peak hour vs the simulation.
    cap = cap or BASE["parking_cap"]
    ES = np.mean([r["mean_sojourn_in"] for r in res])
    lam = BASE["rate"][hour]
    sim = np.mean([s.full_h[hour] / s.arr_h[hour] for s in sims])
    print("\n" + "=" * 78)
    print(f"REAL (non-Markov) SYSTEM at the peak hour {10 + hour}:00-{11 + hour}:00")
    print("=" * 78)
    print(f"  simulated P(arrival finds parking full)  : {sim:.4f}")
    print(f"  Erlang-B with lambda={lam}, E[S]={ES:.0f} min   : {erlang_b(lam * ES, cap):.4f}   (stationary Markov approximation)")


# plots
def plot_all(sims):
    S = np.array([np.array(s.samples) for s in sims])       # R x n_samples x 9
    mean = S.mean(axis=0)
    hrs = 10 + mean[:, 0] / 60
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    ax[0, 0].plot(hrs, mean[:, 1], label="occupied stalls")
    ax[0, 0].axhline(BASE["parking_cap"], color="r", ls="--", label="capacity")
    ax[0, 0].plot(hrs, mean[:, 2], label="exterior queue")
    ax[0, 0].set_title("Parking"); ax[0, 0].legend()
    ax[0, 1].plot(hrs, mean[:, 3]); ax[0, 1].set_title("People in the concourse")
    ax[1, 0].plot(hrs, mean[:, 4], label="tables in use")
    ax[1, 0].axhline(BASE["tables"], color="r", ls="--", label="table capacity")
    ax[1, 0].plot(hrs, mean[:, 5] * 5, label="blocked counters x5 (scaled)")
    ax[1, 0].plot(hrs, mean[:, 6], label="food-court queue")
    ax[1, 0].set_title("Food court: saturation -> blocking -> queue"); ax[1, 0].legend()
    ax[1, 1].plot(hrs, mean[:, 7], label="checkout queue")
    ax[1, 1].plot(hrs, mean[:, 8], label="exit-gate queue")
    ax[1, 1].set_title("Other queues"); ax[1, 1].legend()
    for a in ax[1]:
        a.set_xlabel("time of day [h]")
    fig.suptitle("Mean state over replications (bottleneck propagation)")
    fig.tight_layout()
    fig.savefig("mall_timeseries.png", dpi=120)
    plt.show()

    fig, ax = plt.subplots(figsize=(7, 4))
    for prof in ["shopper", "explorer", "diner"]:
        v = [d[1] for s in sims for d in s.done if d[0] == prof]
        ax.hist(v, bins=50, density=True, alpha=.5, label=prof)
    ax.set_title("Sojourn time in the mall (from parking entry to exit)")
    ax.set_xlabel("minutes"); ax.legend()
    fig.tight_layout()
    fig.savefig("mall_sojourn.png", dpi=120)
    plt.show()


#main
if __name__ == "__main__":
    sims, res = replicate(BASE, R=20)
    print_kpis(res)
    compare_with_erlang_at_peak(sims, res)
    validate_markov_parking()
    plot_all(sims)







#LAB 7 - Simulator implementation + scenario analysis (standalone: contains the Lab 6 simulator)
#Dynamics in a Commercial and Entertainment Complex  --  discrete-event simulator
# =================================================================================
#Time unit: minutes.  Clock 0 = 10:00 (mall opens), observation window = 12 h (till 22:00).

#LOGICAL SCHEMA (open network, one entity = one visiting party arriving with one car)

# arrivals (non-homogeneous Poisson, hourly rate)
#    |
#    v
# [PARKING  capacity P] --full--> exterior queue (finite, impatient) --> lost (balk / renege / queue full)
#   |
#    v
# [CONCOURSE  (delay, no capacity limit)] <-------------------------------+
#    |  routing by profile (shopper / explorer / diner; diner prob. higher at meal times)
#    +--> [SUPERMARKET: shopping (delay) -> CHECKOUT (c servers, FIFO queue)] --+
#    +--> [GALLERY SHOPS: k sequential visits (delay)] -------------------------+
#    +--> [FOOD COURT: counters (c servers) -> TABLE (finite!) -> eating] ------+
#    |        blocking-after-service: no free table => customer keeps the counter busy
#    v
# [EXIT PAYMENT GATES (g servers, FIFO)] --> parking stall released --> next car in exterior queue enters

#Non-Markovian ingredients (on purpose): non-stationary arrivals, lognormal durations,
#duration/choices depend on customer history, physical blocking of counters by full tables.
#Setting params["markov"]=True makes every duration exponential (idealised case).

import csv
import heapq
import math
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# parameters
BASE = dict(
    t_arr_end=660.0,          # arrivals stop at 21:00
    t_obs=720.0,              # statistics collected on [10:00, 22:00]; system then drains
    # arrival rate [vehicles/min] for each hour starting at 10:00 (Saturday profile)
    rate=[1.0, 1.8, 2.5, 2.8, 3.5, 4.2, 4.5, 4.0, 3.0, 2.0, 1.2, 0.5],
    parking_cap=330, ext_queue_max=40, p_balk=0.30, patience_mean=10.0,
    # profile probabilities: (shopper, explorer, diner)
    p_profile_normal=(0.35, 0.35, 0.30), p_profile_meal=(0.25, 0.25, 0.50),
    meal_windows=[(120, 270), (540, 660)],            # 12:00-14:30 and 19:00-21:00
    concourse_mean=6.0, concourse_cv=0.5,
    super_shop_mean=55.0, super_shop_cv=0.6,
    checkout_servers=5, checkout_mean=3.0, checkout_cv=0.5,
    shops_mean_visits=2.0, shop_visit_mean=20.0, shop_visit_cv=0.6,
    food_servers=6, food_service_mean=2.5, food_service_cv=0.7,
    tables=58, eat_mean_short=26.0, eat_mean_long=34.0, eat_cv=0.5, long_stay_threshold=60.0,
    gates=4, gate_mean=0.85, gate_cv=0.5,
    sample_every=5.0,
    markov=False,
)

TRACKED = ["parking", "parking_full", "ext_q", "concourse", "super_shop", "checkout_busy",
           "checkout_q", "gallery", "food_q", "food_busy", "food_blocked", "tables",
           "tables_full", "gate_busy", "gate_q", "foodq_x_full", "blocked_any"]


class Customer:
    __slots__ = ("id", "t_arr", "t_park", "profile", "plan", "tq", "t_blk", "did_food", "blk_time")

    def __init__(self, i, t):
        self.id, self.t_arr = i, t
        self.t_park = None
        self.profile = None
        self.plan = []
        self.tq = 0.0
        self.t_blk = None
        self.did_food = False
        self.blk_time = 0.0


#simulator
class Mall:
    def __init__(self, params, seed):
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.T_OBS = params["t_obs"]
        self.t, self.heap, self.seq, self.nid = 0.0, [], 0, 0
        # --- state
        self.parked = 0
        self.ext_q, self.ext_set = deque(), set()
        self.concourse = self.super_shop = self.gallery = 0
        self.checkout_busy, self.checkout_q = 0, deque()
        self.food_busy, self.food_q, self.food_blocked, self.tables = 0, deque(), deque(), 0
        self.gate_busy, self.gate_q = 0, deque()
        # --- statistics
        nh = int(math.ceil(params["t_arr_end"] / 60)) + 1
        self.arr_h, self.full_h = [0] * nh, [0] * nh
        self.n_arr = self.n_found_full = self.n_balk = self.n_renege = self.n_ext_full = 0
        self.done = []                      # (profile, sojourn_in, sojourn_total, did_food)
        self.w_ext, self.w_food, self.w_check, self.w_gate, self.block_times = [], [], [], [], []
        self.n_food = self.n_food_blocked = 0
        self.ta = {k: [0.0, 0.0, 0.0] for k in TRACKED}   # [value, last_time, area]
        self.samples = []

    # helpers
    def schedule(self, t, kind, data=None):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, data))

    def draw(self, mean, cv):
        # Duration with given mean; lognormal(cv) or exponential if markov=True.
        if self.p["markov"]:
            return self.rng.exponential(mean)
        s2 = math.log(1 + cv * cv)
        return self.rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2))

    def lam(self, t):
        r = self.p["rate"]
        return r[min(int(t // 60), len(r) - 1)]

    def next_arrival(self, t):
        # Non-homogeneous Poisson process by thinning.
        lmax = max(self.p["rate"])
        while True:
            t += self.rng.exponential(1.0 / lmax)
            if t >= self.p["t_arr_end"]:
                return None
            if self.rng.random() < self.lam(t) / lmax:
                return t

    def choose_profile(self, t):
        meal = any(a <= t < b for a, b in self.p["meal_windows"])
        probs = self.p["p_profile_meal" if meal else "p_profile_normal"]
        return self.rng.choice(["shopper", "explorer", "diner"], p=probs)

    #time-weighted statistics
    def refresh(self):
        t = min(self.t, self.T_OBS)
        food_q = len(self.food_q)
        full = int(self.tables >= self.p["tables"])
        cur = dict(parking=self.parked, parking_full=int(self.parked >= self.p["parking_cap"]),
                   ext_q=len(self.ext_q), concourse=self.concourse, super_shop=self.super_shop,
                   checkout_busy=self.checkout_busy, checkout_q=len(self.checkout_q),
                   gallery=self.gallery, food_q=food_q, food_busy=self.food_busy,
                   food_blocked=len(self.food_blocked), tables=self.tables, tables_full=full,
                   gate_busy=self.gate_busy, gate_q=len(self.gate_q),
                   foodq_x_full=food_q * full, blocked_any=int(len(self.food_blocked) > 0))
        for k, v in cur.items():
            a = self.ta[k]
            a[2] += a[0] * (t - a[1])
            a[1], a[0] = t, v

    # main loop
    def run(self):
        t0 = self.next_arrival(0.0)
        if t0 is not None:
            self.schedule(t0, "ARR")
        self.schedule(0.0, "SAMPLE")
        while self.heap:
            t, _, kind, data = heapq.heappop(self.heap)
            self.t = t
            getattr(self, "ev_" + kind)(data)
            self.refresh()
        return self.results()

    # events: arrival / parking
    def ev_ARR(self, _):
        t = self.t
        nxt = self.next_arrival(t)
        if nxt is not None:
            self.schedule(nxt, "ARR")
        self.nid += 1
        c = Customer(self.nid, t)
        h = int(t // 60)
        self.n_arr += 1
        self.arr_h[h] += 1
        if self.parked < self.p["parking_cap"]:
            self.park(c)
            return
        self.n_found_full += 1
        self.full_h[h] += 1
        if self.rng.random() < self.p["p_balk"]:
            self.n_balk += 1
        elif len(self.ext_q) >= self.p["ext_queue_max"]:
            self.n_ext_full += 1
        else:
            self.ext_q.append(c)
            self.ext_set.add(c)
            self.schedule(t + self.rng.exponential(self.p["patience_mean"]), "RENEGE", c)

    def ev_RENEGE(self, c):
        if c in self.ext_set:
            self.ext_q.remove(c)
            self.ext_set.discard(c)
            self.n_renege += 1

    def park(self, c):
        self.parked += 1
        c.t_park = self.t
        c.profile = self.choose_profile(self.t)
        c.plan = {"shopper": ["SUPER"], "explorer": ["SHOPS"], "diner": ["FOOD"]}[c.profile]
        self.go_concourse(c)

    # concourse
    def go_concourse(self, c):
        self.concourse += 1
        self.schedule(self.t + self.draw(self.p["concourse_mean"], self.p["concourse_cv"]), "CONC_END", c)

    def ev_CONC_END(self, c):
        self.concourse -= 1
        if c.plan:
            {"SUPER": self.start_super, "SHOPS": self.start_shops, "FOOD": self.start_food}[c.plan.pop(0)](c)
        else:
            self.gate_arrive(c)

    def after_activity(self, c, stage):
        #Choice of the next activity depends on the customer's history (elapsed time).
        elapsed = self.t - c.t_park
        if stage == "FOOD":
            c.did_food = True
            if c.profile == "diner" and not c.plan and self.rng.random() < 0.25:
                c.plan.append("SHOPS")
        elif not c.did_food and "FOOD" not in c.plan:
            if self.rng.random() < (0.15 if elapsed < 45 else 0.45):
                c.plan.append("FOOD")
        self.go_concourse(c)

    # supermarket
    def start_super(self, c):
        self.super_shop += 1
        self.schedule(self.t + self.draw(self.p["super_shop_mean"], self.p["super_shop_cv"]), "SHOP_END", c)

    def ev_SHOP_END(self, c):
        self.super_shop -= 1
        c.tq = self.t
        if self.checkout_busy < self.p["checkout_servers"]:
            self.start_checkout(c)
        else:
            self.checkout_q.append(c)

    def start_checkout(self, c):
        self.checkout_busy += 1
        self.w_check.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["checkout_mean"], self.p["checkout_cv"]), "CHECKOUT_END", c)

    def ev_CHECKOUT_END(self, c):
        self.checkout_busy -= 1
        if self.checkout_q:
            self.start_checkout(self.checkout_q.popleft())
        self.after_activity(c, "SUPER")

    # gallery shops
    def start_shops(self, c):
        k = 1 + self.rng.poisson(self.p["shops_mean_visits"])
        dur = sum(self.draw(self.p["shop_visit_mean"], self.p["shop_visit_cv"]) for _ in range(k))
        self.gallery += 1
        self.schedule(self.t + dur, "SHOPS_END", c)

    def ev_SHOPS_END(self, c):
        self.gallery -= 1
        self.after_activity(c, "SHOPS")

    # food court (counters + finite tables + blocking after service)
    def start_food(self, c):
        self.n_food += 1
        c.tq = self.t
        if self.food_busy < self.p["food_servers"]:
            self.start_food_service(c)
        else:
            self.food_q.append(c)

    def start_food_service(self, c):
        self.food_busy += 1
        self.w_food.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["food_service_mean"], self.p["food_service_cv"]), "FOOD_SERVED", c)

    def release_counter(self):
        self.food_busy -= 1
        if self.food_q:
            self.start_food_service(self.food_q.popleft())

    def start_eating(self, c):
        # eating time depends on how long the customer has already been in the mall
        long_stay = (self.t - c.t_park) > self.p["long_stay_threshold"]
        mean = self.p["eat_mean_long"] if long_stay else self.p["eat_mean_short"]
        self.schedule(self.t + self.draw(mean, self.p["eat_cv"]), "EAT_END", c)

    def ev_FOOD_SERVED(self, c):
        if self.tables < self.p["tables"]:
            self.tables += 1
            self.release_counter()
            self.start_eating(c)
        else:                                   # no table: customer keeps the counter busy
            c.t_blk = self.t
            self.food_blocked.append(c)
            self.n_food_blocked += 1

    def ev_EAT_END(self, c):
        self.tables -= 1
        if self.food_blocked:                   # propagate: the table goes to the oldest blocked one
            b = self.food_blocked.popleft()
            b.blk_time = self.t - b.t_blk
            self.block_times.append(b.blk_time)
            self.tables += 1
            self.release_counter()
            self.start_eating(b)
        self.after_activity(c, "FOOD")

    # exit gates
    def gate_arrive(self, c):
        c.tq = self.t
        if self.gate_busy < self.p["gates"]:
            self.start_gate(c)
        else:
            self.gate_q.append(c)

    def start_gate(self, c):
        self.gate_busy += 1
        self.w_gate.append(self.t - c.tq)
        self.schedule(self.t + self.draw(self.p["gate_mean"], self.p["gate_cv"]), "GATE_END", c)

    def ev_GATE_END(self, c):
        self.gate_busy -= 1
        if self.gate_q:
            self.start_gate(self.gate_q.popleft())
        self.parked -= 1
        self.done.append((c.profile, self.t - c.t_park, self.t - c.t_arr, c.did_food))
        while self.ext_q and self.parked < self.p["parking_cap"]:
            n = self.ext_q.popleft()
            self.ext_set.discard(n)
            self.w_ext.append(self.t - n.t_arr)
            self.park(n)

    # sampling of the state for time-series plots
    def ev_SAMPLE(self, _):
        self.samples.append((self.t, self.parked, len(self.ext_q), self.concourse, self.tables,
                             len(self.food_blocked), len(self.food_q), len(self.checkout_q), len(self.gate_q)))
        if self.t + self.p["sample_every"] <= self.T_OBS:
            self.schedule(self.t + self.p["sample_every"], "SAMPLE")

    # KPIs of one replication
    def results(self):
        T, p = self.T_OBS, self.p
        avg = {k: self.ta[k][2] / T for k in TRACKED}
        soj_in = np.array([d[1] for d in self.done])
        soj_tot = np.array([d[2] for d in self.done])
        prof = np.array([d[0] for d in self.done])
        full_t = avg["tables_full"]
        r = dict(
            n_arrivals=self.n_arr,
            P_arrival_finds_parking_full=self.n_found_full / self.n_arr,
            frac_lost=(self.n_balk + self.n_renege + self.n_ext_full) / self.n_arr,
            P_parking_full_time=avg["parking_full"],
            parking_utilization=avg["parking"] / p["parking_cap"],
            mean_wait_exterior=np.mean(self.w_ext) if self.w_ext else 0.0,
            mean_sojourn_in=soj_in.mean(),
            p95_sojourn_in=np.percentile(soj_in, 95),
            mean_sojourn_total=soj_tot.mean(),
            mean_sojourn_shopper=soj_in[prof == "shopper"].mean(),
            mean_sojourn_explorer=soj_in[prof == "explorer"].mean(),
            mean_sojourn_diner=soj_in[prof == "diner"].mean(),
            util_checkout=avg["checkout_busy"] / p["checkout_servers"],
            mean_wait_checkout=np.mean(self.w_check),
            util_food_counters_incl_blocked=avg["food_busy"] / p["food_servers"],
            util_food_counters_real_service=(avg["food_busy"] - avg["food_blocked"]) / p["food_servers"],
            util_tables=avg["tables"] / p["tables"],
            P_tables_full_time=full_t,
            P_some_counter_blocked_time=avg["blocked_any"],
            frac_food_customers_blocked=self.n_food_blocked / max(self.n_food, 1),
            mean_block_time=np.mean(self.block_times) if self.block_times else 0.0,
            mean_wait_food=np.mean(self.w_food),
            mean_food_queue=avg["food_q"],
            food_queue_given_tables_full=avg["foodq_x_full"] / full_t if full_t > 0 else float("nan"),
            food_queue_given_tables_not_full=(avg["food_q"] - avg["foodq_x_full"]) / (1 - full_t),
            util_gates=avg["gate_busy"] / p["gates"],
            mean_wait_gate=np.mean(self.w_gate),
            mean_concourse_occupancy=avg["concourse"],
        )
        return r


# experiments
def replicate(params, R=20, seed0=1000):
    sims, res = [], []
    for i in range(R):
        m = Mall(params, seed0 + i)
        res.append(m.run())
        sims.append(m)
    return sims, res


def ci(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return v.mean(), h


def erlang_b(a, c):
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def print_kpis(res):
    print("\n" + "=" * 78)
    print(f"KPIs  (mean +- 95% CI over {len(res)} replications; times in minutes)")
    print("=" * 78)
    for k in res[0]:
        m, h = ci([r[k] for r in res])
        print(f"  {k:<42s} {m:10.3f} +- {h:.3f}")


def validate_markov_parking(R=5):
    # Idealised case: stationary Poisson arrivals, no waiting room, nothing else ever blocks.
    # Then the parking lot is an M/G/c/c loss system -> blocking = Erlang-B (insensitive to the stay distribution).
    cap, big = 100, 10_000
    free = dict(BASE, t_arr_end=20000.0, t_obs=20000.0, ext_queue_max=0, p_balk=0.0, tables=big,
                food_servers=big, checkout_servers=big, gates=big, markov=True, sample_every=1e9)
    # pilot run (huge parking) to measure the mean stay, then choose lambda so that offered load ~ 0.95*cap
    pilot = Mall(dict(free, rate=[0.5] * 400, parking_cap=big, t_arr_end=3000.0, t_obs=3000.0), 1).run()
    lam = 0.95 * cap / pilot["mean_sojourn_in"]
    prm = dict(free, rate=[lam] * 400, parking_cap=cap)
    sims, res = replicate(prm, R=R, seed0=7)
    pb = np.mean([sum(s.full_h[5:]) / sum(s.arr_h[5:]) for s in sims])   # skip first 5 h (warm-up)
    ES = np.mean([r["mean_sojourn_in"] for r in res])
    print("\n" + "=" * 78)
    print("VALIDATION in the Markovian idealisation (stationary, exponential, no waiting room)")
    print("=" * 78)
    print(f"  lambda={lam:.3f}/min, mean time in parking E[S]={ES:.1f} min, offered load a={lam * ES:.1f} Erl, {cap} stalls")
    print(f"  simulated blocking probability : {pb:.4f}")
    print(f"  Erlang-B formula               : {erlang_b(lam * ES, cap):.4f}")


def compare_with_erlang_at_peak(sims, res, hour=6, cap=None):
    # What a naive Markov (Erlang-B) formula would predict at the peak hour vs the simulation.
    cap = cap or BASE["parking_cap"]
    ES = np.mean([r["mean_sojourn_in"] for r in res])
    lam = BASE["rate"][hour]
    sim = np.mean([s.full_h[hour] / s.arr_h[hour] for s in sims])
    print("\n" + "=" * 78)
    print(f"REAL (non-Markov) SYSTEM at the peak hour {10 + hour}:00-{11 + hour}:00")
    print("=" * 78)
    print(f"  simulated P(arrival finds parking full)  : {sim:.4f}")
    print(f"  Erlang-B with lambda={lam}, E[S]={ES:.0f} min   : {erlang_b(lam * ES, cap):.4f}   (stationary Markov approximation)")


# plots
def plot_all(sims):
    S = np.array([np.array(s.samples) for s in sims])       # R x n_samples x 9
    mean = S.mean(axis=0)
    hrs = 10 + mean[:, 0] / 60
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    ax[0, 0].plot(hrs, mean[:, 1], label="occupied stalls")
    ax[0, 0].axhline(BASE["parking_cap"], color="r", ls="--", label="capacity")
    ax[0, 0].plot(hrs, mean[:, 2], label="exterior queue")
    ax[0, 0].set_title("Parking"); ax[0, 0].legend()
    ax[0, 1].plot(hrs, mean[:, 3]); ax[0, 1].set_title("People in the concourse")
    ax[1, 0].plot(hrs, mean[:, 4], label="tables in use")
    ax[1, 0].axhline(BASE["tables"], color="r", ls="--", label="table capacity")
    ax[1, 0].plot(hrs, mean[:, 5] * 5, label="blocked counters x5 (scaled)")
    ax[1, 0].plot(hrs, mean[:, 6], label="food-court queue")
    ax[1, 0].set_title("Food court: saturation -> blocking -> queue"); ax[1, 0].legend()
    ax[1, 1].plot(hrs, mean[:, 7], label="checkout queue")
    ax[1, 1].plot(hrs, mean[:, 8], label="exit-gate queue")
    ax[1, 1].set_title("Other queues"); ax[1, 1].legend()
    for a in ax[1]:
        a.set_xlabel("time of day [h]")
    fig.suptitle("Mean state over replications (bottleneck propagation)")
    fig.tight_layout()
    fig.savefig("mall_timeseries.png", dpi=120)
    plt.show()

    fig, ax = plt.subplots(figsize=(7, 4))
    for prof in ["shopper", "explorer", "diner"]:
        v = [d[1] for s in sims for d in s.done if d[0] == prof]
        ax.hist(v, bins=50, density=True, alpha=.5, label=prof)
    ax.set_title("Sojourn time in the mall (from parking entry to exit)")
    ax.set_xlabel("minutes"); ax.legend()
    fig.tight_layout()
    fig.savefig("mall_sojourn.png", dpi=120)
    plt.show()




# =============================================================================
# LAB 7 -- scenario analysis
# LAB 7 - run several scenarios of the mall simulator (mall_simulation.py) and analyse how the
# chosen input parameters influence the dynamics.  Every output has a 95% confidence interval
# (Student-t over independent replications).
# 
# Scenarios = one-factor-at-a-time sweeps around the baseline:
#     1) food-court tables          (physical capacity that causes blocking)
#     2) parking capacity
#     3) arrival intensity          (all hourly rates multiplied by a factor)
#     4) food-court counters        (servers)
# Common random numbers: every scenario uses the same seeds, so differences between scenarios
# are not hidden by sampling noise.
# =============================================================================
R_LAB7 = 15  # replications per scenario

SWEEPS = {
    "tables":   ("Food-court tables", "tables", [40, 50, 58, 70, 90]),
    "parking":  ("Parking capacity", "parking_cap", [250, 300, 330, 400, 500]),
    "load":     ("Arrival-rate multiplier", "load", [0.7, 0.85, 1.0, 1.15, 1.3]),
    "counters": ("Food-court counters", "food_servers", [4, 5, 6, 8, 10]),
}

# metric -> label for the table / plots
METRICS = {
    "P_arrival_finds_parking_full": "P(arrival finds parking full)",
    "frac_lost": "fraction of visitors lost",
    "mean_sojourn_in": "mean sojourn [min]",
    "util_tables": "table utilization",
    "P_tables_full_time": "P(tables full)",
    "frac_food_customers_blocked": "fraction of diners blocked",
    "mean_wait_food": "mean wait at counters [min]",
    "mean_food_queue": "mean food queue length",
}


def make_params(key, value):
    prm = dict(BASE)
    if key == "load":
        prm["rate"] = [r * value for r in BASE["rate"]]
    else:
        prm[key] = value
    return prm


def run_sweep(name):
    title, key, values = SWEEPS[name]
    rows = []
    for v in values:
        _, res = replicate(make_params(key, v), R=R_LAB7, seed0=1000)
        row = {"sweep": name, "value": v}
        for m in METRICS:
            mean, hw = ci([r[m] for r in res])
            row[m], row[m + "_hw"] = mean, hw
        rows.append(row)
    return rows


def print_table(name, rows):
    title, key, _ = SWEEPS[name]
    print("\n" + "=" * 100)
    print(f"Sweep: {title}   (mean +- 95% CI, {R_LAB7} replications)")
    print("=" * 100)
    print(f"{key:>14s} | " + " | ".join(f"{lab[:22]:>22s}" for lab in METRICS.values()))
    for r in rows:
        print(f"{r['value']:>14} | " + " | ".join(f"{r[m]:>10.3f} +-{r[m + '_hw']:<8.3f}" for m in METRICS))


def plot_sweep(name, rows):
    title, key, _ = SWEEPS[name]
    x = [r["value"] for r in rows]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for a, (m, lab) in zip(ax.ravel(), METRICS.items()):
        a.errorbar(x, [r[m] for r in rows], yerr=[r[m + "_hw"] for r in rows], marker="o", capsize=3)
        a.set_title(lab, fontsize=10)
        a.set_xlabel(title)
        a.grid(alpha=.3)
    fig.suptitle(f"Effect of: {title}  (error bars = 95% CI)")
    fig.tight_layout()
    fig.savefig(f"lab7_{name}.png", dpi=110)
    plt.show()



# ----------------------------------------------------------------------------- main
# MODE = "lab6"  -> simulator + KPIs + Erlang-B validation + time-series plots
# MODE = "lab7"  -> scenario sweeps with confidence intervals (takes a few minutes)
# MODE = "lab7"  -> everything
MODE = "lab7"


def run_lab6():
    sims, res = replicate(BASE, R=20)
    print_kpis(res)
    compare_with_erlang_at_peak(sims, res)
    validate_markov_parking()
    plot_all(sims)


def run_lab7():
    all_rows = []
    for name in SWEEPS:
        rows = run_sweep(name)
        all_rows += rows
        print_table(name, rows)
        plot_sweep(name, rows)
    with open("lab7_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("\nAll results saved in lab7_results.csv")


if __name__ == "__main__":
    if MODE in ("lab6", "both"):
        run_lab6()
    if MODE in ("lab7", "both"):
        run_lab7()
