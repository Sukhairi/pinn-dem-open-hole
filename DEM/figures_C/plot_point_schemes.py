import numpy as np
import matplotlib.pyplot as plt

RH = 1.0 / 6.0
N = 1458
SEED = 0
A, BETA = 2.0, 0.2

def r_outer(theta):
    return np.where(theta <= 0.25*np.pi, 1.0/np.cos(theta), 1.0/np.sin(theta))

def sample_uniform_area(n, rng):
    out, got = [], 0
    while got < n:
        c = rng.random((max(4*(n-got), 64), 2))
        c = c[np.hypot(c[:,0], c[:,1]) >= RH]
        out.append(c); got += len(c)
    return np.concatenate(out)[:n]

def sample_clustered(n, rng, a=A, beta=BETA):
    n_u = int(rng.binomial(n, beta))
    rho = np.empty(n)
    rho[:n_u] = rng.random(n_u)
    u = rng.random(n - n_u)
    rho[n_u:] = 1.0 - (1.0-u)**(1.0/(a+1.0))
    th = rng.random(n) * (0.5*np.pi)
    Rout = r_outer(th)
    r = (1.0-rho)*RH + rho*Rout
    return np.column_stack([r*np.cos(th), r*np.sin(th)])

def sample_hotspot(n, rng, a=A, beta=BETA):
    n_u = int(rng.binomial(n, beta))
    xy_u = sample_uniform_area(n_u, rng)
    m = n - n_u
    u1, u2 = rng.random(m), rng.random(m)
    rho = 1.0 - (1.0-u1)**(1.0/(a+1.0))
    t = 1.0 - (1.0-u2)**(1.0/(a+1.0))
    th = t * (0.5*np.pi)
    Rout = r_outer(th)
    r = (1.0-rho)*RH + rho*Rout
    xy_p = np.column_stack([r*np.cos(th), r*np.sin(th)])
    return np.vstack([xy_u, xy_p])

def rho_theta_of(x, y):
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    Rout = r_outer(th)
    rho = (r - RH) / (Rout - RH)
    jac = r * (Rout - RH)
    return rho, th, jac

def density_clustered(xy, a=A, beta=BETA):
    rho, th, jac = rho_theta_of(xy[:,0], xy[:,1])
    rho = np.clip(rho, 0, 1)
    q_rho = beta + (1-beta)*(a+1)*(1-rho)**a
    return q_rho * (2.0/np.pi) / jac

def density_peak(xy, a=A):
    rho, th, jac = rho_theta_of(xy[:,0], xy[:,1])
    rho = np.clip(rho, 0, 1)
    t = np.clip(th/(0.5*np.pi), 0, 1)
    q_rho = (a+1)*(1-rho)**a
    q_t = (a+1)*(1-t)**a
    return q_rho * q_t * (2.0/np.pi) / jac

def density_hotspot(xy, a=A, beta=BETA):
    area = 1.0 - 0.25*np.pi*RH**2
    return beta/area + (1-beta)*density_peak(xy, a)

def gl(a, b, n):
    xi, wi = np.polynomial.legendre.leggauss(n)
    half = 0.5*(b-a); mid = 0.5*(b+a)
    return half*xi + mid, half*wi

def gauss_points(n_dom):
    n = max(2, int(round(np.sqrt(n_dom/2.0))))
    rho, _ = gl(0.0, 1.0, n)
    xs = []
    for a, b in ((0.0, 0.25*np.pi), (0.25*np.pi, 0.5*np.pi)):
        th, _ = gl(a, b, n)
        TH, RHO = np.meshgrid(th, rho, indexing="ij")
        Rout = r_outer(TH)
        r = (1.0-RHO)*RH + RHO*Rout
        xs.append(np.column_stack([(r*np.cos(TH)).ravel(), (r*np.sin(TH)).ravel()]))
    return np.vstack(xs)

def build_scheme(scheme, n_dom, seed=SEED):
    rng = np.random.default_rng(seed)
    area = 1.0 - 0.25*np.pi*RH**2
    if scheme == "gauss":
        xy = gauss_points(n_dom)
        w = np.full(len(xy), area/len(xy))
    elif scheme in ("uniform_random", "uniform_resampled"):
        xy = sample_uniform_area(n_dom, rng)
        w = np.full(n_dom, area/n_dom)
    elif scheme == "clustered":
        xy = sample_clustered(n_dom, rng)
        w = 1.0/(n_dom*density_clustered(xy))
    elif scheme == "clustered_naive":
        xy = sample_clustered(n_dom, rng)
        w = np.full(n_dom, area/n_dom)
    elif scheme == "hotspot":
        xy = sample_hotspot(n_dom, rng)
        w = 1.0/(n_dom*density_hotspot(xy))
    else:  # mixed, mixed_resampled
        n_u = n_dom // 2
        xy = np.vstack([sample_uniform_area(n_u, rng), sample_clustered(n_dom-n_u, rng)])
        f_u = n_u/n_dom
        p = f_u*(1.0/area) + (1-f_u)*density_clustered(xy)
        w = 1.0/(n_dom*p)
    return xy, w

schemes = ["gauss", "uniform_random", "clustered", "clustered_naive",
           "hotspot", "mixed", "uniform_resampled", "mixed_resampled"]
titles = {
    "gauss": "gauss (deterministic, baseline)\nstable for every optimizer and N>=1458",
    "uniform_random": "uniform_random (random, FIXED)\nfails completely for every N and optimizer",
    "clustered": "clustered (dense near hole, correct weights, FIXED)\nfails completely",
    "clustered_naive": "clustered_naive (deliberately WRONG weights, FIXED)\nworst failure",
    "hotspot": "hotspot (dense near the peak point, FIXED)\nfails completely",
    "mixed": "mixed (blend, FIXED)\nfails completely",
    "uniform_resampled": "uniform_resampled (random, REDRAWN every iteration)\nstable",
    "mixed_resampled": "mixed_resampled (blend, REDRAWN every iteration)\nstable, SCF needs re-checking",
}

fig, axes = plt.subplots(2, 4, figsize=(20, 10.5))
theta_arc = np.linspace(0, 0.5*np.pi, 200)

for ax, scheme in zip(axes.ravel(), schemes):
    xy, w = build_scheme(scheme, N)
    # color by log10 of importance weight to show weight variance (fixed schemes)
    wn = w / (np.sum(w) / len(w))
    c = np.log10(wn)
    sc = ax.scatter(xy[:,0], xy[:,1], c=c, cmap="viridis", s=6, vmin=-1.5, vmax=2.5)
    ax.plot(RH*np.cos(theta_arc), RH*np.sin(theta_arc), color="crimson", lw=1.5)
    ax.plot([0,0],[RH,1],color="k",lw=0.8)
    ax.plot([RH,1],[0,0],color="k",lw=0.8)
    ax.plot([1,1],[0,1],color="k",lw=0.8)
    ax.plot([0,1],[1,1],color="k",lw=0.8)
    ax.set_xlim(-0.02,1.05); ax.set_ylim(-0.02,1.05)
    ax.set_aspect("equal")
    ax.set_title(titles[scheme], fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("Eight DEM collocation point schemes on the plate-with-hole domain (N=1458, seed=0)\ncolour = log10(normalised weight); red = hole edge, peak stress point at (RH,0)",
             fontsize=12)
cbar = fig.colorbar(fig.axes[0].collections[0], ax=axes, shrink=0.7, pad=0.02)
cbar.set_label("log10(weight / mean weight)")
fig.savefig("skema_titik_kolokasi.png", dpi=150, bbox_inches="tight")
print("saved skema_titik_kolokasi.png")
