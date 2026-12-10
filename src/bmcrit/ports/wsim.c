/* Direct simulation of loopv2's world (the chain's own moves, by Gillespie) with Sigma as a continuous rule state
   updated at each refresh of Y by the published rule, or (mode KER) as levels moved by the port's kernel, or (mode
   HELD) a constant gain. Rates are model.build's, written out here (sim.py's check compares this simulator, in mode KER,
   with the exact chain's stationary law). Readings: the table pY[ix][c][k] is passed in (model.ydist, so identical).
   Rules (mode RULE): 1 bog, 2 sh, 3 rb, 4 aif, 5 hgf (published: pi1 and pi2 carried), 6 hgf_held (the port's
   construction without levels), 7 pd (Piray & Daw 2021, Rao-Blackwellised particle filter).
   Statistics per replica: for c in {0,1}: time, time broken, int lnK, int lnK^2, int K, int K^2, int lnK before the
   clip to [K_lo, K_hi] (descriptive), time per gain bin;
   counts of refresh transitions between gain bins (for the declared fallback's empirical kernel). */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static uint64_t s4[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nxt(void) { const uint64_t r = rotl(s4[1] * 5, 7) * 9; const uint64_t t = s4[1] << 17;
  s4[2] ^= s4[0]; s4[3] ^= s4[1]; s4[1] ^= s4[2]; s4[0] ^= s4[3]; s4[2] ^= t; s4[3] = rotl(s4[3], 45); return r; }
static inline double U(void) { return ((nxt() >> 11) + 0.5) * 0x1.0p-53; }
static void seed(uint64_t s) { for (int i = 0; i < 4; i++) { s += 0x9e3779b97f4a7c15ULL; uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s4[i] = z ^ (z >> 31); } }
static double gauss(void) { double u1 = U(), u2 = U(); return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2); }
static double gam(double a) { /* Marsaglia-Tsang */
  if (a < 1) { double u = U(); return gam(a + 1) * pow(u, 1.0 / a); }
  double d = a - 1.0 / 3, c = 1 / sqrt(9 * d);
  for (;;) { double x, v; do { x = gauss(); v = 1 + c * x; } while (v <= 0); v = v * v * v; double u = U();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v; if (log(u) < 0.5 * x * x + d * (1 - v + log(v))) return d * v; } }
static double betav(double a, double b) { double x = gam(a), y = (b == 0.5) ? 0.5 * pow(gauss(), 2) : gam(b);
  return x / (x + y); }

typedef struct {
  /* world */
  int NX, nd, ny, two, working, wear; double hx, h, g, T, rb, kr, kc, delta, rho, arest, ry, kb;
  double q[2], a[2]; const double *gx, *gd, *gy; const double *pY; /* pY[(ix*2+c)*ny+k], ix in 0..NX (NX = broken) */
  /* Sigma */
  int mode; /* 0 RULE, 1 KER, 2 HELD */ int rule; double par[16]; double lo, hi; /* theta support */
  int L; const double *Ks; const double *ker; /* ker[(((c*L+s)*ny+j)*ny+k)*L+t] */ const double *lvl; double Khold;
  double Klo, Khi; double lnK_lo, lnK_hi; /* bins: L bins over [lnK_lo, lnK_hi], edges at midpoints */
} W;

#define NPMAX 256
typedef struct { double th, s1, pi2; int lev; int np; double z[NPMAX], yp[NPMAX], off[NPMAX], w[NPMAX], b[NPMAX]; } S;
/* PD (rule 7): z, yp and w hold ln z, ln y and ln w (Amendment A2) */

static double clipd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* gain from the rule state */
static double lnK_of(const W *w, const S *s) {
  const double *p = w->par; double th = s->th;
  switch (w->rule) {
  case 1: return 0.5 * (p[3] + p[4] * (th - p[5]) + th);            /* bog: p3 ln q_n, p4 slope, p5 l_n */
  case 2: return 0.5 * (log(p[1]) - log(th));                        /* sh: p1 Qhat */
  case 3: case 4: return log(p[1]) + th;                             /* rb/aif: p1 k1 */
  case 5: case 6: return 0.5 * (p[1] * th + p[2] - log(p[3]));       /* hgf: p1 kappa, p2 omega1, p3 rhohat */
  case 7: { double m2 = 0, mq = 0; for (int i = 0; i < s->np; i++) { m2 += s->b[i] * (-s->z[i]); mq += s->b[i] * (-s->yp[i]); }
    return 0.5 * (m2 + log(w->ry) - mq); }
  }
  return 0;
}
static double RAW;
static double gainK(const W *w, const S *s, double *lnk) {
  double l;
  if (w->mode == 1) l = log(w->Ks[s->lev]); else if (w->mode == 2) l = log(w->Khold); else l = lnK_of(w, s);
  RAW = l; l = clipd(l, w->lnK_lo, w->lnK_hi); *lnk = l; return exp(l);
}
static int bin_of(const W *w, double lnk) { double f = (lnk - w->lnK_lo) / (w->lnK_hi - w->lnK_lo) * (w->L - 1);
  int b = (int)floor(f + 0.5); return b < 0 ? 0 : (b >= w->L ? w->L - 1 : b); }

/* HGF level 1 at steady state given mu2 */
static void hgf_l1(const W *w, double m, double *v1, double *pih1, double *g1) {
  const double *p = w->par; double t = 1 / w->ry; *v1 = t * exp(p[1] * m + p[2]); double s = p[3];
  double Pm = 0.5 * (*v1 + sqrt(*v1 * *v1 + 4 * *v1 * s)); *pih1 = 1 / Pm; *g1 = *v1 * *pih1; }

static void rule_step(const W *w, S *s, double y, double y2) {
  const double *p = w->par; double th = s->th;
  switch (w->rule) {
  case 1: { double D = y2 - y; th += 0.5 * p[0] * (1 - exp(th) * D * D / 2); s->th = clipd(th, w->lo, w->hi); break; }
  case 2: { double v = p[2]; double Pm = 0.5 * (v + sqrt(v * v + 4 * v * th)); double raw = (1 - p[0]) * th + p[0] * (y2 * y2 - Pm);
    s->th = raw <= 0 ? w->lo : clipd(raw, w->lo, w->hi); break; }
  case 3: th += 0.5 * p[0] * (1 - exp(th) * y2 * y2); s->th = clipd(th, w->lo, w->hi); break;
  case 4: th += p[0] * (0.5 * (1 - exp(th) * y2 * y2) - p[2] * (th - p[3])); s->th = clipd(th, w->lo, w->hi); break;
  case 5: case 6: {
    double kap = p[1], t = 1 / w->ry, om2 = p[4], v1, pih1, g1;
    if (w->rule == 6) hgf_l1(w, th, &v1, &pih1, &g1);
    else { v1 = t * exp(kap * th + p[2]); pih1 = 1 / (s->s1 + v1); g1 = v1 * pih1; }
    double piu = 1 / p[3], pi1 = pih1 + piu, dmu1 = (piu / pi1) * y2, d1 = (1 / pi1 + dmu1 * dmu1) * pih1 - 1;
    double pr2;
    if (w->rule == 6) { double a = 0.5 * (kap * g1) * (kap * g1), b = t * exp(om2); pr2 = a / 2 + sqrt(a * a / 4 + a / b); }
    else pr2 = s->pi2;
    double pih2 = 1 / (1 / pr2 + t * exp(om2));
    double pi2 = pih2 + 0.5 * (kap * g1) * (kap * g1) + (kap * g1) * (kap * g1) * d1 - 0.5 * kap * kap * g1 * d1;
    if (pi2 > 0) { th += 0.5 * kap * g1 * d1 / pi2; if (w->rule == 5) s->pi2 = pi2; }
    else if (w->rule == 5) s->pi2 = pih2;
    if (w->rule == 5) s->s1 = 1 / pi1;
    s->th = clipd(th, w->lo, w->hi); break; }
  case 7: { /* PD: prediction, weighting, systematic resampling at ESS/N < ratio, Kalman update, re-centering.
       Amendment A2: each particle carries ln z (volatility precision), ln y (stochasticity precision) and ln w (its
       Kalman variance), so the published update is computed in log form. Under readings that repeat exactly (Y constant
       while the strain is constant and the noise is below Y's rounding), the published filter drives z, y up and w down
       without bound; in plain doubles they overflowed to inf (w to 0), S2 = 0, e^2/S2 = 0/0 = NaN. The log form is the
       same arithmetic with the range of ln instead of the range of doubles. */
    int n = s->np; double ev = p[0], es = p[1], av = 0.5 * ev / (1 - ev), as = 0.5 * es / (1 - es);
    double mx = -INFINITY, lwt[NPMAX], lS[NPMAX], qq[NPMAX];
    for (int i = 0; i < n; i++) {
      s->z[i] += log(betav(av, 0.5) + 2.220446049250313e-16) - log(ev);
      s->yp[i] += log(betav(as, 0.5) + 2.220446049250313e-16) - log(es);
      double a = s->w[i], b2 = -s->z[i], c2 = -s->yp[i], m = fmax(a, fmax(b2, c2));
      lS[i] = m + log(exp(a - m) + exp(b2 - m) + exp(c2 - m));              /* ln(w + v + s) */
      double e = y2 - s->off[i];
      qq[i] = (e == 0) ? -INFINITY : 2 * log(fabs(e)) - log(2.0) - lS[i];    /* ln(e^2 / (2 S2)) */
      lwt[i] = log(s->b[i] + 1e-300) - 0.5 * lS[i] - exp(qq[i]); if (lwt[i] > mx) mx = lwt[i]; }
    if (!(mx > -INFINITY)) {  /* every e^2/S2 overflowed: the exact limit puts all weight on the smallest e^2/S2 */
      double qmin = INFINITY; for (int i = 0; i < n; i++) if (qq[i] < qmin) qmin = qq[i];
      for (int i = 0; i < n; i++) lwt[i] = (qq[i] == qmin) ? 0.0 : -INFINITY; mx = 0.0; }
    double sb = 0; for (int i = 0; i < n; i++) { s->b[i] = exp(lwt[i] - mx); sb += s->b[i]; }
    double ss = 0; for (int i = 0; i < n; i++) { s->b[i] /= sb; ss += s->b[i] * s->b[i]; }
    if (1.0 / ss / n < p[2]) {
      double z2[NPMAX], y2a[NPMAX], o2[NPMAX], w2[NPMAX], u0 = U() / n, cum = s->b[0]; int j = 0;
      for (int i = 0; i < n; i++) { double u = u0 + (double)i / n; while (u > cum && j < n - 1) { j++; cum += s->b[j]; }
        z2[i] = s->z[j]; y2a[i] = s->yp[j]; o2[i] = s->off[j]; w2[i] = s->w[j]; }
      for (int i = 0; i < n; i++) { s->z[i] = z2[i]; s->yp[i] = y2a[i]; s->off[i] = o2[i]; s->w[i] = w2[i]; s->b[i] = 1.0 / n; } }
    double mo = 0;
    for (int i = 0; i < n; i++) {
      double a = s->w[i], b2 = -s->z[i], c2 = -s->yp[i], mA = fmax(a, b2), lA = mA + log(exp(a - mA) + exp(b2 - mA));  /* ln(w + v) */
      double mS = fmax(lA, c2), lS2 = mS + log(exp(lA - mS) + exp(c2 - mS));                                       /* ln(w + v + s) */
      double al = exp(lA - lS2);
      s->off[i] += al * (y2 - s->off[i]); s->w[i] = c2 - lS2 + lA;     /* w' = (1 - al)(w + v) = s (w + v) / (w + v + s) */
      mo += s->b[i] * s->off[i]; }
    for (int i = 0; i < n; i++) s->off[i] -= mo;
    break; }
  }
}

static void lev_step(const W *w, S *s, int c, int j, int k) {
  const double *row = w->ker + ((((size_t)c * w->L + s->lev) * w->ny + j) * w->ny + k) * w->L;
  double u = U(), cum = 0; for (int t = 0; t < w->L; t++) { cum += row[t]; if (u < cum) { s->lev = t; return; } }
}

/* run one replica. state in/out: st[0..5] = ix, id, ir, c, I, iy; Sigma state in S (opened by caller via init args).
   stats: out[c*(7+L) + 0..] = T, Tbroken, int lnK, int lnK^2, int K, int K^2, int raw lnK, then L bin times.
   trans (may be NULL): counts[((b*ny+j)*ny+k)*L+b2] at refreshes with I = 1 (mode RULE).  */
int run(const W *w, int *st, double th0, double T_burn, double T_rec, uint64_t sd, double *out, double *trans, double *diag) {
  seed(sd); S *s = (S *)calloc(1, sizeof(S)); int L = w->L;
  s->th = th0; s->lev = (int)th0; s->s1 = 0.0; s->pi2 = 1.0;
  if (w->rule == 5) { double v1, pih1, g1; hgf_l1(w, th0, &v1, &pih1, &g1); s->s1 = 1 / (pih1 + 1 / w->par[3]);
    double a = 0.5 * g1 * g1, b = exp(w->par[4]) / w->ry; s->pi2 = a / 2 + sqrt(a * a / 4 + a / b); }
  if (w->rule == 7) { s->np = (int)w->par[3]; double v0 = w->par[4], s0 = w->par[5];
    double w0 = 0.5 * (-v0 + sqrt(v0 * v0 + 4 * v0 * s0));
    for (int i = 0; i < s->np; i++) { s->z[i] = -log(v0); s->yp[i] = -log(s0); s->off[i] = 0; s->w[i] = log(w0); s->b[i] = 1.0 / s->np; } }
  int ix = st[0], id = st[1], ir = st[2], c = st[3], I = st[4], iy = st[5];
  double t = 0, Tend = T_burn + T_rec; long nev = 0, nref = 0;
  int NX = w->NX, nd = w->nd, ny = w->ny;
  while (t < Tend) {
    int live = ix < NX; double x = live ? w->gx[ix] : 0.0, d = w->gd[id], r = w->gd[ir], y = w->gy[iy];
    double lnk; double K = gainK(w, s, &lnk); double raw = RAW;
    if (!isfinite(lnk) || !isfinite(raw)) { st[0] = ix; st[1] = id; st[2] = ir; st[3] = c; st[4] = I; st[5] = iy;
      if (diag) { diag[0] = (double)nev; diag[1] = (double)nref; diag[2] = t; diag[3] = raw; }
      free(s); return -1; }   /* A2: a non-finite gain stops the replica (it was binned silently into the lowest bin) */
    double rt[16]; int ne = 0;
    /* 0,1: B up/down (or to broken at edges); 2: kb; 3: rebuild */
    double bu = 0, bd = 0;
    if (live) { double mu = w->g * ((d - r) - x), var = 2 * w->T * w->g, base = var / (2 * w->hx * w->hx);
      bu = base + (mu > 0 ? mu : 0) / w->hx; bd = base + (mu < 0 ? -mu : 0) / w->hx; }
    rt[0] = bu; rt[1] = bd; rt[2] = live ? w->kb : 0; rt[3] = live ? 0 : w->rb;
    /* 4,5: D */
    { double mu = -w->a[c] * d, base = w->q[c] / (2 * w->h * w->h);
      rt[4] = id < nd - 1 ? base + (mu > 0 ? mu : 0) / w->h : 0; rt[5] = id > 0 ? base + (mu < 0 ? -mu : 0) / w->h : 0; }
    /* 6,7: R */
    { double mu = live ? K * y : -w->kr * r;
      rt[6] = ir < nd - 1 ? (mu > 0 ? mu : 0) / w->h : 0; rt[7] = ir > 0 ? (mu < 0 ? -mu : 0) / w->h : 0; }
    /* 8: C; 9: Y refresh; 10: I */
    rt[8] = w->two ? w->kc : 0; rt[9] = w->ry;
    rt[10] = 0; if (w->wear && !w->working) { if (I == 1) rt[10] = w->delta; else if (live && fabs(x) <= w->arest) rt[10] = w->rho; }
    ne = 11; double tot = 0; for (int e = 0; e < ne; e++) tot += rt[e];
    double dt = -log(U()) / tot;
    /* statistics over [t, t+dt) within the recording window */
    double a0 = t > T_burn ? t : T_burn, a1 = t + dt < Tend ? t + dt : Tend;
    if (a1 > a0) { double h = a1 - a0; double *o = out + c * (7 + L);
      o[0] += h; if (!live) o[1] += h; o[2] += h * lnk; o[3] += h * lnk * lnk; o[4] += h * K; o[5] += h * K * K;
      o[6] += h * raw; o[7 + bin_of(w, lnk)] += h; }
    t += dt; if (t >= Tend) break; nev++;
    double u = U() * tot, cum = 0; int e = 0; for (; e < ne - 1; e++) { cum += rt[e]; if (u < cum) break; }
    switch (e) {
    case 0: if (ix == NX - 1) ix = NX; else ix++; break;
    case 1: if (ix == 0) ix = NX; else ix--; break;
    case 2: ix = NX; break;
    case 3: ix = NX / 2; break;
    case 4: id++; break; case 5: id--; break;
    case 6: ir++; break; case 7: ir--; break;
    case 8: c = 1 - c; break;
    case 9: { const double *py = w->pY + ((size_t)ix * 2 + c) * ny; double v = U(), cc = 0; int k = 0;
      for (; k < ny - 1; k++) { cc += py[k]; if (v < cc) break; }
      if (I == 1 || w->working) {
        if (w->mode == 0) { int b0 = 0; if (trans && t > T_burn) b0 = bin_of(w, lnk);
          rule_step(w, s, w->gy[iy], w->gy[k]);
          if (trans && t > T_burn) { double l2; gainK(w, s, &l2); trans[(((size_t)b0 * ny + iy) * ny + k) * L + bin_of(w, l2)] += 1; } }
        else if (w->mode == 1) lev_step(w, s, c, iy, k);
      }
      iy = k; nref++; break; }
    case 10: I = 1 - I; break;
    }
  }
  st[0] = ix; st[1] = id; st[2] = ir; st[3] = c; st[4] = I; st[5] = iy;
  if (diag) { diag[0] = (double)nev; diag[1] = (double)nref; diag[2] = s->th; diag[3] = (w->mode == 0) ? lnK_of(w, s) : 0.0; }
  free(s); return 0;
}
