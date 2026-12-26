#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 1.4
#define V 4

typedef double Cell[V];

static int ni, nj;
static double *px, *pr, *area, *radius, *dt;
static Cell *q, *w, *res, *old;

#define N(i, j) ((j) * (ni + 1) + (i))
#define C(i, j) (((j) + 2) * (ni + 4) + (i) + 2)

static void primitive(const double *u, double *p) {
    p[0] = u[0];
    p[1] = u[1] / u[0];
    p[2] = u[2] / u[0];
    p[3] = (G - 1) * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2]) / u[0]);
}

static void conserved(const double *p, double *u) {
    u[0] = p[0];
    u[1] = p[0] * p[1];
    u[2] = p[0] * p[2];
    u[3] = p[3] / (G - 1) + 0.5 * p[0] * (p[1] * p[1] + p[2] * p[2]);
}

static double limit(double a, double b) {
    double d = a * a + b * b;
    return a * b > 0 ? a * b * (a + b) / (d + 1e-30) : 0;
}

static void flux(const double *l, const double *r, double nx, double nr, double *f) {
    double ul = l[1] * nx + l[2] * nr, ur = r[1] * nx + r[2] * nr;
    double al = sqrt(G * l[3] / l[0]), ar = sqrt(G * r[3] / r[0]);
    double sl = fmin(ul - al, ur - ar), sr = fmax(ul + al, ur + ar);
    Cell a, b, fa, fb;
    conserved(l, a);
    conserved(r, b);
    fa[0] = a[0] * ul;
    fa[1] = a[1] * ul + l[3] * nx;
    fa[2] = a[2] * ul + l[3] * nr;
    fa[3] = (a[3] + l[3]) * ul;
    fb[0] = b[0] * ur;
    fb[1] = b[1] * ur + r[3] * nx;
    fb[2] = b[2] * ur + r[3] * nr;
    fb[3] = (b[3] + r[3]) * ur;
    if (sl >= 0) { memcpy(f, fa, sizeof(Cell)); return; }
    if (sr <= 0) { memcpy(f, fb, sizeof(Cell)); return; }
    for (int k = 0; k < V; k++) f[k] = (sr * fa[k] - sl * fb[k] + sl * sr * (b[k] - a[k])) / (sr - sl);
}

static void side(const double *a, const double *b, const double *c, const double *d, double *l, double *r) {
    for (int k = 0; k < V; k++) {
        l[k] = b[k] + 0.5 * limit(b[k] - a[k], c[k] - b[k]);
        r[k] = c[k] - 0.5 * limit(c[k] - b[k], d[k] - c[k]);
    }
    if (l[0] <= 0 || l[3] <= 0) memcpy(l, b, sizeof(Cell));
    if (r[0] <= 0 || r[3] <= 0) memcpy(r, c, sizeof(Cell));
}

static void mirror(const double *a, double nx, double nr, double *b) {
    double un = a[1] * nx + a[2] * nr;
    b[0] = a[0];
    b[1] = a[1] - 2 * un * nx;
    b[2] = a[2] - 2 * un * nr;
    b[3] = a[3];
}

static void ghosts(void) {
    for (int j = 0; j < nj; j++) {
        double *in = w[C(0, j)], u = fmax(in[1], 0), t = 1 - (G - 1) / 2 / G * u * u, p = pow(t, G / (G - 1));
        Cell inlet = {p / t, u, 0, p};
        memcpy(w[C(-1, j)], inlet, sizeof(Cell));
        memcpy(w[C(-2, j)], inlet, sizeof(Cell));
        memcpy(w[C(ni, j)], w[C(ni - 1, j)], sizeof(Cell));
        memcpy(w[C(ni + 1, j)], w[C(ni - 1, j)], sizeof(Cell));
    }
    for (int i = -2; i < ni + 2; i++) {
        int m = i < 0 ? 0 : i >= ni ? ni - 1 : i;
        double dx = px[N(m + 1, nj)] - px[N(m, nj)], dr = pr[N(m + 1, nj)] - pr[N(m, nj)], s = hypot(dx, dr);
        for (int g = 0; g < 2; g++) {
            mirror(w[C(i, g)], 0, 1, w[C(i, -1 - g)]);
            mirror(w[C(i, nj - 1 - g)], -dr / s, dx / s, w[C(i, nj + g)]);
        }
    }
}

static void residual(void) {
    ghosts();
    for (int k = 0; k < (ni + 4) * (nj + 4); k++) memset(res[k], 0, sizeof(Cell));
    Cell l, r, f;
    for (int j = 0; j < nj; j++)
        for (int i = 0; i <= ni; i++) {
            int a = N(i, j), b = N(i, j + 1);
            double nx = pr[b] - pr[a], nr = -(px[b] - px[a]), s = hypot(nx, nr), m = 0.5 * (pr[a] + pr[b]);
            side(w[C(i - 2, j)], w[C(i - 1, j)], w[C(i, j)], w[C(i + 1, j)], l, r);
            flux(l, r, nx / s, nr / s, f);
            for (int k = 0; k < V; k++) {
                res[C(i - 1, j)][k] -= f[k] * s * m;
                res[C(i, j)][k] += f[k] * s * m;
            }
        }
    for (int j = 0; j <= nj; j++)
        for (int i = 0; i < ni; i++) {
            int a = N(i, j), b = N(i + 1, j);
            double nx = -(pr[b] - pr[a]), nr = px[b] - px[a], s = hypot(nx, nr), m = 0.5 * (pr[a] + pr[b]);
            side(w[C(i, j - 2)], w[C(i, j - 1)], w[C(i, j)], w[C(i, j + 1)], l, r);
            if (j == nj) {
                double p = l[3];
                f[0] = f[3] = 0;
                f[1] = p * nx / s;
                f[2] = p * nr / s;
            } else flux(l, r, nx / s, nr / s, f);
            for (int k = 0; k < V; k++) {
                res[C(i, j - 1)][k] -= f[k] * s * m;
                res[C(i, j)][k] += f[k] * s * m;
            }
        }
    for (int j = 0; j < nj; j++)
        for (int i = 0; i < ni; i++) res[C(i, j)][2] += w[C(i, j)][3] * area[j * ni + i];
}

static double step(int i, int j) {
    double *p = w[C(i, j)], a = sqrt(G * p[3] / p[0]);
    int n = N(i, j), e = N(i + 1, j), t = N(i, j + 1);
    double ix = pr[t] - pr[n], ir = -(px[t] - px[n]), jx = -(pr[e] - pr[n]), jr = px[e] - px[n];
    double s = fabs(p[1] * ix + p[2] * ir) + a * hypot(ix, ir) + fabs(p[1] * jx + p[2] * jr) + a * hypot(jx, jr);
    return area[j * ni + i] / s;
}

static void load(FILE *in) {
    int head[2];
    if (fread(head, sizeof(int), 2, in) != 2) exit(2);
    ni = head[0];
    nj = head[1];
    size_t nodes = (ni + 1) * (nj + 1), cells = ni * nj, all = (ni + 4) * (nj + 4);
    px = malloc(nodes * sizeof(double));
    pr = malloc(nodes * sizeof(double));
    area = malloc(cells * sizeof(double));
    radius = malloc(cells * sizeof(double));
    dt = malloc(cells * sizeof(double));
    q = calloc(all, sizeof(Cell));
    w = calloc(all, sizeof(Cell));
    res = calloc(all, sizeof(Cell));
    old = calloc(all, sizeof(Cell));
    if (fread(px, sizeof(double), nodes, in) != nodes || fread(pr, sizeof(double), nodes, in) != nodes) exit(2);
    for (int j = 0; j < nj; j++)
        for (int i = 0; i < ni; i++) {
            if (fread(w[C(i, j)], sizeof(double), V, in) != V) exit(2);
            conserved(w[C(i, j)], q[C(i, j)]);
            int a = N(i, j), b = N(i + 1, j), c = N(i + 1, j + 1), d = N(i, j + 1);
            double t1 = 0.5 * ((px[b] - px[a]) * (pr[c] - pr[a]) - (px[c] - px[a]) * (pr[b] - pr[a]));
            double t2 = 0.5 * ((px[c] - px[a]) * (pr[d] - pr[a]) - (px[d] - px[a]) * (pr[c] - pr[a]));
            area[j * ni + i] = t1 + t2;
            radius[j * ni + i] = (t1 * (pr[a] + pr[b] + pr[c]) + t2 * (pr[a] + pr[c] + pr[d])) / 3 / (t1 + t2);
        }
}

static double advance(double courant) {
    double change = 0;
    memcpy(old, q, (ni + 4) * (nj + 4) * sizeof(Cell));
    for (int j = 0; j < nj; j++)
        for (int i = 0; i < ni; i++) dt[j * ni + i] = courant * step(i, j);
    for (int stage = 0; stage < 2; stage++) {
        residual();
        for (int j = 0; j < nj; j++)
            for (int i = 0; i < ni; i++) {
                int c = C(i, j), n = j * ni + i;
                for (int k = 0; k < V; k++) {
                    double u = q[c][k] + dt[n] / (area[n] * radius[n]) * res[c][k];
                    q[c][k] = stage ? 0.5 * (old[c][k] + u) : u;
                }
                primitive(q[c], w[c]);
                if (w[c][0] < 1e-6 || w[c][3] < 1e-7) {
                    w[c][0] = fmax(w[c][0], 1e-6);
                    w[c][3] = fmax(w[c][3], 1e-7);
                    conserved(w[c], q[c]);
                }
                if (stage) change += fabs(q[c][0] - old[c][0]) / old[c][0];
            }
    }
    return change / (ni * nj);
}

int main(int argc, char **argv) {
    if (argc < 5) return fprintf(stderr, "nozzle2d input output courant steps\n"), 1;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 2;
    load(in);
    fclose(in);
    double change = 0;
    for (long n = 0; n < atol(argv[4]); n++) {
        change = advance(atof(argv[3]));
        if (change != change) return fprintf(stderr, "stopped at step %ld\n", n), 3;
        if (change < 1e-10) break;
    }
    FILE *out = fopen(argv[2], "wb");
    for (int j = 0; j < nj; j++)
        for (int i = 0; i < ni; i++) fwrite(w[C(i, j)], sizeof(double), V, out);
    fclose(out);
    printf("%.3e\n", change);
    return 0;
}
