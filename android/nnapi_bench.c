// NNAPI int8 matmuls at the 368M model's shapes, on every NNAPI device.
//
// Each matrix is one CONV_2D 1x1 (the device notes say standalone
// FULLY_CONNECTED is broken on this phone's HTA driver): input [1, 1, T, cin]
// uint8, filter [cout, 1, 1, cin], int32 bias, output [1, 1, T, cout] uint8.
// Weights per tensor (QUANT8_ASYMM) or per output channel (QUANT8_SYMM_PER_CHANNEL).
//
//   nnapi_bench [--devices qti-hta,qti-dsp] [--tokens 1,32,128,256] [--reps 20]
//
// Prints compile time, ms per run (plain execution and burst), G multiply-adds/s,
// and the int8 result's error against a float matmul of the same data.

#include <android/NeuralNetworks.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { int _r = (x); if (_r != ANEURALNETWORKS_NO_ERROR) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, _r); return _r; } } while (0)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static uint64_t rng = 88172645463325252ull;
static float randn(void) {
    double u = 0, v = 0;
    while (u == 0) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; u = (rng >> 11) * (1.0 / 9007199254740992.0); }
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; v = (rng >> 11) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2 * log(u)) * cos(2 * M_PI * v));
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

typedef struct {
    int T, cin, cout, per_channel;
    float *wf, *xf, *yref;           // float weights [cout, cin], input [T, cin], reference [T, cout]
    void *wq; float *wscale;         // quantized weights (uint8 or int8), scales
    int32_t *bias;
    uint8_t *xq, *yq;
    float xs, ys; int xz, yz;
} Problem;

static void make(Problem *p, int T, int cin, int cout, int per_channel) {
    memset(p, 0, sizeof *p);
    p->T = T; p->cin = cin; p->cout = cout; p->per_channel = per_channel;
    p->wf = malloc(sizeof(float) * cin * cout);
    p->xf = malloc(sizeof(float) * T * cin);
    p->yref = malloc(sizeof(float) * T * cout);
    for (int r = 0; r < cout; r++) {
        float rs = 0.02f * expf(0.7f * randn());  // rows of different sizes, like trained weights
        for (int j = 0; j < cin; j++) p->wf[r * cin + j] = rs * randn();
    }
    for (int i = 0; i < T * cin; i++) p->xf[i] = randn() * ((i % 97) == 0 ? 8.0f : 1.0f);  // a few outlier features
    for (int t = 0; t < T; t++)
        for (int r = 0; r < cout; r++) {
            double s = 0;
            for (int j = 0; j < cin; j++) s += (double)p->wf[r * cin + j] * p->xf[t * cin + j];
            p->yref[t * cout + r] = (float)s;
        }
    // activations: asymmetric uint8 over their range
    float lo = 0, hi = 0, ylo = 0, yhi = 0;
    for (int i = 0; i < T * cin; i++) { if (p->xf[i] < lo) lo = p->xf[i]; if (p->xf[i] > hi) hi = p->xf[i]; }
    for (int i = 0; i < T * cout; i++) { if (p->yref[i] < ylo) ylo = p->yref[i]; if (p->yref[i] > yhi) yhi = p->yref[i]; }
    p->xs = (hi - lo) / 255.0f; p->xz = (int)lroundf(-lo / p->xs);
    p->ys = (yhi - ylo) / 255.0f; p->yz = (int)lroundf(-ylo / p->ys);
    p->xq = malloc(T * cin);
    for (int i = 0; i < T * cin; i++) { long q = lroundf(p->xf[i] / p->xs) + p->xz; p->xq[i] = q < 0 ? 0 : q > 255 ? 255 : q; }
    p->yq = malloc(T * cout);
    p->bias = calloc(cout, sizeof(int32_t));
    if (per_channel) {
        int8_t *w = malloc(cin * cout);
        p->wscale = malloc(sizeof(float) * cout);
        for (int r = 0; r < cout; r++) {
            float m = 0;
            for (int j = 0; j < cin; j++) m = fmaxf(m, fabsf(p->wf[r * cin + j]));
            p->wscale[r] = m / 127.0f;
            for (int j = 0; j < cin; j++) w[r * cin + j] = (int8_t)lroundf(p->wf[r * cin + j] / p->wscale[r]);
        }
        p->wq = w;
    } else {
        uint8_t *w = malloc(cin * cout);
        float m = 0;
        for (int i = 0; i < cin * cout; i++) m = fmaxf(m, fabsf(p->wf[i]));
        p->wscale = malloc(sizeof(float));
        p->wscale[0] = m / 127.0f;
        for (int i = 0; i < cin * cout; i++) w[i] = (uint8_t)(lroundf(p->wf[i] / p->wscale[0]) + 128);
        p->wq = w;
    }
}

static int build(Problem *p, ANeuralNetworksModel **out) {
    ANeuralNetworksModel *m;
    CHECK(ANeuralNetworksModel_create(&m));
    uint32_t din[4] = {1, 1, p->T, p->cin}, dw[4] = {p->cout, 1, 1, p->cin}, db[1] = {p->cout}, dout[4] = {1, 1, p->T, p->cout};
    ANeuralNetworksOperandType tin = {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, din, p->xs, p->xz};
    ANeuralNetworksOperandType tw = p->per_channel ? (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL, 4, dw, 0.0f, 0}
                                                   : (ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, dw, p->wscale[0], 128};
    ANeuralNetworksOperandType tb = {ANEURALNETWORKS_TENSOR_INT32, 1, db, p->per_channel ? 0.0f : p->xs * p->wscale[0], 0};
    ANeuralNetworksOperandType ti = {ANEURALNETWORKS_INT32, 0, NULL, 0, 0};
    ANeuralNetworksOperandType tout = {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, dout, p->ys, p->yz};
    CHECK(ANeuralNetworksModel_addOperand(m, &tin));   // 0
    CHECK(ANeuralNetworksModel_addOperand(m, &tw));    // 1
    CHECK(ANeuralNetworksModel_addOperand(m, &tb));    // 2
    for (int i = 0; i < 4; i++) CHECK(ANeuralNetworksModel_addOperand(m, &ti));  // 3 padding, 4-5 strides, 6 fuse
    CHECK(ANeuralNetworksModel_addOperand(m, &tout));  // 7
    if (p->per_channel) {
        ANeuralNetworksSymmPerChannelQuantParams q = {0, p->cout, p->wscale};
        CHECK(ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(m, 1, &q));
    }
    CHECK(ANeuralNetworksModel_setOperandValue(m, 1, p->wq, (size_t)p->cin * p->cout));
    CHECK(ANeuralNetworksModel_setOperandValue(m, 2, p->bias, sizeof(int32_t) * p->cout));
    int32_t pad = ANEURALNETWORKS_PADDING_VALID, one = 1, fuse = ANEURALNETWORKS_FUSED_NONE;
    CHECK(ANeuralNetworksModel_setOperandValue(m, 3, &pad, 4));
    CHECK(ANeuralNetworksModel_setOperandValue(m, 4, &one, 4));
    CHECK(ANeuralNetworksModel_setOperandValue(m, 5, &one, 4));
    CHECK(ANeuralNetworksModel_setOperandValue(m, 6, &fuse, 4));
    uint32_t ins[7] = {0, 1, 2, 3, 4, 5, 6}, outs[1] = {7}, mi[1] = {0}, mo[1] = {7};
    CHECK(ANeuralNetworksModel_addOperation(m, ANEURALNETWORKS_CONV_2D, 7, ins, 1, outs));
    CHECK(ANeuralNetworksModel_identifyInputsAndOutputs(m, 1, mi, 1, mo));
    CHECK(ANeuralNetworksModel_finish(m));
    *out = m;
    return 0;
}

static double rel_err(Problem *p) {
    double e = 0, n = 0;
    for (int i = 0; i < p->T * p->cout; i++) {
        double y = ((int)p->yq[i] - p->yz) * (double)p->ys;
        e += (y - p->yref[i]) * (y - p->yref[i]);
        n += (double)p->yref[i] * p->yref[i];
    }
    return sqrt(e / n);
}

static int bench(const ANeuralNetworksDevice *dev, const char *dname, int T, int cin, int cout, int per_channel, int reps) {
    Problem p;
    make(&p, T, cin, cout, per_channel);
    ANeuralNetworksModel *m;
    if (build(&p, &m)) return 1;
    bool ok = false;
    if (ANeuralNetworksModel_getSupportedOperationsForDevices(m, &dev, 1, &ok) != 0 || !ok) {
        printf("%-14s %s T=%-3d %4dx%-4d  not supported\n", dname, per_channel ? "per-ch" : "tensor", T, cin, cout);
        ANeuralNetworksModel_free(m);
        return 0;
    }
    ANeuralNetworksCompilation *c;
    double t0 = now_ms();
    CHECK(ANeuralNetworksCompilation_createForDevices(m, &dev, 1, &c));
    CHECK(ANeuralNetworksCompilation_setPreference(c, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED));
    CHECK(ANeuralNetworksCompilation_finish(c));
    double t_compile = now_ms() - t0;

    // plain executions (create, set buffers, compute, free) as a one-off call would
    double *ts = malloc(sizeof(double) * reps);
    for (int i = 0; i < reps; i++) {
        double t = now_ms();
        ANeuralNetworksExecution *e;
        CHECK(ANeuralNetworksExecution_create(c, &e));
        CHECK(ANeuralNetworksExecution_setInput(e, 0, NULL, p.xq, (size_t)T * cin));
        CHECK(ANeuralNetworksExecution_setOutput(e, 0, NULL, p.yq, (size_t)T * cout));
        CHECK(ANeuralNetworksExecution_compute(e));
        ANeuralNetworksExecution_free(e);
        ts[i] = now_ms() - t;
    }
    qsort(ts, reps, sizeof(double), cmp_d);
    double t_plain = ts[reps / 2];
    double err = rel_err(&p);
    // burst: a reusable execution sent through one burst object
    ANeuralNetworksBurst *b;
    ANeuralNetworksExecution *e;
    double t_burst = -1;
    if (ANeuralNetworksBurst_create(c, &b) == 0 && ANeuralNetworksExecution_create(c, &e) == 0) {
        ANeuralNetworksExecution_setReusable(e, true);
        ANeuralNetworksExecution_setInput(e, 0, NULL, p.xq, (size_t)T * cin);
        ANeuralNetworksExecution_setOutput(e, 0, NULL, p.yq, (size_t)T * cout);
        int bad = 0;
        for (int i = 0; i < reps; i++) {
            double t = now_ms();
            if (ANeuralNetworksExecution_burstCompute(e, b) != 0) { bad = 1; break; }
            ts[i] = now_ms() - t;
        }
        if (!bad) { qsort(ts, reps, sizeof(double), cmp_d); t_burst = ts[reps / 2]; }
        ANeuralNetworksExecution_free(e);
        ANeuralNetworksBurst_free(b);
    }
    double macs = (double)T * cin * cout;
    double best = t_burst > 0 && t_burst < t_plain ? t_burst : t_plain;
    printf("%-14s %s T=%-3d %4dx%-4d  compile %6.0f ms  run %7.3f ms  burst %7.3f ms  %6.1f GMAC/s  err %.3f\n",
           dname, per_channel ? "per-ch" : "tensor", T, cin, cout, t_compile, t_plain, t_burst, macs / best / 1e6, err);
    fflush(stdout);
    ANeuralNetworksCompilation_free(c);
    ANeuralNetworksModel_free(m);
    free(ts);
    return 0;
}

int main(int argc, char **argv) {
    const char *want = "", *toks = "1,32,128,256";
    int reps = 20;
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--devices")) want = argv[++i];
        else if (!strcmp(argv[i], "--tokens")) toks = argv[++i];
        else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
    }
    uint32_t n = 0;
    ANeuralNetworks_getDeviceCount(&n);
    int shapes[4][2] = {{768, 2304}, {768, 768}, {768, 3072}, {3072, 768}};
    for (uint32_t d = 0; d < n; d++) {
        ANeuralNetworksDevice *dev;
        const char *name, *ver;
        int32_t type; int64_t fl;
        ANeuralNetworks_getDevice(d, &dev);
        ANeuralNetworksDevice_getName(dev, &name);
        ANeuralNetworksDevice_getVersion(dev, &ver);
        ANeuralNetworksDevice_getType(dev, &type);
        ANeuralNetworksDevice_getFeatureLevel(dev, &fl);
        printf("device %u: %s (type %d, version %s, feature level %lld)\n", d, name, type, ver, (long long)fl);
        if (*want && !strstr(want, name)) continue;
        char buf[256];
        strncpy(buf, toks, sizeof buf - 1);
        buf[sizeof buf - 1] = 0;
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ","))
            for (int s = 0; s < 4; s++)
                for (int pc = 0; pc < 2; pc++) bench(dev, name, atoi(t), shapes[s][0], shapes[s][1], pc, reps);
    }
    return 0;
}
