#include <ane/ane.h>
#include <stdio.h>
#include <string.h>
#define MUST(x)                                                                                    \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, e.message);                         \
            goto failed;                                                                           \
        }                                                                                          \
    } while (0)
static ane_status close_session(ane_session **session, ane_error *error) {
    ane_session *owned = *session;
    *session = NULL;
    return ane_close(owned, error);
}
static int check_device(void) {
    ane_error e = {0};
    ane_device device;
    MUST(ane_probe(&device, &e) == ANE_OK);
    printf("ANE cores: %u\n", device.cores);
    ane_topology topology;
    MUST(ane_probe_topology(NULL, &e) == ANE_ARGUMENT);
    MUST(ane_probe_topology(&topology, &e) == ANE_OK);
    MUST(topology.engines > 0 && topology.cores == device.cores && topology.architecture[0]);
    printf("framework topology: architecture %s, engines %u, cores %u\n", topology.architecture,
           topology.engines, topology.cores);
    return 0;
failed:
    return 1;
}

static int check_invalid_open(void) {
    ane_session *s = NULL;
    ane_error e = {0};
    ane_setup_times times = {7, 11};
    ane_matmul bad_matrices[] = {{0, 1, 1, 0, 0},
                                 {1, SIZE_MAX, 1, 0, 0},
                                 {1024, 1024, 1024, 0, 0},
                                 {16, 16, 16, -1, 0},
                                 {16, 16, 16, 0, 2}};
    for (size_t i = 0; i < sizeof bad_matrices / sizeof bad_matrices[0]; ++i) {
        MUST(ane_open_matmul(&bad_matrices[i], &s, &times, &e) == ANE_ARGUMENT);
        MUST(s == NULL && times.compile_ns == 0 && times.load_ns == 0);
    }
    MUST(ane_open_matmul(NULL, &s, NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_inspect_request(NULL, NULL, &e) == ANE_ARGUMENT);
    return 0;
failed:
    ane_close(s, NULL);
    return 1;
}

static int check_names(ane_session *s) {
    ane_error e = {0};
    const ane_procedure *entry = ane_procedure_info(s, 0);
    MUST(ane_procedure_count(s) == 1 && entry && entry->id == 0);
    MUST(!strcmp(ane_procedure_info(s, 0)->name, "main") && !ane_procedure_info(s, 1));
    size_t index = SIZE_MAX;
    MUST(ane_find_procedure(s, "main", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_procedure(s, "Main", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, "x", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_tensor(s, ANE_OUTPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    const ane_tensor *output = ane_info(s, ANE_OUTPUT, 0);
    MUST(output && ane_find_tensor(s, ANE_OUTPUT, output->name, &index, &e) == ANE_OK &&
         index == 0);
    MUST(ane_find_tensor(NULL, ANE_INPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, NULL, &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_procedure(s, "main", NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 1, &e) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 0, &e) == ANE_OK);
    MUST(ane_evaluate_linked(s, NULL, 1, &e) == ANE_ARGUMENT);
    const ane_tensor *t = ane_info(s, ANE_INPUT, 0);
    MUST(t && t->elements == 16 * 3 * 65 && !ane_info(s, ANE_INPUT, 1));
    printf("%s %zux%zux%zu row=%zu plane=%zu batch=%zu\n", t->name, t->channels, t->height,
           t->width, t->row_bytes, t->plane_bytes, t->batch_bytes);
    return 0;
failed:
    return 1;
}

static int check_evaluations(ane_session *s) {
    enum { N = 16 * 3 * 65 };
    ane_error e = {0};
    float x[N] = {0}, y[N];
    MUST(ane_evaluate(s, &e) == ANE_STATE);
    MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
    MUST(ane_write(s, 0, x, N - 1, &e) == ANE_ARGUMENT);
    for (int epoch = 0; epoch < 12; epoch++) {
        for (int i = 0; i < N; i++)
            x[i] = (float)((i * 73 + epoch * 101) % 509 - 254) * 0.0625f;
        MUST(ane_write(s, 0, x, N, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
        MUST(ane_evaluate(s, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_OK);
        for (int i = 0; i < N; i++)
            MUST(y[i] == (x[i] > 0 ? x[i] : 0));
    }
    uint16_t raw[N], out[N];
    for (int i = 0; i < N; i++)
        raw[i] = (uint16_t)((i % 3 ? 0 : 0x8000) | 0x3800 | (i % 1024));
    MUST(ane_write_f16(s, 0, raw, N, &e) == ANE_OK);
    MUST(ane_evaluate(s, &e) == ANE_OK);
    MUST(ane_read_f16(s, 0, out, N, &e) == ANE_OK);
    for (int i = 0; i < N; i++)
        MUST(out[i] == ((raw[i] & 0x8000) ? 0 : raw[i]));
    return 0;
failed:
    return 1;
}

static int check_session_lifecycle(void) {
    static const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16,[1,16,3,65]> x) {\n"
        " tensor<fp16,[1,16,3,65]> y = relu(x=x)[name=string(\"c_relu\")];\n} -> (y); }";
    ane_program p = {.mil = mil, .bytes = sizeof mil - 1};
    ane_session *s = NULL, *other = NULL;
    ane_error e = {0};
    ane_setup_times times = {0};
    MUST(ane_open(&p, &s, &times, &e) == ANE_OK);
    MUST(s && times.compile_ns && times.load_ns);
    if (check_names(s) || check_evaluations(s))
        goto failed;
    // Issue #11: this model has no weight files, so a second open of the same
    // structure stages against the same immutable directory and succeeds; both
    // sessions stay open. Weighted models still reject a second open (see
    // check_weighted_collision).
    MUST(ane_open(&p, &other, NULL, &e) == ANE_OK && other);
    MUST(close_session(&other, &e) == ANE_OK);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_open(&p, &s, NULL, &e) == ANE_OK);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_close(NULL, &e) == ANE_OK);
    ane_weight w = {"../not-a-weight", mil, sizeof mil};
    p.weights = &w;
    p.weight_count = 1;
    MUST(ane_open(&p, &s, NULL, &e) == ANE_ARGUMENT && !s);
    puts("12 changed inputs: all 37440 values match");
    return 0;
failed:
    ane_close(other, NULL);
    ane_close(s, NULL);
    return 1;
}

// Issue #11: two models with identical structure but different weights must not
// collide on the staging path. Each blob is a minimal MILBlob v2 file holding 16
// fp16 values after a 64-byte storage header and a 64-byte blob record.
static void build_blob(unsigned char *blob, size_t bytes, float value) {
    memset(blob, 0, bytes);
    uint32_t magic = 0xdeadbeef, type = 1, count = 1, version = 2;
    uint64_t extent = bytes - 128, data = 128;
    memcpy(blob, &count, 4);
    memcpy(blob + 4, &version, 4);
    memcpy(blob + 64, &magic, 4);
    memcpy(blob + 68, &type, 4);
    memcpy(blob + 72, &extent, 8);
    memcpy(blob + 80, &data, 8);
    for (size_t i = 0; i < 16; i++) {
        _Float16 v = (_Float16)value;
        memcpy(blob + 128 + 2 * i, &v, 2);
    }
}
static int check_weighted_collision(void) {
    static const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16,[1,1,4,4]> x) {\n"
        " tensor<fp16,[1,1,4,4]> b = const()[name=string(\"b\"),val=tensor<fp16,[1,1,4,4]>"
        "(BLOBFILE(path=string(\"@model_path/weights/bias.bin\"),offset=uint64(64)))];\n"
        " tensor<fp16,[1,1,4,4]> y = add(x=x,y=b)[name=string(\"y\")];\n} -> (y); }";
    enum { BLOB = 160 };
    unsigned char first[BLOB], second[BLOB];
    build_blob(first, BLOB, 1.0f);
    build_blob(second, BLOB, -2.5f);
    ane_weight w1 = {"bias.bin", first, BLOB}, w2 = {"bias.bin", second, BLOB};
    ane_program p1 = {.mil = mil, .bytes = sizeof mil - 1, .weights = &w1, .weight_count = 1};
    ane_program p2 = {.mil = mil, .bytes = sizeof mil - 1, .weights = &w2, .weight_count = 1};
    ane_session *s = NULL, *t = NULL;
    ane_error e = {0};
    // Identical MIL and identical weights: the staging key matches and a second
    // concurrent open still reports the existing artifact.
    MUST(ane_open(&p1, &s, NULL, &e) == ANE_OK);
    MUST(ane_open(&p1, &t, NULL, &e) == ANE_STAGE && !t);
    MUST(close_session(&s, &e) == ANE_OK);
    // Identical MIL, different weights: both sessions must stay open at once and
    // evaluate with their own weights.
    MUST(ane_open(&p1, &s, NULL, &e) == ANE_OK);
    MUST(ane_open(&p2, &t, NULL, &e) == ANE_OK);
    float x[16] = {0}, y[16] = {0};
    for (int i = 0; i < 16; i++)
        x[i] = (float)(i % 7) - 3.f;
    MUST(ane_write(s, 0, x, 16, &e) == ANE_OK);
    MUST(ane_evaluate(s, &e) == ANE_OK);
    MUST(ane_read(s, 0, y, 16, &e) == ANE_OK);
    for (int i = 0; i < 16; i++)
        MUST(y[i] == x[i] + 1.0f);
    MUST(ane_write(t, 0, x, 16, &e) == ANE_OK);
    MUST(ane_evaluate(t, &e) == ANE_OK);
    MUST(ane_read(t, 0, y, 16, &e) == ANE_OK);
    for (int i = 0; i < 16; i++)
        MUST(y[i] == x[i] - 2.5f);
    puts("staged collision: weighted siblings coexist and evaluate with own weights");
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(close_session(&t, &e) == ANE_OK);
    return 0;
failed:
    ane_close(s, NULL);
    ane_close(t, NULL);
    return 1;
}

// Issue #11: the matmul convenience path has no weight files, so two instances of
// the same-shaped model cannot coexist today. A resident A/B service needs both
// open at once, each fed its own runtime inputs.
static int check_unweighted_coexistence(void) {
    ane_matmul d = {16, 16, 16, 0, 0};
    ane_session *s = NULL, *t = NULL;
    ane_error e = {0};
    MUST(ane_open_matmul(&d, &s, NULL, &e) == ANE_OK);
    MUST(ane_open_matmul(&d, &t, NULL, &e) == ANE_OK);
    float a[256], b[256], y[256];
    for (int i = 0; i < 256; i++) {
        a[i] = (float)(i % 15) - 7.f;
        b[i] = (float)(i % 9) - 4.f;
    }
    MUST(ane_write(s, 0, a, 256, &e) == ANE_OK);
    MUST(ane_write(s, 1, b, 256, &e) == ANE_OK);
    MUST(ane_evaluate(s, &e) == ANE_OK);
    MUST(ane_read(s, 0, y, 256, &e) == ANE_OK);
    for (size_t i = 0; i < 256; ++i) {
        float ref = 0;
        for (size_t k = 0; k < 16; k++)
            ref += a[(i / 16) * 16 + k] * b[k * 16 + (i % 16)];
        MUST(y[i] == ref);
    }
    // Second session feeds its own rhs while sharing lhs storage.
    for (int i = 0; i < 256; i++)
        b[i] = (float)(i % 11) - 5.f;
    MUST(ane_write(t, 0, a, 256, &e) == ANE_OK);
    MUST(ane_write(t, 1, b, 256, &e) == ANE_OK);
    MUST(ane_evaluate(t, &e) == ANE_OK);
    MUST(ane_read(t, 0, y, 256, &e) == ANE_OK);
    for (size_t i = 0; i < 256; ++i) {
        float ref = 0;
        for (size_t k = 0; k < 16; k++)
            ref += a[(i / 16) * 16 + k] * b[k * 16 + (i % 16)];
        MUST(y[i] == ref);
    }
    puts("unweighted coexistence: two same-shaped matmul sessions evaluate independently");
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(close_session(&t, &e) == ANE_OK);
    return 0;
failed:
    ane_close(s, NULL);
    ane_close(t, NULL);
    return 1;
}

int main(void) { return check_device() || check_invalid_open() || check_session_lifecycle() ||
                        check_weighted_collision() || check_unweighted_coexistence(); }
