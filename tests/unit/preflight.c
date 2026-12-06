#include <ane/ane.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

/* Exercise only the offline envelope parser, never the framework compiler. */
static int expect(const char *scenario, const ane_program *program, ane_status expected) {
    ane_error error = {0};
    const ane_status actual = ane_preflight(program, &error);
    if (actual == expected)
        return 0;
    fprintf(stderr, "%s: expected %d, got %d (%s)\n", scenario, expected, actual, error.message);
    return 1;
}

static int check_text(void) {
    const char mil[] = "program(1.3) {}";
    ane_program program = {.mil = mil, .bytes = sizeof mil - 1};
    int failures = expect("UTF-8 without a terminator", &program, ANE_OK);
    program.bytes = sizeof mil;
    failures += expect("length includes terminator", &program, ANE_ARGUMENT);
    program.mil = "\xff";
    program.bytes = 1;
    return failures + expect("invalid UTF-8", &program, ANE_ARGUMENT);
}

static void write_u32(unsigned char *p, uint32_t v) { memcpy(p, &v, sizeof v); }
static void write_u64(unsigned char *p, uint64_t v) { memcpy(p, &v, sizeof v); }

static size_t make_single_record(unsigned char *buf, size_t cap, uint32_t type,
                                 uint64_t payload_bytes, uint64_t padding_bits) {
    memset(buf, 0, cap);
    write_u32(buf + 0, 1);           /* count */
    write_u32(buf + 4, 2);           /* version 2 */
    write_u32(buf + 64, 0xdeadbeef); /* sentinel */
    write_u32(buf + 68, type);       /* BlobDataType */
    write_u64(buf + 72, payload_bytes);
    write_u64(buf + 80, 128);        /* data offset */
    write_u64(buf + 88, padding_bits);
    return (size_t)(128 + payload_bytes);
}

static int check_weights(void) {
    /* One v2 record: a 64-byte header, 64-byte descriptor and a short payload. */
    const unsigned char fp32[133] = {[0] = 1,     [4] = 2,  [64] = 0xef, [65] = 0xbe, [66] = 0xad,
                                     [67] = 0xde, [68] = 2, [72] = 4,    [80] = 128};
    const struct {
        const char *description;
        size_t bytes, field;
        unsigned char value;
        ane_status expected;
    } cases[] = {
        {"FP32 record", 132, 68, 2, ANE_OK},
        {"trailing byte", 133, 68, 2, ANE_ARGUMENT},
        {"truncated payload", 131, 68, 2, ANE_ARGUMENT},
        {"misaligned offset", 132, 80, 127, ANE_ARGUMENT},
        {"unknown dtype", 132, 68, 99, ANE_ARGUMENT},
        {"incorrect record count", 132, 0, 2, ANE_ARGUMENT},
        {"bad marker", 132, 64, 0xee, ANE_ARGUMENT},
    };
    unsigned char record[256];
    ane_weight weights[] = {{"weight.bin", record, 132}, {"WEIGHT.bin", record, 132}};
    ane_program program = {"test", 4, weights, 1};
    int failures = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i) {
        memcpy(record, fp32, sizeof fp32);
        record[cases[i].field] = cases[i].value;
        weights[0].bytes = cases[i].bytes;
        failures += expect(cases[i].description, &program, cases[i].expected);
    }
    memcpy(record, fp32, sizeof fp32);
    weights[0].bytes = 132;
    program.weight_count = 2;
    failures += expect("case-insensitive duplicate", &program, ANE_ARGUMENT);
    program.weight_count = 1;
    weights[0].name = "../weight.bin";
    failures += expect("path instead of basename", &program, ANE_ARGUMENT);
    weights[0].name = "weight.bin";
    weights[0].bytes = 129;
    record[68] = 4;
    record[72] = 1;
    failures += expect("single signed byte", &program, ANE_OK);
    record[72] = 2;
    failures += expect("short signed payload", &program, ANE_ARGUMENT);

    /* MILBlob v2 BlobDataType coverage (byte-aligned, sub-byte packed, and invalid cases). */
    const struct {
        const char *description;
        uint32_t type;
        uint64_t payload_bytes;
        uint64_t padding_bits;
        ane_status expected;
    } dtype_cases[] = {
        /* Byte-aligned types (IDs 1..7, 14..17) */
        {"Float16 (type=1)", 1, 2, 0, ANE_OK},
        {"Float16 with non-zero reserved m+24", 1, 2, 0xdeadbeef12345678ULL, ANE_OK},
        {"Float32 (type=2)", 2, 4, 0, ANE_OK},
        {"UInt8 (type=3)", 3, 1, 0, ANE_OK},
        {"UInt8 with non-zero reserved m+24", 3, 1, 7, ANE_OK},
        {"Int8 (type=4)", 4, 1, 0, ANE_OK},
        {"BFloat16 (type=5)", 5, 2, 0, ANE_OK},
        {"Int16 (type=6)", 6, 2, 0, ANE_OK},
        {"UInt16 (type=7)", 7, 2, 0, ANE_OK},
        {"Int32 (type=14)", 14, 4, 0, ANE_OK},
        {"UInt32 (type=15)", 15, 4, 0, ANE_OK},
        {"Float8E4M3FN (type=16)", 16, 1, 0, ANE_OK},
        {"Float8E5M2 (type=17)", 17, 1, 0, ANE_OK},

        /* Bad byte alignment for multi-byte types */
        {"Float16 misaligned 1 byte", 1, 1, 0, ANE_ARGUMENT},
        {"Float16 misaligned 3 bytes", 1, 3, 0, ANE_ARGUMENT},
        {"BFloat16 misaligned 1 byte", 5, 1, 0, ANE_ARGUMENT},
        {"Int16 misaligned 3 bytes", 6, 3, 0, ANE_ARGUMENT},
        {"UInt16 misaligned 1 byte", 7, 1, 0, ANE_ARGUMENT},
        {"Float32 misaligned 2 bytes", 2, 2, 0, ANE_ARGUMENT},
        {"Int32 misaligned 2 bytes", 14, 2, 0, ANE_ARGUMENT},
        {"UInt32 misaligned 3 bytes", 15, 3, 0, ANE_ARGUMENT},

        /* Valid sub-byte packed types (IDs 8..13) */
        {"Int4 2 elements (pad=0)", 8, 1, 0, ANE_OK},
        {"Int4 1 element (pad=4)", 8, 1, 4, ANE_OK},
        {"Int4 3 elements (pad=4)", 8, 2, 4, ANE_OK},
        {"UInt1 8 elements (pad=0)", 9, 1, 0, ANE_OK},
        {"UInt1 7 elements (pad=1)", 9, 1, 1, ANE_OK},
        {"UInt1 1 element (pad=7)", 9, 1, 7, ANE_OK},
        {"UInt2 4 elements (pad=0)", 10, 1, 0, ANE_OK},
        {"UInt2 3 elements (pad=2)", 10, 1, 2, ANE_OK},
        {"UInt2 2 elements (pad=4)", 10, 1, 4, ANE_OK},
        {"UInt2 1 element (pad=6)", 10, 1, 6, ANE_OK},
        {"UInt4 2 elements (pad=0)", 11, 1, 0, ANE_OK},
        {"UInt4 1 element (pad=4)", 11, 1, 4, ANE_OK},
        {"UInt3 2 elements (1B, pad=2)", 12, 1, 2, ANE_OK},
        {"UInt3 1 element (1B, pad=5)", 12, 1, 5, ANE_OK},
        {"UInt3 5 elements (2B, pad=1)", 12, 2, 1, ANE_OK},
        {"UInt3 4 elements (2B, pad=4)", 12, 2, 4, ANE_OK},
        {"UInt3 3 elements (2B, pad=7)", 12, 2, 7, ANE_OK},
        {"UInt3 8 elements (3B, pad=0)", 12, 3, 0, ANE_OK},
        {"UInt6 1 element (1B, pad=2)", 13, 1, 2, ANE_OK},
        {"UInt6 2 elements (2B, pad=4)", 13, 2, 4, ANE_OK},
        {"UInt6 4 elements (3B, pad=0)", 13, 3, 0, ANE_OK},
        {"UInt6 3 elements (3B, pad=6)", 13, 3, 6, ANE_OK},

        /* Invalid sub-byte padding_bits or payload extent */
        {"Int4 bad pad=1", 8, 1, 1, ANE_ARGUMENT},
        {"Int4 bad pad=2", 8, 1, 2, ANE_ARGUMENT},
        {"Int4 bad pad=8", 8, 1, 8, ANE_ARGUMENT},
        {"Int4 bad pad=1<<32", 8, 1, 0x100000000ULL, ANE_ARGUMENT},
        {"Int4 zero bytes", 8, 0, 0, ANE_ARGUMENT},
        {"UInt1 bad pad=8", 9, 1, 8, ANE_ARGUMENT},
        {"UInt2 bad pad=1", 10, 1, 1, ANE_ARGUMENT},
        {"UInt2 bad pad=3", 10, 1, 3, ANE_ARGUMENT},
        {"UInt2 bad pad=7", 10, 1, 7, ANE_ARGUMENT},
        {"UInt2 bad pad=8", 10, 1, 8, ANE_ARGUMENT},
        {"UInt4 bad pad=3", 11, 1, 3, ANE_ARGUMENT},
        {"UInt4 bad pad=8", 11, 1, 8, ANE_ARGUMENT},
        {"UInt3 1B pad=0 not divisible", 12, 1, 0, ANE_ARGUMENT},
        {"UInt3 1B pad=1 not divisible", 12, 1, 1, ANE_ARGUMENT},
        {"UInt3 1B pad=3 not divisible", 12, 1, 3, ANE_ARGUMENT},
        {"UInt3 1B pad=8 out of range", 12, 1, 8, ANE_ARGUMENT},
        {"UInt6 1B pad=0 not divisible", 13, 1, 0, ANE_ARGUMENT},
        {"UInt6 1B pad=4 not divisible", 13, 1, 4, ANE_ARGUMENT},
        {"UInt6 2B pad=0 not divisible", 13, 2, 0, ANE_ARGUMENT},
        {"UInt6 1B pad=8 out of range", 13, 1, 8, ANE_ARGUMENT},

        /* Unknown/out-of-range BlobDataType IDs */
        {"unknown type=0", 0, 4, 0, ANE_ARGUMENT},
        {"unknown type=18", 18, 4, 0, ANE_ARGUMENT},
        {"unknown type=99", 99, 4, 0, ANE_ARGUMENT},
        {"unknown type=UINT32_MAX", 0xffffffffu, 4, 0, ANE_ARGUMENT},
    };
    for (size_t i = 0; i < sizeof dtype_cases / sizeof *dtype_cases; ++i) {
        weights[0].bytes = make_single_record(record, sizeof record, dtype_cases[i].type,
                                              dtype_cases[i].payload_bytes,
                                              dtype_cases[i].padding_bits);
        failures += expect(dtype_cases[i].description, &program, dtype_cases[i].expected);
    }

    /* Multi-record blob: sub-byte record (Int4, 1B, pad=4) followed by 64B-aligned BF16 record. */
    unsigned char multi[258];
    memset(multi, 0, sizeof multi);
    write_u32(multi + 0, 2);
    write_u32(multi + 4, 2);
    write_u32(multi + 64, 0xdeadbeef);
    write_u32(multi + 68, 8);  /* Int4 */
    write_u64(multi + 72, 1);
    write_u64(multi + 80, 128);
    write_u64(multi + 88, 4);  /* 1 element */
    write_u32(multi + 192, 0xdeadbeef);
    write_u32(multi + 196, 5); /* BFloat16 */
    write_u64(multi + 200, 2);
    write_u64(multi + 208, 256);
    write_u64(multi + 216, 0x99); /* non-zero reserved field allowed for byte-aligned */
    weights[0].data = multi;
    weights[0].bytes = sizeof multi;
    failures += expect("multi-record Int4 + BFloat16", &program, ANE_OK);

    return failures;
}

static void init_blob_v2(unsigned char *buf, uint32_t dtype, uint64_t payload_bytes) {
    const uint32_t count = 1, version = 2, marker = 0xdeadbeef;
    const uint64_t data_offset = 128;
    memset(buf, 0, 128);
    memcpy(buf + 0, &count, sizeof count);
    memcpy(buf + 4, &version, sizeof version);
    memcpy(buf + 64, &marker, sizeof marker);
    memcpy(buf + 68, &dtype, sizeof dtype);
    memcpy(buf + 72, &payload_bytes, sizeof payload_bytes);
    memcpy(buf + 80, &data_offset, sizeof data_offset);
}

static int check_weight_limits(void) {
    /* Anonymous virtual mapping faults only the first page; preflight inspects only the header. */
    const size_t max_weight = UINT32_MAX;
    const size_t over_weight = max_weight + 1;
    const size_t over_256m = ((size_t)256 << 20) + 128;
    unsigned char *big =
        mmap(NULL, over_weight, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (big == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    unsigned char small_blob[132] = {0};
    init_blob_v2(small_blob, 2, 4); /* FP32 */

    ane_weight weights[] = {{"a.bin", big, over_256m}, {"b.bin", small_blob, sizeof small_blob}};
    ane_program program = {"test", 4, weights, 1};
    int failures = 0;

    init_blob_v2(big, 1, over_256m - 128); /* FP16, > 256 MiB */
    failures += expect("single weight above 256 MiB", &program, ANE_OK);

    weights[0].bytes = max_weight;
    init_blob_v2(big, 4, max_weight - 128); /* Int8, exact UINT32_MAX */
    failures += expect("single weight at UINT32_MAX", &program, ANE_OK);

    weights[0].bytes = over_weight;
    init_blob_v2(big, 4, over_weight - 128);
    failures += expect("single weight at UINT32_MAX + 1", &program, ANE_ARGUMENT);

    program.weight_count = 2;
    weights[0].bytes = max_weight - sizeof small_blob;
    init_blob_v2(big, 4, weights[0].bytes - 128);
    failures += expect("two weights totaling UINT32_MAX", &program, ANE_OK);

    weights[0].bytes = max_weight - sizeof small_blob + 1;
    init_blob_v2(big, 4, weights[0].bytes - 128);
    failures += expect("two weights totaling UINT32_MAX + 1", &program, ANE_ARGUMENT);

    munmap(big, over_weight);
    return failures;
}

/* Offline graph contract. No call here can reach the framework compiler. */
static int check_graph(void) {
    ane_graph *g = NULL, *other = NULL;
    ane_error err = {0};
    ane_value x, w, bias, product, y, tmp, foreign;
    ane_program p = {0}, again = {0};
    ane_shape matrix = {1, 2, 2}, row = {1, 1, 2}, inferred;
    float weights[] = {1.0001f, -2, 0, 3};
    uint16_t bits[] = {0x8000, 0x7e02}; /* Negative zero and a specific NaN payload. */
    int failed = 0;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%d: %s (%s)\n", __LINE__, #x, err.message);                           \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    CHECK(ane_graph_create(&g, &err) == ANE_OK && ane_graph_create(&other, NULL) == ANE_OK);
    CHECK(ane_graph_build(g, &p, &err) == ANE_ARGUMENT && !p.mil && !p.bytes);
    CHECK(ane_graph_input(g, "features", matrix, &x, &err) == ANE_OK);
    const char *invalid[] = {NULL, "", "ane_v0", "two words", "x\"", "9x", "x@output", "features"};
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i)
        CHECK(ane_graph_input(g, invalid[i], matrix, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_input(g, "bad", (ane_shape){1, SIZE_MAX, 2}, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_input(g, "bad", (ane_shape){1, 0, 2}, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_input(other, "features", matrix, &foreign, NULL) == ANE_OK);
    CHECK(ane_graph_add(g, x, foreign, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_shape(g, (ane_value){g, SIZE_MAX}, &inferred, &err) == ANE_ARGUMENT &&
          !inferred.width);
    CHECK(ane_graph_constant(g, matrix, weights, 3, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_constant(g, matrix, weights, 4, &w, &err) == ANE_OK);
    CHECK(ane_graph_constant_f16(g, row, bits, 2, &bias, &err) == ANE_OK);
    weights[0] = 9;
    bits[1] = 0;
    CHECK(ane_graph_matmul(g, x, bias, 0, 0, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_matmul(g, x, w, 2, 0, &tmp, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_matmul(g, x, w, 0, 0, &product, &err) == ANE_OK);
    CHECK(ane_graph_output(g, "invalid", w, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_output(g, "product", product, &err) == ANE_OK);
    CHECK(ane_graph_build(g, &p, &err) == ANE_ARGUMENT && !p.mil && strstr(err.message, "path"));
    CHECK(ane_graph_add(g, bias, product, &y, &err) == ANE_OK);
    CHECK(ane_graph_shape(g, y, &inferred, &err) == ANE_OK && inferred.channels == 1 &&
          inferred.height == 2 && inferred.width == 2);
    CHECK(ane_graph_output(g, "product", y, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_output(g, "scores", y, &err) == ANE_OK);
    CHECK(ane_graph_output(g, "twice", y, &err) == ANE_ARGUMENT);
    CHECK(ane_graph_build(g, &p, &err) == ANE_OK && ane_preflight(&p, &err) == ANE_OK);
    CHECK(p.weight_count == 1 && p.weights[0].bytes == 260 &&
          !strcmp(p.weights[0].name, "graph.bin"));
    CHECK(strlen(p.mil) == p.bytes && strstr(p.mil, "offset=uint64(64)") &&
          strstr(p.mil, "offset=uint64(192)") && strstr(p.mil, "-> (product, scores)"));
    const unsigned char *blob = p.weights[0].data;
    const uint16_t expected_weights[] = {0x3c00, 0xc000, 0, 0x4200},
                   expected_bias[] = {0x8000, 0x7e02};
    CHECK(!memcmp(blob + 128, expected_weights, sizeof expected_weights));
    CHECK(!memcmp(blob + 256, expected_bias, sizeof expected_bias));
    CHECK(ane_graph_relu(g, y, &tmp, &err) == ANE_STATE && !tmp.owner);
    CHECK(ane_graph_build(g, &again, &err) == ANE_OK && p.mil == again.mil &&
          again.weights == p.weights);
    ane_session *session = (ane_session *)(uintptr_t)1;
    ane_setup_times times = {1, 1};
    CHECK(ane_graph_open(other, &session, &times, &err) == ANE_ARGUMENT && !session &&
          !times.compile_ns && !times.load_ns);
    CHECK(ane_graph_input(other, "bad_broadcast", (ane_shape){1, 2, 3}, &tmp, &err) == ANE_OK);
    CHECK(ane_graph_mul(other, foreign, tmp, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_input(other, "big", (ane_shape){1, 4096, 4096}, &tmp, &err) == ANE_OK);
    CHECK(ane_graph_matmul(other, tmp, tmp, 0, 0, &tmp, &err) == ANE_ARGUMENT);
done:
    ane_graph_destroy(g);
    ane_graph_destroy(other);
    ane_graph_destroy(NULL);
    return failed;
#undef CHECK
}

/* Offline construction of the additional operators. Compilation support is checked by
   tests/integration/operators.cpp on the device. */
static int check_operator_graph(void) {
    ane_graph *g = NULL;
    ane_error err = {0};
    ane_value x, activated, exact, logistic, normalized, reordered, reduced, tmp;
    ane_shape inferred;
    ane_program p = {0};
    int failed = 0;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%d: %s (%s)\n", __LINE__, #x, err.message);                           \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    CHECK(ane_graph_create(&g, &err) == ANE_OK);
    CHECK(ane_graph_input(g, "x", (ane_shape){2, 3, 4}, &x, &err) == ANE_OK);
    CHECK(ane_graph_softmax(g, x, -1, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_softmax(g, x, 3, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_transpose(g, x, 0, 0, 2, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_transpose(g, x, 0, 1, 3, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_reduce_mean(g, x, 0, 0, 0, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_reduce_mean(g, x, 2, 0, 0, &tmp, &err) == ANE_ARGUMENT && !tmp.owner);
    CHECK(ane_graph_tanh(g, x, &activated, &err) == ANE_OK);
    CHECK(ane_graph_gelu(g, activated, &exact, &err) == ANE_OK);
    CHECK(ane_graph_sigmoid(g, exact, &logistic, &err) == ANE_OK);
    CHECK(ane_graph_softmax(g, logistic, 2, &normalized, &err) == ANE_OK);
    CHECK(ane_graph_transpose(g, normalized, 0, 2, 1, &reordered, &err) == ANE_OK);
    CHECK(ane_graph_shape(g, reordered, &inferred, &err) == ANE_OK && inferred.channels == 2 &&
          inferred.height == 4 && inferred.width == 3);
    CHECK(ane_graph_reduce_mean(g, reordered, 0, 1, 1, &reduced, &err) == ANE_OK);
    CHECK(ane_graph_shape(g, reduced, &inferred, &err) == ANE_OK && inferred.channels == 2 &&
          inferred.height == 1 && inferred.width == 1);
    CHECK(ane_graph_output(g, "reduced", reduced, &err) == ANE_OK);
    CHECK(ane_graph_build(g, &p, &err) == ANE_OK && ane_preflight(&p, &err) == ANE_OK);
    CHECK(p.weight_count == 0 && strstr(p.mil, "tanh(x=x)") && strstr(p.mil, "gelu(x=") &&
          strstr(p.mil, "val=string(\"EXACT\")") && strstr(p.mil, "sigmoid(x=") &&
          strstr(p.mil, "softmax(x=") && strstr(p.mil, "val=int32(3)") &&
          strstr(p.mil, "transpose(x=") && strstr(p.mil, "tensor<int32,[4]>([0,1,3,2])") &&
          strstr(p.mil, "reduce_mean(x=") && strstr(p.mil, "tensor<int32,[2]>([2,3])"));
    CHECK(ane_graph_sigmoid(g, reduced, &tmp, &err) == ANE_STATE && !tmp.owner);
done:
    ane_graph_destroy(g);
    return failed;
#undef CHECK
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "graph")) {
        const int graph_failures = check_graph() + check_operator_graph();
        return graph_failures != 0;
    }
    const int text_failures = check_text();
    return (text_failures + check_weights() + check_weight_limits()) != 0;
}
